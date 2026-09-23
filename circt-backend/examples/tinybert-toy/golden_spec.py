"""Golden bit-exact spec for the toy TinyBERT hand-written in hw/comb (CIRCT).
This is a calculator, not a generator: it fixes the weight/table CONSTANTS and
computes the function the hardware must implement, in the exact integer/LUT
arithmetic the hw.module text uses. The .mlir is authored by hand from these
numbers; this script is how their correctness is checked (a testbench's job).

Toy shapes: seq=2, hidden=2, heads=2 (head_dim=1), ffn=4, layers=4,
vocab=4, max_pos=2, token_types=2. All activations/weights are signed i4
(-8..7). Matmul accumulators are i16 (ample headroom for these sizes).
"""
import math, random

def clamp4(x):  return max(-8, min(7, x))
def clamp4u(x): return max(0, min(15, x))

def requant(acc, shift):
    """acc: i16 accumulator -> i4, arithmetic shift then clamp (matches comb.shrs + a 2-compare clamp)."""
    v = acc >> shift if acc >= 0 else -((-acc + (1 << shift) - 1) >> shift)  # not used: see note below
    return clamp4(acc >> shift) if shift else clamp4(acc)  # python >> on negative is already arithmetic (floors); matches comb.shrs

def mac_chain(xs, ws):
    acc = 0
    for x, w in zip(xs, ws):
        acc += x * w
    return acc  # i16 range, fits easily for these sizes

# ---- LUTs, mux-tree realized (leaves = hw.constant, address = extract bits) ----
def build_exp16():
    # index = d + 15, d in [-15..0] (d = clamped score-after-max, always <= 0)
    # output u4 0..15, output(0)=15 (exp(0)=max), decreasing as d more negative.
    tbl = []
    for idx in range(16):
        d = idx - 15
        e = math.exp(d / 4.0)          # d taken in units of 1/4 (matches i4's assumed Q-scale)
        tbl.append(clamp4u(round(e * 15)))
    tbl[15] = 15
    return tbl

def build_recip16():
    # index = sum - 15, sum in [15..30] (sum of two exp16 outputs, one is always 15
    # unless both masked, in which case both are 15 too -> sum=30).
    P_ONE = 7
    tbl = []
    for idx in range(16):
        s = idx + 15
        tbl.append(round((P_ONE << 8) / s))   # fits i16/i9 easily (max ~119)
    return tbl

def build_gelu16():
    # index = x + 8, x in [-8..7] (Q1.2 assumed: real value = x/4)
    tbl = []
    for idx in range(16):
        x = idx - 8
        r = x / 4.0
        g = r * 0.5 * (1 + math.erf(r / math.sqrt(2)))
        tbl.append(clamp4(round(g * 4)))
    return tbl

def build_rsqrt64(eps_units=1):
    # index = variance, variance in [0..63] (bounded: centered values in i4 range,
    # squared and averaged over hidden=2). output: Q?.? scaled so that
    # scale = centered * rsqrt_table[var] then >> RSQRT_SHIFT lands back in i4.
    RSQRT_SHIFT = 4
    tbl = []
    for var in range(64):
        r = 1.0 / math.sqrt(var + eps_units / 4.0)
        tbl.append(clamp4u(round(r * (1 << RSQRT_SHIFT) / 4)) if False else max(0, min(127, round(r * (1 << RSQRT_SHIFT)))))
    return tbl, RSQRT_SHIFT

EXP16 = build_exp16()
RECIP16 = build_recip16()
GELU16 = build_gelu16()
RSQRT64, RSQRT_SHIFT = build_rsqrt64()

print("EXP16   =", EXP16)
print("RECIP16 =", RECIP16)
print("GELU16  =", GELU16)
print("RSQRT64 =", RSQRT64)

# ---- fixed weights (hand-chosen, small, deterministic) ----
# seed=4 / wrange=3 / SHIFT_LIN=2 is the one combination (of a small search) whose
# four attention-mask test cases stay numerically distinct all the way through 4
# layers instead of collapsing to the same i4 bucket -- an honest property of this
# coarse a quantization, not a hardware bug (see the trace in the session notes).
random.seed(4)
def rnd4(n):  return [random.randint(-3, 3) for _ in range(n)]

SEQ, HID, HEADS, HD, FFN, LAYERS = 2, 2, 2, 1, 4, 4
VOCAB, MAXPOS, TT = 4, 2, 2

word_emb = [rnd4(HID) for _ in range(VOCAB)]
pos_emb  = [rnd4(HID) for _ in range(MAXPOS)]
type_emb = [rnd4(HID) for _ in range(TT)]

def make_linear(kin, kout):
    return {"W": [rnd4(kin) for _ in range(kout)], "b": rnd4(kout)}

layers = []
for _ in range(LAYERS):
    layers.append({
        "Wq": make_linear(HID, HID), "Wk": make_linear(HID, HID), "Wv": make_linear(HID, HID), "Wo": make_linear(HID, HID),
        "g1": rnd4(HID), "b1": rnd4(HID),
        "Wup": make_linear(HID, FFN), "Wdn": make_linear(FFN, HID),
        "g2": rnd4(HID), "b2": rnd4(HID),
    })

SHIFT_LIN = 2   # requant shift after every linear layer (matmul+bias)
SHIFT_ADD = 0   # requant shift after a residual add (just clamp)

def linear(x_rows, spec, shift=SHIFT_LIN):
    """x_rows: list of rows (each a list of ints), spec['W']: [kout][kin], spec['b']: [kout]."""
    out = []
    for row in x_rows:
        orow = []
        for wcol, b in zip(spec["W"], spec["b"]):
            acc = mac_chain(row, wcol) + b
            orow.append(requant(acc, shift))
        out.append(orow)
    return out

def add_clamp(a_rows, b_rows):
    return [[requant(a + b, SHIFT_ADD) for a, b in zip(ra, rb)] for ra, rb in zip(a_rows, b_rows)]

def layernorm(x_rows, gamma, beta):
    out = []
    for row in x_rows:
        mean = sum(row) // len(row)     # hidden=2: exact >>1
        centered = [v - mean for v in row]
        var = sum(c * c for c in centered) // len(row)
        var = max(0, min(63, var))
        r = RSQRT64[var]
        scaled = [ (c * r) >> RSQRT_SHIFT for c in centered ]
        out.append([clamp4(s * g + b) for s, g, b in zip(scaled, gamma, beta)])
    return out

def gelu_rows(x_rows):
    return [[GELU16[x + 8] for x in row] for row in x_rows]

def softmax2(s0, s1):
    """s0,s1: i16 scores (already masked). Returns (p0,p1) i4, p0+p1==7 always."""
    m = max(s0, s1)
    d0, d1 = max(s0 - m, -15), max(s1 - m, -15)
    e0, e1 = EXP16[d0 + 15], EXP16[d1 + 15]
    s = e0 + e1
    r = RECIP16[s - 15]
    p0 = max(0, min(7, (e0 * r) >> 8))
    p1 = 7 - p0
    return p0, p1

NEG = -30000

def attention(x_rows, spec, keep):
    Q = linear(x_rows, spec["Wq"]); K = linear(x_rows, spec["Wk"]); V = linear(x_rows, spec["Wv"])
    ctx = [[0, 0] for _ in range(SEQ)]
    for h in range(HEADS):
        q = [Q[i][h] for i in range(SEQ)]; k = [K[i][h] for i in range(SEQ)]; v = [V[i][h] for i in range(SEQ)]
        for i in range(SEQ):
            scores = [q[i] * k[j] for j in range(SEQ)]                  # head_dim=1: bare multiply
            masked = [s if keep[j] else NEG for j, s in enumerate(scores)]
            p0, p1 = softmax2(masked[0], masked[1])
            ctx[i][h] = requant(mac_chain([p0, p1], [v[0], v[1]]), SHIFT_LIN)
    return linear(ctx, spec["Wo"])

def embed(word_id, pos_id, type_id):
    we, pe, te = word_emb[word_id], pos_emb[pos_id], type_emb[type_id]
    summed = [we[i] + pe[i] + te[i] for i in range(HID)]
    return [requant(v, SHIFT_ADD) for v in summed]

def tinybert_layer(x_rows, spec, keep):
    attn = attention(x_rows, spec, keep)
    r1 = add_clamp(x_rows, attn)
    x1 = layernorm(r1, spec["g1"], spec["b1"])
    up = linear(x1, spec["Wup"]); g = gelu_rows(up); dn = linear(g, spec["Wdn"])
    r2 = add_clamp(x1, dn)
    x2 = layernorm(r2, spec["g2"], spec["b2"])
    return x2

def tinybert_toy(word_ids, type_ids, keep):
    x = [embed(word_ids[i], i, type_ids[i]) for i in range(SEQ)]
    for spec in layers:
        x = tinybert_layer(x, spec, keep)
    return x

if __name__ == "__main__":
    for name, word_ids, type_ids, keep in [
        ("both valid",      [1, 2], [0, 1], [1, 1]),
        ("token1 padded",   [3, 0], [1, 0], [1, 0]),
    ]:
        y = tinybert_toy(word_ids, type_ids, keep)
        print(f"{name}: word_ids={word_ids} type_ids={type_ids} keep={keep} -> y={y}")
