"""LayerNorm methods as hardware: bit-exact integer model, RTL, iverilog, Vivado, SST-2 accuracy.

One-pass statistics (default):  S = sum xi, Q = sum xi^2, V = D*Q - S^2, and
    (x - mean) / sigma = (D*xi - S) * V^(-1/2)          exact in integers, no division by D
Two-pass ("tp"): n = D*xi - S in a second pass, V = sum(n^2) / D (exact: sum n^2 = D*V).

Input formats: u20 = 20-bit signed, one power-of-two range per LayerNorm instance;
               ptf8 = 8-bit signed, per-channel power-of-two range (FQ-ViT PTF, full span),
                      aligned in hardware by a constant left shift per channel.
               sole = ptf8 with SOLE's dynamically compressed squares (approximate Q).

1/sqrt: V is normalized by a leading-one detector to mf = m * 2**MB, m in [1, 4) (even
exponent e), then rq ~ 2**RB / sqrt(m):
    exact    floor-exact: isqrt(2**(2RB+MB) // mf), a sequential divider then a digit-recurrence sqrt
    lut{b}   2**b-entry table indexed by mf's top b bits (entries below 2**(b-2) unused)
    nr{b}x{k} lut{b} seed + k Newton steps rq <- rq * (3 - m*rq^2) / 2, multiply-only

Normalize (per element): n = D*xi - S; np = n >> (e/2 - NZ); zq = (np * rq) >> (RB + NZ - Z);
    y = clamp(((zq * Aq_c) + round) >> (Z - ga) + B_c, 12 bits), A_c = gamma_c / s_y, B_c = beta_c / s_y.

  python scripts/layernorm_hw.py calibrate | verify | implement | accuracy
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
CAL = ROOT / "docs/measurements/layernorm-calibration--tinybert-sst2.json"
HW_OUT = ROOT / "docs/measurements/layernorm-hw--xc7a200t.json"
ACC_OUT = ROOT / "docs/measurements/layernorm-hw-accuracy--tinybert-sst2.json"
D, MB, RB, NZ, Z, OUT_BITS, AW, BWC = 312, 16, 16, 12, 12, 12, 16, 12
RTL_INSTANCE = 2   # layer 0 FFN-output LayerNorm: the one with the channel-3 outlier


def lut_table(b):
    return {i: round(2 ** RB / math.sqrt((i + 0.5) * 2 ** (2 - b))) for i in range(1 << (b - 2), 1 << b)}


# ---------------------------------------------------------------- integer model (one row)

def rsqrt_int(mf, method):
    if method == "exact":
        return math.isqrt((1 << (2 * RB + MB)) // mf)
    b = int(method[3:] if method.startswith("lut") else method[2:].split("x")[0])
    rq = lut_table(b)[mf >> (MB + 2 - b)]
    if method.startswith("nr"):
        for _ in range(int(method.split("x")[1])):
            t = (mf * rq * rq) >> (MB + RB)
            rq = (rq * ((3 << RB) - t)) >> (RB + 1)
    return rq


def aligned(q, fmt, alpha):
    return q if fmt == "u20" else q << alpha


def square(q, fmt, alpha):
    if fmt == "u20":
        return q * q
    if fmt == "ptf8":
        return (q * q) << (2 * alpha)
    a = abs(q)
    sh = 4 if a >= 64 else (2 if a >= 16 else 0)
    qc = a >> sh
    return (qc * qc) << (2 * sh + 2 * alpha)


def ln_row(qs, fmt, method, twopass, const):
    """qs: D input codes; const: per-channel (Aq, B, alpha) lists and ga. Returns D output codes."""
    Aq, B, alpha, ga = const["Aq"], const["B"], const["alpha"], const["ga"]
    xi = [aligned(q, fmt, alpha[c]) for c, q in enumerate(qs)]
    S = sum(xi)
    if twopass:
        V = sum((D * x - S) ** 2 for x in xi) // D
    else:
        V = D * sum(square(q, fmt, alpha[c]) for c, q in enumerate(qs)) - S * S
    V = max(V, 1)
    p = V.bit_length() - 1
    e = p - (p & 1)
    mf = V << (MB - e) if e <= MB else V >> (e - MB)
    rq = rsqrt_int(mf, method)
    sh_n = e // 2 - NZ
    sh = Z - ga
    out = []
    for c, x in enumerate(xi):
        n = D * x - S
        np_ = n >> sh_n if sh_n >= 0 else n << -sh_n
        zq = (np_ * rq) >> (RB + NZ - Z)
        y = ((zq * Aq[c] + (1 << (sh - 1))) >> sh) + B[c]
        out.append(max(-(1 << (OUT_BITS - 1)), min((1 << (OUT_BITS - 1)) - 1, y)))
    return out


# ---------------------------------------------------------------- calibration

def calibrate() -> None:
    sys.path.insert(0, str(ROOT))
    import layernorm_stats as LS
    torch, model, _ = LS.load()
    _, _, cal_batches = LS.load("train", 256)
    import torch.nn.functional as F

    orig = F.layer_norm
    cnt = [0]
    xmax, ymax, chmax = [0.0] * 9, [0.0] * 9, [None] * 9

    def spy(x, shape, w=None, b=None, eps=1e-5):
        i = cnt[0] % 9
        cnt[0] += 1
        y = orig(x, shape, w, b, eps)
        xmax[i] = max(xmax[i], float(x.abs().max()))
        ymax[i] = max(ymax[i], float(y.abs().max()))
        m = x.abs().amax(dim=tuple(range(x.ndim - 1)))
        chmax[i] = m if chmax[i] is None else torch.maximum(chmax[i], m)
        return y

    torch.nn.functional.layer_norm = spy
    with torch.inference_mode():
        for bt in cal_batches:
            model(**{k: v for k, v in bt.items() if k != "labels"})
    torch.nn.functional.layer_norm = orig
    lns = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    inst = []
    for i in range(9):
        xr = 2.0 ** math.ceil(math.log2(xmax[i]))
        yr = 2.0 ** math.ceil(math.log2(ymax[i]))
        ys = yr / 2 ** (OUT_BITS - 1)
        rc = [2.0 ** math.ceil(math.log2(max(float(v), 1e-6))) for v in chmax[i]]
        basec = min(rc)
        alpha = [round(math.log2(r / basec)) for r in rc]
        gamma = lns[i].weight.detach().double().tolist()
        beta = lns[i].bias.detach().double().tolist()
        A = [g / ys for g in gamma]
        ga = math.ceil(math.log2(max(abs(a) for a in A))) - (AW - 1)
        inst.append(dict(xr=xr, yr=yr, ys=ys, ptf_base=basec, ptf_range=rc, alpha=alpha, ga=ga,
                         Aq=[round(a / 2 ** ga) for a in A], B=[round(b / ys) for b in beta]))
    CAL.write_text(json.dumps(dict(description="LayerNorm per-instance constants calibrated on 256 SST-2 "
                                   "training sentences (see layernorm_hw.py).", instances=inst)) + "\n",
                   encoding="utf-8")
    print(f"wrote {CAL}; max alpha per instance:", [max(v["alpha"]) for v in inst],
          " ga:", [v["ga"] for v in inst])


def constants():
    return json.loads(CAL.read_text())["instances"]


# ---------------------------------------------------------------- designs

DESIGNS = {
    "tp_exact": ("u20", "exact", True), "exact": ("u20", "exact", False),
    "lut4": ("u20", "lut4", False), "lut6": ("u20", "lut6", False), "lut8": ("u20", "lut8", False),
    "nr4x1": ("u20", "nr4x1", False), "nr6x1": ("u20", "nr6x1", False), "nr4x2": ("u20", "nr4x2", False),
    "ptf_nr4x1": ("ptf8", "nr4x1", False), "sole_nr4x1": ("sole", "nr4x1", False),
}


def parse(name):
    """'<kind><lanes>', or 'ov_<kind><lanes>' for the row-overlapped unit."""
    name = name.removeprefix("ov_")
    kind = next(k for k in sorted(DESIGNS, key=len, reverse=True) if name.startswith(k) and name[len(k):].isdigit())
    return kind, int(name[len(kind):])


def overlapped(name):
    return name.startswith("ov_")


def widths(fmt):
    xw = 20 if fmt == "u20" else 8
    aw = xw if fmt == "u20" else 8 + 11          # aligned value (PTF shift up to 11)
    sw = aw + 9 + 1                              # S signed
    qw = 2 * aw + 9                              # Q unsigned
    vw = max(sw * 2, qw + 9) + 1                 # V
    nw = aw + 9 + 2                              # n = D*x - S signed
    return xw, aw, sw, qw, vw, nw


# ---------------------------------------------------------------- RTL

def _case(sel, out, table: dict, width, bits):
    rows = "\n".join(f"      {bits}'d{i}: {out} = {width}'d{v};" for i, v in table.items())
    return f"    case ({sel})\n{rows}\n      default: {out} = {width}'d0;\n    endcase"


NPW, ZQW = 20, 20   # |n'| < 2**18 and |zq| < 2**17 for every row: |z| <= sqrt(D - 1) < 17.7


def rtl(name: str, const: dict) -> tuple[str, dict]:
    kind, lanes = parse(name)
    fmt, method, twopass = DESIGNS[kind]
    xw, aw, sw, qw, vw, nw = widths(fmt)
    chunks = -(-D // lanes)
    cw = max(1, (chunks - 1).bit_length())
    levels = (lanes - 1).bit_length()
    sh = Z - const["ga"]
    L = lanes

    def lane_rom(lane, field, width):
        return {k: (const[field][k * L + lane] if k * L + lane < D else 0) & ((1 << width) - 1) for k in range(chunks)}

    roms = []
    for i in range(L):
        roms.append("  always_comb begin\n" + _case("kb", f"aqr[{i}]", lane_rom(i, "Aq", AW), AW, cw) + "\n"
                    + _case("kb", f"bcr[{i}]", lane_rom(i, "B", BWC), BWC, cw) + "\n  end\n")
        if fmt != "u20":
            roms.append("  always_comb begin\n" + _case("ka", f"ala[{i}]", lane_rom(i, "alpha", 4), 4, cw) + "\n"
                        + _case("kb", f"alb[{i}]", lane_rom(i, "alpha", 4), 4, cw) + "\n  end\n")

    # ---- statistics pass (stage 1 input regs, stage 2 ROM/regs, stage 3 value+square, stage 4 register)
    if fmt == "u20":
        pa = (f"  always_comb for (int i = 0; i < {L}; i++) begin\n"
              f"    xs_a[i] = {aw}'($signed(xa_r2[i])); sq_c[i] = xs_a[i] * xs_a[i];\n  end\n")
    elif fmt == "ptf8":
        pa = (f"  logic signed [15:0] q16 [0:{L-1}]; logic [15:0] p16 [0:{L-1}];\n"
              f"  always_comb for (int i = 0; i < {L}; i++) begin\n"
              f"    q16[i] = 16'($signed(xa_r2[i])); p16[i] = q16[i] * q16[i];\n"
              f"    xs_a[i] = {aw}'($signed(xa_r2[i])) <<< alar[i]; sq_c[i] = {2 * aw}'(p16[i]) << (2 * alar[i]);\n  end\n")
    else:
        pa = (f"  logic [7:0] ab [0:{L-1}]; logic [2:0] cs [0:{L-1}]; logic [3:0] qc [0:{L-1}]; logic [7:0] p8 [0:{L-1}];\n"
              f"  always_comb for (int i = 0; i < {L}; i++) begin\n"
              f"    ab[i] = xa_r2[i][7] ? 8'(-$signed(xa_r2[i])) : xa_r2[i];\n"
              f"    cs[i] = (ab[i] >= 8'd64) ? 3'd4 : ((ab[i] >= 8'd16) ? 3'd2 : 3'd0);\n"
              f"    qc[i] = 4'(ab[i] >> cs[i]); p8[i] = qc[i] * qc[i];\n"
              f"    xs_a[i] = {aw}'($signed(xa_r2[i])) <<< alar[i];\n"
              f"    sq_c[i] = {2 * aw}'(p8[i]) << (2 * cs[i] + 2 * alar[i]);\n  end\n")
    tree, ws, wq = [], aw, 2 * aw
    for lvl in range(levels):
        cnt = L >> (lvl + 1)
        ws, wq = ws + 1, wq + 1
        ss = "xa2" if lvl == 0 else f"ts{lvl - 1}"
        sq = "sqa2" if lvl == 0 else f"tq{lvl - 1}"
        tree.append(f"  logic signed [{ws - 1}:0] ts{lvl} [0:{cnt - 1}]; logic [{wq - 1}:0] tq{lvl} [0:{cnt - 1}];\n"
                    f"  always_ff @(posedge clk) for (int i = 0; i < {cnt}; i++) begin\n"
                    f"    ts{lvl}[i] <= {ss}[2*i] + {ss}[2*i+1]; tq{lvl}[i] <= {sq}[2*i] + {sq}[2*i+1];\n  end\n")
    rs = f"ts{levels - 1}[0]" if levels else "xa2[0]"
    rqs = f"tq{levels - 1}[0]" if levels else "sqa2[0]"

    # ---- row setup: a sequential FSM whose multiplies are free-running 3-stage pipelines
    st_code, lat_s = [], 0

    def state(body, cycles=1):
        nonlocal lat_s
        st_code.append(body)
        lat_s += cycles

    decl = (f"  logic [5:0] st; logic [{vw - 1}:0] vv; logic signed [{vw}:0] vd; logic [6:0] ee; logic [{MB + 1}:0] mf;\n"
            f"  logic [{RB}:0] rq; logic signed [7:0] shn; logic signed [{sw - 1}:0] s_r; logic [{qw - 1}:0] q_r;\n"
            f"  logic [{2 * sw - 1}:0] s2p1, s2p2, s2p3; logic [{qw + 9}:0] dq1, dq2, dq3; logic [6:0] lodp;\n"
            "  always_ff @(posedge clk) begin\n"
            f"    s2p1 <= s_r * s_r; s2p2 <= s2p1; s2p3 <= s2p2;\n"
            f"    dq1 <= {qw + 10}'(q_r) * 10'd{D}; dq2 <= dq1; dq3 <= dq2;\n  end\n"
            f"  always_comb begin lodp = 0; for (int i = 0; i < {vw}; i++) if (vv[i]) lodp = i; end\n")
    if twopass:
        dvw = 2 * nw + 9
        decl += (f"  logic [{dvw - 1}:0] dvq, dvn; logic [9:0] dvr; logic [6:0] dvc;\n"
                 f"  wire [10:0] dvt = {{dvr, dvn[{dvw - 1}]}};\n")
        state(f"if (vdone) begin s_r <= s_acc; dvn <= v2_acc; dvr <= 0; dvq <= 0; dvc <= 7'd{dvw - 1}; st <= NEXT; end")
        state(f"begin   // exact sequential divide of sum(n^2) by D\n"
              f"              if (dvt >= 11'd{D}) begin dvr <= 10'(dvt - 11'd{D}); dvq <= {{dvq[{dvw - 2}:0], 1'b1}}; end\n"
              f"              else begin dvr <= dvt[9:0]; dvq <= {{dvq[{dvw - 2}:0], 1'b0}}; end\n"
              f"              dvn <= dvn << 1; if (dvc == 0) st <= NEXT; dvc <= dvc - 1;\n            end", dvw)
        state(f"begin vv <= (dvq > 0) ? {vw}'(dvq) : {vw}'(1); st <= NEXT; end")
    else:
        state("if (sdone) begin s_r <= s_acc; q_r <= q_acc; st <= NEXT; end")
        state("st <= NEXT;"); state("st <= NEXT;"); state("st <= NEXT;")      # multiplier pipelines fill
        state(f"begin vd <= $signed({{1'b0, {vw}'(dq3)}}) - $signed({{1'b0, {vw}'(s2p3)}}); st <= NEXT; end")
        state(f"begin vv <= (vd > 0) ? {vw}'(vd) : {vw}'(1); st <= NEXT; end")
    state("begin ee <= {lodp[6:1], 1'b0}; st <= NEXT; end")
    state(f"begin mf <= (ee <= {MB}) ? {MB + 2}'(vv << ({MB} - ee)) : {MB + 2}'(vv >> (ee - {MB}));\n"
          f"             shn <= $signed({{2'b0, ee[6:1]}}) - 8'sd{NZ}; st <= NEXT; end")
    if method == "exact":
        nb_ = 2 * RB + MB
        decl += (f"  logic [{MB + 1}:0] drem; logic [33:0] dq; logic [5:0] dcnt;\n"
                 f"  wire [{MB + 2}:0] dtr = {{drem, dcnt == 6'd{nb_}}};\n"
                 f"  logic [33:0] sval; logic [35:0] srem; logic [17:0] sroot; logic [4:0] scnt;\n"
                 f"  wire [35:0] r2w = {{srem[33:0], sval[33:32]}}; wire [35:0] t2w = {{16'b0, sroot, 2'b01}};\n")
        state(f"begin drem <= 0; dq <= 0; dcnt <= 6'd{nb_}; st <= NEXT; end")
        state(f"begin   // 2**{nb_} / mf, one quotient bit per cycle\n"
              f"             if (dtr >= {{1'b0, mf}}) begin drem <= {MB + 2}'(dtr - {{1'b0, mf}}); dq <= {{dq[32:0], 1'b1}}; end\n"
              f"             else begin drem <= dtr[{MB + 1}:0]; dq <= {{dq[32:0], 1'b0}}; end\n"
              f"             if (dcnt == 0) st <= NEXT; dcnt <= dcnt - 1;\n           end", nb_ + 1)
        state("begin sval <= dq; srem <= 0; sroot <= 0; scnt <= 5'd16; st <= NEXT; end")
        state("begin   // digit-recurrence integer square root, two value bits per cycle\n"
              "             if (r2w >= t2w) begin srem <= r2w - t2w; sroot <= {sroot[16:0], 1'b1}; end\n"
              "             else begin srem <= r2w; sroot <= {sroot[16:0], 1'b0}; end\n"
              "             sval <= sval << 2; if (scnt == 0) st <= NEXT; scnt <= scnt - 1;\n           end", 17)
        state(f"begin rq <= sroot[{RB}:0]; st <= NEXT; end")
    else:
        b = int(method[3:] if method.startswith("lut") else method[2:].split("x")[0])
        k = int(method.split("x")[1]) if method.startswith("nr") else 0
        decl += (f"  logic [{RB}:0] seed; wire [{b - 1}:0] sidx = mf[{MB + 1}:{MB + 2 - b}];\n"
                 "  always_comb begin\n" + _case("sidx", "seed", lut_table(b), RB + 1, b) + "\n  end\n")
        state("begin rq <= seed; st <= NEXT; end")
        if k:
            decl += (f"  logic [{2 * RB + 1}:0] rsq, rs1, rs2; logic [{MB + 2 * RB + 3}:0] pp1, pp2; logic [{RB + 3}:0] tt;\n"
                     f"  logic [{2 * RB + 3}:0] ru1, ru2; logic [1:0] nri; wire [{RB + 1}:0] uu = {RB + 2}'({3 << RB}) - {RB + 2}'(tt);\n"
                     "  always_ff @(posedge clk) begin\n"
                     "    rs1 <= rq * rq; rs2 <= rs1; pp1 <= mf * rsq; pp2 <= pp1; ru1 <= rq * uu; ru2 <= ru1;\n  end\n")
            st_code[-1] = "begin rq <= seed; nri <= 0; st <= NEXT; end"
            loop_start = len(st_code)
            for _ in range(2):
                state("st <= NEXT;", 1)
            state("begin rsq <= rs2; st <= NEXT; end")
            for _ in range(2):
                state("st <= NEXT;", 1)
            state(f"begin tt <= {RB + 4}'(pp2 >> {MB + RB}); st <= NEXT; end")
            for _ in range(2):
                state("st <= NEXT;", 1)
            st_code.append(f"begin rq <= {RB + 1}'(ru2 >> {RB + 1}); nri <= nri + 1; "
                           f"st <= (nri == {k - 1}) ? NEXT : 6'd{loop_start}; end")
            lat_s += 1 + (k - 1) * 9
    ov = overlapped(name)
    if ov:
        # row overlap: the finished parameters wait in a one-row slot until pass B of the previous row
        # has taken its own (s_ready low); pass B keeps per-stage active copies (below)
        decl += (f"  logic signed [{sw - 1}:0] s_n, s_a; logic signed [7:0] shn_n, shn_a; logic [{RB}:0] rq_n, rq_a;\n"
                 "  logic ovr = 1'b0;   // a row's statistics finished while the setup was still busy\n"
                 "  initial begin s_ready = 1'b0; st = 0; end   // FPGA power-on values\n")
        st_code.append("if (!s_ready) begin s_n <= s_r; shn_n <= shn; rq_n <= rq; s_ready <= 1'b1; st <= 0; end")
        clear = "    if (b_valid & b_first) s_ready <= 1'b0;\n"
        clear += f"    if ({'vdone' if twopass else 'sdone'} && st != 0) ovr <= 1'b1;\n"
    else:
        st_code.append("begin s_ready <= 1'b1; st <= 0; end")
        clear = "    if (a_first_r) s_ready <= 1'b0;\n"
    lat_s += 1
    cases = []
    for idx, body in enumerate(st_code):
        cases.append(f"        {idx}: " + body.replace("NEXT", f"6'd{idx + 1}") + "\n")
    setup = (decl + "  always_ff @(posedge clk) begin\n" + clear + "    case (st)\n"
             + "".join(cases) + "        default: st <= 0;\n    endcase\n  end\n")

    # ---- two-pass: second statistics pass, sum of (D*x - S)^2
    tp = ""
    if twopass:
        tp = (f"  logic [{xw - 1}:0] xv_r [0:{L-1}]; logic signed [{nw - 1}:0] n2 [0:{L-1}];\n"
              f"  logic [{2 * nw - 1}:0] n2p [0:{L-1}], n2sq [0:{L-1}]; logic pm1 [0:{L-1}], pm2 [0:{L-1}], pm3 [0:{L-1}];\n"
              f"  logic [{2 * nw + 8}:0] v2_acc, n2sum; logic vdone; logic [3:0] vq2, vf2, vl2;\n"
              f"  always_comb begin n2sum = 0; for (int i = 0; i < {L}; i++) n2sum = n2sum + n2sq[i]; end\n"
              "  always_ff @(posedge clk) begin\n"
              f"    for (int i = 0; i < {L}; i++) begin\n"
              f"      xv_r[i] <= xv[i*{xw} +: {xw}];\n"
              f"      n2[i] <= $signed({nw}'($signed(xv_r[i]))) * 10'sd{D} - $signed({nw}'(s_acc));\n"
              f"      pm1[i] <= v_valid & v_last & (i >= {D - (chunks - 1) * L}); pm2[i] <= pm1[i]; pm3[i] <= pm2[i];\n"
              f"      n2p[i] <= n2[i] * n2[i]; n2sq[i] <= pm3[i] ? 0 : n2p[i];   // padded lanes of the last chunk\n    end\n"
              "    vq2 <= {vq2[2:0], v_valid}; vf2 <= {vf2[2:0], v_valid & v_first}; vl2 <= {vl2[2:0], v_valid & v_last};\n"
              "    if (vq2[3]) v2_acc <= vf2[3] ? n2sum : v2_acc + n2sum;\n"
              "    vdone <= vl2[3] & vq2[3];\n  end\n")

    # ---- normalize pass: stage 2 registers the constant ROMs; stages 3-8 compute
    xbal = (f"{aw}'($signed(xb_r2[i]))" if fmt == "u20" else f"{aw}'($signed(xb_r2[i])) <<< albr[i]")
    ylo, yhi = (1 << (OUT_BITS - 1)) - 1, -(1 << (OUT_BITS - 1))
    pw_ = ZQW + AW + 1
    chain = "".join(f" aq{j}[i] <= aq{j - 1}[i];" for j in range(2, 6)) + "".join(f" bc{j}[i] <= bc{j - 1}[i];" for j in range(2, 7))
    s_use, shn_use, rq_use = ("s_a", "shn_a", "rq_a") if ov else ("s_r", "shn", "rq")
    swap = ("  // each active copy switches to the next row's value as that row's first element reaches its stage\n"
            "  logic bf1, bf2, bf3;\n"
            "  always_ff @(posedge clk) begin\n"
            "    bf1 <= b_valid & b_first; bf2 <= bf1; bf3 <= bf2;\n"
            "    if (bf1) s_a <= s_n; if (bf2) shn_a <= shn_n; if (bf3) rq_a <= rq_n;\n  end\n") if ov else ""
    pb = swap + (f"  logic [{xw - 1}:0] xb_r2 [0:{L-1}]; logic [3:0] albr [0:{L-1}];\n"
          f"  logic signed [{aw - 1}:0] xbal [0:{L-1}]; always_comb for (int i = 0; i < {L}; i++) xbal[i] = {xbal};\n"
          f"  logic signed [{nw - 1}:0] nb [0:{L-1}]; logic signed [{NPW - 1}:0] npv [0:{L-1}];\n"
          f"  logic signed [{NPW + RB + 1}:0] zp [0:{L-1}]; logic signed [{ZQW - 1}:0] zq [0:{L-1}];\n"
          f"  logic signed [{pw_ - 1}:0] pr [0:{L-1}], y0 [0:{L-1}];\n"
          f"  logic [{AW - 1}:0] aqr [0:{L-1}], aq1 [0:{L-1}], aq2 [0:{L-1}], aq3 [0:{L-1}], aq4 [0:{L-1}], aq5 [0:{L-1}];\n"
          f"  logic [{BWC - 1}:0] bcr [0:{L-1}], bc1 [0:{L-1}], bc2 [0:{L-1}], bc3 [0:{L-1}], bc4 [0:{L-1}], bc5 [0:{L-1}], bc6 [0:{L-1}];\n"
          f"  always_ff @(posedge clk) for (int i = 0; i < {L}; i++) begin\n"
          f"    xb_r2[i] <= xb_r[i]; albr[i] <= alb[i]; aq1[i] <= aqr[i]; bc1[i] <= bcr[i];\n"
          f"    nb[i] <= $signed({nw}'(xbal[i])) * 10'sd{D} - $signed({nw}'({s_use}));\n"
          f"    npv[i] <= {NPW}'(({shn_use} < 0) ? (nb[i] <<< 8'(-{shn_use})) : (nb[i] >>> {shn_use}));\n"
          f"    zp[i] <= npv[i] * $signed({{1'b0, {rq_use}}});\n"
          f"    zq[i] <= {ZQW}'(zp[i] >>> {RB + NZ - Z});\n"
          f"    pr[i] <= zq[i] * $signed(aq5[i]);\n"
          f"    y0[i] <= ((pr[i] + ({pw_}'(1) <<< {sh - 1})) >>> {sh}) + $signed(bc6[i]);\n"
          f"   {chain}\n  end\n"
          f"  always_comb for (int i = 0; i < {L}; i++)\n"
          f"    yb[i*{OUT_BITS} +: {OUT_BITS}] = (y0[i] > {ylo}) ? {OUT_BITS}'({ylo}) : "
          f"((y0[i] < {yhi}) ? {OUT_BITS}'({yhi & ((1 << OUT_BITS) - 1)}) : {OUT_BITS}'(y0[i]));\n")
    ports_tp = f"  input  logic [{L * xw - 1}:0]  xv,\n  input  logic                    v_valid, v_first, v_last,\n" if twopass else ""
    sv = f"""// Generated by scripts/layernorm_hw.py -- {name}: {fmt} input, {method} 1/sqrt, {'two' if twopass else 'one'}-pass, {L} lane(s)
module ln_unit (
  input  logic                    clk,
  input  logic [{L * xw - 1}:0]  xa,
  input  logic                    a_valid, a_first, a_last,
  output logic                    s_ready,
{ports_tp}  input  logic [{L * xw - 1}:0]  xb,
  input  logic                    b_valid, b_first,
  output logic [{L * OUT_BITS - 1}:0]  yb
);
  logic [{xw - 1}:0] xa_r [0:{L-1}], xa_r2 [0:{L-1}], xb_r [0:{L-1}];
  logic v1, f1, l1, v1b, f1b, l1b, v1c, f1c, l1c, a_first_r;
  logic [{cw - 1}:0] ka, kb;
  always_ff @(posedge clk) begin
    for (int i = 0; i < {L}; i++) begin xa_r[i] <= xa[i*{xw} +: {xw}]; xb_r[i] <= xb[i*{xw} +: {xw}]; xa_r2[i] <= xa_r[i]; end
    v1 <= a_valid; f1 <= a_valid & a_first; l1 <= a_valid & a_last; a_first_r <= a_valid & a_first;
    v1b <= v1; f1b <= f1; l1b <= l1; v1c <= v1b; f1c <= f1b; l1c <= l1b;
    ka <= (a_valid & a_first) ? 0 : (a_valid ? ka + 1 : ka);
    kb <= (b_valid & b_first) ? 0 : (b_valid ? kb + 1 : kb);
  end
  logic [3:0] ala [0:{L-1}], alb [0:{L-1}], alar [0:{L-1}];
  always_ff @(posedge clk) for (int i = 0; i < {L}; i++) alar[i] <= ala[i];
{"".join(roms)}  logic signed [{aw - 1}:0] xs_a [0:{L-1}], xa1 [0:{L-1}], xa2 [0:{L-1}];
  logic [{2 * aw - 1}:0] sq_c [0:{L-1}], sqa1 [0:{L-1}], sqa2 [0:{L-1}];
{pa}  always_ff @(posedge clk) for (int i = 0; i < {L}; i++) begin xa1[i] <= xs_a[i]; sqa1[i] <= sq_c[i]; xa2[i] <= xa1[i]; sqa2[i] <= sqa1[i]; end
  logic v2, f2, l2; always_ff @(posedge clk) begin v2 <= v1c; f2 <= f1c; l2 <= l1c; end
{"".join(tree)}  logic vq [0:{levels}]; logic fq [0:{levels}]; logic lq [0:{levels}];
  always_comb begin vq[0] = v2; fq[0] = f2; lq[0] = l2; end
  always_ff @(posedge clk) for (int k = 1; k <= {levels}; k++) begin vq[k] <= vq[k-1]; fq[k] <= fq[k-1]; lq[k] <= lq[k-1]; end
  logic signed [{sw - 1}:0] s_acc; logic [{qw - 1}:0] q_acc; logic sdone;
  always_ff @(posedge clk) begin
    if (vq[{levels}]) begin
      s_acc <= fq[{levels}] ? {sw}'({rs}) : s_acc + {sw}'({rs});
      q_acc <= fq[{levels}] ? {qw}'({rqs}) : q_acc + {qw}'({rqs});
    end
    sdone <= lq[{levels}] & vq[{levels}];
  end
{tp}{setup}{pb}endmodule
"""
    lat = {"a_pipe": 5 + levels, "setup": lat_s, "b_pipe": 8, "chunks": chunks, "twopass": twopass, "overlap": ov}
    # steady-state row interval: overlapped rows are issued every `interval` cycles on the input side; the
    # setup of row r must be back in its idle state before row r+1's statistics finish
    cin = chunks + ((lat["a_pipe"] + 2 + chunks) if twopass else 0)
    lat["interval"] = max(cin + 1, lat_s + 4) if ov else row_cycles(lat)
    if ov:
        sv = sv.replace(f"{L} lane(s)\n", f"{L} lane(s), rows overlapped\n", 1)
    return sv, lat


# ---------------------------------------------------------------- verification

def pack(vals, w):
    return sum((v & ((1 << w) - 1)) << (w * i) for i, v in enumerate(vals))


def test_rows(fmt, rng, const):
    rows = []
    xw = 20 if fmt == "u20" else 8
    lo, hi = -(1 << (xw - 1)), (1 << (xw - 1)) - 1
    for r in range(10):
        scale = rng.choice([4, 64, 1024, 16384, 200000]) if fmt == "u20" else rng.choice([3, 10, 40, 120])
        row = [max(lo, min(hi, int(rng.gauss(0, scale)))) for _ in range(D)]
        row[3] = hi if r % 3 == 0 else row[3]          # the outlier channel
        rows.append(row)
    rows.append([lo if c % 2 else hi for c in range(D)])
    return rows


def testbench_overlap(name, const, rng):
    """Two concurrent streams: pass A (and V) issues a row every lat['interval'] cycles; pass B issues
    each row as soon as its parameters are ready. Also measures the achieved row interval at the output."""
    kind, lanes = parse(name)
    fmt, method, twopass = DESIGNS[kind]
    xw = 20 if fmt == "u20" else 8
    _, lat = rtl(name, const)
    chunks = lat["chunks"]
    rows = test_rows(fmt, rng, const)
    a_body, b_body = [], []
    for row in rows:
        want = ln_row(row, fmt, method, twopass, const)
        padded = row + [0] * (chunks * lanes - D)
        wpad = want + [0] * (chunks * lanes - D)
        used = chunks
        for k in range(chunks):
            ch = padded[k * lanes:(k + 1) * lanes]
            a_body.append(f"    xa = {lanes*xw}'h{pack(ch, xw):x}; a_valid = 1; a_first = {int(k == 0)}; "
                          f"a_last = {int(k == chunks - 1)}; @(negedge clk);\n")
        a_body.append("    a_valid = 0; a_first = 0; a_last = 0;\n")
        if twopass:
            a_body.append(f"    repeat ({lat['a_pipe'] + 2}) @(negedge clk);\n")
            used += lat["a_pipe"] + 2
            for k in range(chunks):
                ch = padded[k * lanes:(k + 1) * lanes]
                a_body.append(f"    xv = {lanes*xw}'h{pack(ch, xw):x}; v_valid = 1; v_first = {int(k == 0)}; "
                              f"v_last = {int(k == chunks - 1)}; @(negedge clk);\n")
            a_body.append("    v_valid = 0; v_first = 0; v_last = 0;\n")
            used += chunks
        if lat["interval"] > used:
            a_body.append(f"    repeat ({lat['interval'] - used}) @(negedge clk);\n")
        b_body.append("    while (s_ready !== 1'b1) @(negedge clk);\n    t_b[nb_rows] = cyc; nb_rows++;\n")
        for k in range(chunks):
            ch = padded[k * lanes:(k + 1) * lanes]
            wv = wpad[k * lanes:(k + 1) * lanes]
            b_body.append(f"    xb = {lanes*xw}'h{pack(ch, xw):x}; b_valid = 1; b_first = {int(k == 0)}; in_valid = 1; "
                          f"in_want = {lanes*OUT_BITS}'h{pack(wv, OUT_BITS):x}; @(negedge clk);\n")
        b_body.append("    b_valid = 0; b_first = 0; in_valid = 0;\n")
    w = lanes * OUT_BITS
    tp_decl = f"  logic [{lanes*xw-1}:0] xv = 0; logic v_valid = 0, v_first = 0, v_last = 0;\n" if twopass else ""
    L = lat["b_pipe"]
    n = len(rows)
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{lanes*xw-1}:0] xa = 0, xb = 0; logic a_valid = 0, a_first = 0, a_last = 0, b_valid = 0, b_first = 0;
{tp_decl}  logic s_ready; logic [{w-1}:0] yb;
  ln_unit dut(.*);
  integer errs = 0, checked = 0, cyc = 0, nb_rows = 0; integer t_b [0:{n - 1}];
  always @(posedge clk) cyc <= cyc + 1;
  logic in_valid = 0; logic [{w-1}:0] in_want = 0;
  logic vq [0:15]; logic [{w-1}:0] dq [0:15];
  initial for (int k = 0; k < 16; k++) vq[k] = 0;
  always_ff @(posedge clk) begin
    for (int k = 15; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want;
  end
  always @(negedge clk) if (vq[{L}-1]) begin checked++; if (yb !== dq[{L}-1]) begin errs++; if (errs < 5) $display("MISMATCH %h %h", yb, dq[{L}-1]); end end
  initial begin
    @(negedge clk);
{"".join(a_body)}  end
  initial begin
    @(negedge clk);
{"".join(b_body)}    repeat (20) @(negedge clk);
    if (dut.ovr) begin errs++; $display("OVERRUN"); end
    $display("INTERVAL %0d", (t_b[{n - 1}] - t_b[1]) / {n - 2});
    $display("CHECKED %0d ERRORS %0d", checked, errs);
    $finish;
  end
endmodule
"""


def testbench(name, const, rng):
    if overlapped(name):
        return testbench_overlap(name, const, rng)
    kind, lanes = parse(name)
    fmt, method, twopass = DESIGNS[kind]
    xw = 20 if fmt == "u20" else 8
    _, lat = rtl(name, const)
    chunks = lat["chunks"]
    body = []
    for row in test_rows(fmt, rng, const):
        want = ln_row(row, fmt, method, twopass, const)
        padded = row + [0] * (chunks * lanes - D)
        wpad = want + [0] * (chunks * lanes - D)
        # padded channels have A = B = 0 in the ROMs, so their output is 0 unless clamped (never)
        for k in range(chunks):
            ch = padded[k * lanes:(k + 1) * lanes]
            body.append(f"    xa = {lanes*xw}'h{pack(ch, xw):x}; a_valid = 1; a_first = {int(k == 0)}; "
                        f"a_last = {int(k == chunks - 1)}; @(negedge clk);\n")
        body.append("    a_valid = 0; a_first = 0; a_last = 0;\n")
        if twopass:
            body.append(f"    repeat ({lat['a_pipe'] + 2}) @(negedge clk);   // S final before pass V\n")
            for k in range(chunks):
                ch = padded[k * lanes:(k + 1) * lanes]
                body.append(f"    xv = {lanes*xw}'h{pack(ch, xw):x}; v_valid = 1; v_first = {int(k == 0)}; "
                            f"v_last = {int(k == chunks - 1)}; @(negedge clk);\n")
            body.append("    v_valid = 0; v_first = 0; v_last = 0;\n")
        body.append("    repeat (4) @(negedge clk); while (!s_ready) @(negedge clk);\n")
        for k in range(chunks):
            ch = padded[k * lanes:(k + 1) * lanes]
            wv = wpad[k * lanes:(k + 1) * lanes]
            body.append(f"    xb = {lanes*xw}'h{pack(ch, xw):x}; b_valid = 1; b_first = {int(k == 0)}; in_valid = 1; "
                        f"in_want = {lanes*OUT_BITS}'h{pack(wv, OUT_BITS):x}; @(negedge clk);\n")
        body.append("    b_valid = 0; b_first = 0; in_valid = 0; repeat (12) @(negedge clk);\n")
    w = lanes * OUT_BITS
    tp_decl = f"  logic [{lanes*xw-1}:0] xv = 0; logic v_valid = 0, v_first = 0, v_last = 0;\n" if twopass else ""
    L = lat["b_pipe"]
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{lanes*xw-1}:0] xa = 0, xb = 0; logic a_valid = 0, a_first = 0, a_last = 0, b_valid = 0, b_first = 0;
{tp_decl}  logic s_ready; logic [{w-1}:0] yb;
  ln_unit dut(.*);
  integer errs = 0, checked = 0;
  logic in_valid = 0; logic [{w-1}:0] in_want = 0;
  logic vq [0:15]; logic [{w-1}:0] dq [0:15];
  initial for (int k = 0; k < 16; k++) vq[k] = 0;
  always_ff @(posedge clk) begin
    for (int k = 15; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want;
  end
  always @(negedge clk) if (vq[{L}-1]) begin checked++; if (yb !== dq[{L}-1]) begin errs++; if (errs < 5) $display("MISMATCH %h %h", yb, dq[{L}-1]); end end
  initial begin
    @(negedge clk);
{"".join(body)}    repeat (20) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", checked, errs);
    $finish;
  end
endmodule
"""


NAMES = [f"{k}1" for k in DESIGNS]


def verify(names) -> int:
    const = constants()[RTL_INSTANCE]
    rng = random.Random(9)
    fails = 0
    for name in names:
        sv, lat = rtl(name, const)
        d = base.BUILD / "layernorm" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(name, const, rng), encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0") and not last[-1].startswith("CHECKED 0 ")
        iv = [l for l in text.splitlines() if l.startswith("INTERVAL") or l.startswith("OVERRUN")]
        fails += not ok
        print(f"{name:14s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-900:]}  {' '.join(iv)}  "
              f"lat={lat}", flush=True)
    return fails


def row_cycles(lat, chunks=None):
    c = lat["chunks"] if chunks is None else chunks
    return (c + lat["a_pipe"] + 1) + ((c + 4) if lat["twopass"] else 0) + lat["setup"] + (c + lat["b_pipe"])


def implement_all(names) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import VivadoError, _parse_utilization, implement
    const = constants()[RTL_INSTANCE]

    def run(name):
        sv, lat = rtl(name, const)
        d = base.BUILD / "vivado-layernorm" / name
        try:
            implement(sv, "ln_unit", d, part=base.PART, target_ns=2.5, clocked=True, out_of_context=True)
        except VivadoError:
            if not (d / "slack.rpt").exists():   # Vivado 2019.1 sometimes crashes on exit after reporting
                raise
        u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
        wns = float((d / "slack.rpt").read_text().split()[0])
        per = 2.5 - wns
        row = dict(design=name, luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0), flip_flops=u.get("flip_flops", 0),
                   dsps=u.get("dsps", u.get("dsp48", 0)), bram=u.get("bram", 0), wns_ns=wns, achieved_ns=per,
                   fmax_mhz=1000 / per, latency=lat, row_cycles=row_cycles(lat), row_ns=row_cycles(lat) * per,
                   interval_cycles=lat["interval"], interval_ns=lat["interval"] * per)
        row["pct"] = {k: 100.0 * row[k] / cap for k, cap in base.DEVICE.items()}
        print(f"{name:14s} LUT {row['luts']:5d} FF {row['flip_flops']:5d} DSP {row['dsps']:3d} BRAM {row['bram']:4} "
              f"F_max {row['fmax_mhz']:6.1f}  row {row['row_cycles']} cyc {row['row_ns']:.0f} ns", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, names))
    if HW_OUT.exists():
        rows = [r for r in json.loads(HW_OUT.read_text())["results"] if r["design"] not in names] + rows
    HW_OUT.write_text(json.dumps(dict(description="LayerNorm units (see layernorm_hw.py), instance LN2 constants, "
                                      "Vivado 2019.1 OOC, 2.5 ns target. row = one 312-wide row: stats pass + "
                                      "(two-pass: second pass) + setup + normalize pass.",
                                      part=base.PART, results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HW_OUT}")


def torch_model(kind, inst):
    """Batched integer model identical to ln_row, as a patched F.layer_norm."""
    import torch

    fmt, method, twopass = DESIGNS[kind]
    cnt = [0]
    tabs = {b: torch.zeros(1 << b, dtype=torch.int64) for b in (4, 6, 8)}
    for b, t in tabs.items():
        for i, v in lut_table(b).items():
            t[i] = v

    def isqrt(x):
        r = torch.floor(torch.sqrt(x.double())).to(torch.int64)
        r = torch.where(r * r > x, r - 1, r)
        return torch.where((r + 1) * (r + 1) <= x, r + 1, r)

    def rsq(mf):
        if method == "exact":
            return isqrt(torch.div(torch.full_like(mf, 1 << (2 * RB + MB)), mf, rounding_mode="floor"))
        b = int(method[3:] if method.startswith("lut") else method[2:].split("x")[0])
        rq = tabs[b][mf >> (MB + 2 - b)]
        if method.startswith("nr"):
            for _ in range(int(method.split("x")[1])):
                t = (mf * rq * rq) >> (MB + RB)
                rq = (rq * ((3 << RB) - t)) >> (RB + 1)
        return rq

    def shift(v, s):   # v >> s for s >= 0, v << -s otherwise (per-row s)
        return torch.where(s >= 0, v >> s.clamp(min=0), v << (-s).clamp(min=0))

    def fn(x, shape, weight=None, bias=None, eps=1e-5):
        i = cnt[0] % 9
        cnt[0] += 1
        c = inst[i]
        xd = x.double()
        if fmt == "u20":
            q = torch.clamp(torch.round(xd / (c["xr"] / 2 ** 19)), -(1 << 19), (1 << 19) - 1).to(torch.int64)
            xi, sq = q, q * q
        else:
            rc = torch.tensor(c["ptf_range"], dtype=torch.float64)
            al = torch.tensor(c["alpha"], dtype=torch.int64)
            q = torch.clamp(torch.round(xd / (rc / 128)), -128, 127).to(torch.int64)
            xi = q << al
            if fmt == "ptf8":
                sq = (q * q) << (2 * al)
            else:
                a = q.abs()
                s_ = torch.where(a >= 64, 4, torch.where(a >= 16, 2, 0))
                qc = a >> s_
                sq = (qc * qc) << (2 * s_ + 2 * al)
        S = xi.sum(-1, keepdim=True)
        if twopass:
            V = torch.div(((D * xi - S) ** 2).sum(-1, keepdim=True), D, rounding_mode="floor")
        else:
            V = D * sq.sum(-1, keepdim=True) - S * S
        V = V.clamp(min=1)
        p = torch.floor(torch.log2(V.double())).to(torch.int64)
        p = torch.where((1 << p) > V, p - 1, torch.where((1 << (p + 1)) <= V, p + 1, p))
        e = p - (p & 1)
        mf = shift(V, e - MB)
        rq = rsq(mf)
        npv = shift(D * xi - S, e // 2 - NZ)
        zq = (npv * rq) >> (RB + NZ - Z)
        Aq = torch.tensor(c["Aq"], dtype=torch.int64)
        B = torch.tensor(c["B"], dtype=torch.int64)
        s2 = Z - c["ga"]
        y = ((zq * Aq + (1 << (s2 - 1))) >> s2) + B
        y = y.clamp(-(1 << (OUT_BITS - 1)), (1 << (OUT_BITS - 1)) - 1)
        return (y.double() * c["ys"]).to(x.dtype)

    return fn, cnt


def accuracy() -> None:
    sys.path.insert(0, str(ROOT))
    import layernorm_stats as LS
    torch, model, batches = LS.load()
    import torch.nn.functional as F
    from lutc.trained_benchmark import _mcnemar_exact

    inst = constants()
    orig = F.layer_norm

    def run(fn, c=None):
        torch.nn.functional.layer_norm = fn
        if c is not None:
            c[0] = 0
        preds, labels = [], []
        try:
            with torch.inference_mode():
                for bt in batches:
                    preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += bt["labels"].tolist()
        finally:
            torch.nn.functional.layer_norm = orig
        return preds, labels

    ref, labels = run(orig)
    fp32 = sum(p == l for p, l in zip(ref, labels))
    # cross-check: the batched model equals the per-row model on real LN2 input rows
    rows = []
    for kind in DESIGNS:
        fn, c = torch_model(kind, inst)
        pr, _ = run(fn, c)
        k = sum(p == l for p, l in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + k - fp32) // 2
        rows.append(dict(design=kind, correct=k, accuracy=k / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g)))
        print(f"{kind:12s} {100 * k / len(labels):6.2f}%  flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)
    ACC_OUT.write_text(json.dumps(dict(fp32_correct=fp32, total=len(labels), results=rows), indent=2) + "\n",
                       encoding="utf-8")
    print(f"wrote {ACC_OUT}")


def crosscheck() -> None:
    """Batched torch model == per-row integer model (which the RTL matches) on random rows."""
    import torch
    inst = constants()
    rng = random.Random(4)
    for kind in DESIGNS:
        fmt, method, twopass = DESIGNS[kind]
        fn, cnt = torch_model(kind, inst)
        c = inst[RTL_INSTANCE]
        bad = 0
        for _ in range(20):
            xs = [rng.gauss(0, rng.choice([0.5, 2, 20])) for _ in range(D)]
            xs[3] = rng.choice([0.0, 900.0, -3000.0])
            cnt[0] = RTL_INSTANCE
            y = fn(torch.tensor([xs], dtype=torch.float64), (D,))
            if fmt == "u20":
                q = [max(-(1 << 19), min((1 << 19) - 1, round(v / (c["xr"] / 2 ** 19)))) for v in xs]
            else:
                q = [max(-128, min(127, round(v / (c["ptf_range"][j] / 128)))) for j, v in enumerate(xs)]
            want = ln_row(q, fmt, method, twopass, c)
            got = [round(float(v) / c["ys"]) for v in y[0]]
            bad += sum(a != b for a, b in zip(got, want))
        print(f"{kind:12s} {'OK' if bad == 0 else f'{bad} MISMATCHES'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    names = sys.argv[2:] or NAMES
    if cmd == "calibrate":
        calibrate()
    elif cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    elif cmd == "crosscheck":
        crosscheck()
    elif cmd == "implement":
        implement_all(names)
    elif cmd == "accuracy":
        accuracy()
