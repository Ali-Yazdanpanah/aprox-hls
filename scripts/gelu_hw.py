"""GELU for integer TinyBERT: bit-exact integer models of the methods, and SST-2 accuracy.

Contract (widths from scripts/gelu_stats.py):

  input   X, 16-bit signed, x = X * 2**-FI[layer]; FI from the calibrated power-of-two input range
  output  Y, 12-bit signed, y = Y * 2**-FO[layer]; FO from the calibrated output range
  one unit serves all 4 layers: X is aligned to IR = 12 fraction bits (XA = X << (IR - FI)), every
  method computes GELU at resolution 2**-IR, then one rounding shift by IR - FO gives Y

Methods:
  full      GELU(x) = ReLU(x) - h(|x|), h(a) = a * Phi(-a), h tabulated at full resolution on [0, 4)
            (16,384 entries); beyond |x| >= 4, GELU = ReLU (h(4) = 1.3e-4 < half an output LSB)
  rh{b}     same, h from a 2**b-entry table (bucket midpoints), no multiply
  rhi{b}    same, h linearly interpolated between 2**b + 1 table points, one small multiply
  pwl{K}    GELU piecewise linear on [-4, 4), K uniform chord segments (slope, intercept ROM), one
            multiply; ReLU outside (NN-LUT / PWL family)
  rom{b}    input rounded to b bits in the same range, then a direct 2**b-entry table of exact
            GELU per layer (the "quantized input + LUT" approach)
  ibert     I-BERT i-GELU: x/2 * (1 + L(x / sqrt 2)), L a clipped 2nd-order erf polynomial, all
            integer, final requantization by a constant multiply
  peano     PEANO-ViT 7-segment non-uniform PWL (comparator segment select), one multiply
  shiftgelu I-ViT ShiftGELU in its sign-dependent per-element form (SD-ShiftGELU): x * sigma(1.702 x), 1.702 x and log2 e by shifts, 2**-u by
            (1 - f/2) >> q, sigma by an integer divide to K_DIV bits (sigma per element, not per row)
  relu      ReLU in place of GELU, no retraining (accuracy reference only)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gelu_stats as GS  # noqa: E402
import layernorm_stats as LS  # noqa: E402

ROOT = LS.ROOT
STATS = ROOT / "docs/measurements/gelu-stats--tinybert-sst2-len128.json"
ACC_OUT = ROOT / "docs/measurements/gelu-accuracy--tinybert-sst2.json"
XB, YB, IR = 16, 12, 12
WIN = 4 << IR                    # |x| < 4 at resolution 2**-IR
K_DIV = 12                       # ShiftGELU sigmoid quotient bits
KB = 16                          # PWL slope fraction bits

METHODS = ["full", "rh8", "rh6", "rh4", "rhi6", "rhi4", "pwl16", "pwl8", "peano", "rom10", "rom8", "ibert", "shiftgelu",
           "relu"]


def formats():
    s = json.loads(STATS.read_text())
    fi = [XB - 1 - int(math.log2(r)) for r in s["calibrated_input_range"]]
    fo = [YB - 1 - int(math.log2(r)) for r in s["calibrated_output_range"]]
    return fi, fo


def phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def gelu_f(x):
    return x * phi(x)


def h_f(a):
    return a * phi(-a)


def h_table(b):
    """2**b bucket-midpoint values of h at resolution 2**-IR, a in [0, 4)."""
    w = 4 / 2 ** b
    return [round(h_f((j + 0.5) * w) * 2 ** IR) for j in range(2 ** b)]


def h_points(b):
    w = 4 / 2 ** b
    return [round(h_f(j * w) * 2 ** IR) for j in range(2 ** b + 1)]


def h_full():
    return [round(h_f(a / 2 ** IR) * 2 ** IR) for a in range(WIN)]


def pwl_table(k):
    """K chord segments on [-4, 4): (slope * 2**KB, intercept * 2**IR) per segment."""
    w = 8 / k
    out = []
    for j in range(k):
        e0, e1 = -4 + j * w, -4 + (j + 1) * w
        s = (gelu_f(e1) - gelu_f(e0)) / w
        out.append((round(s * 2 ** KB), round((gelu_f(e0) - s * e0) * 2 ** IR)))
    return out


PEANO_BP = [-2.1, -0.75, 0.0, 0.5]                 # inner breakpoints; 0 below -3, x above 3 (PEANO-ViT)
PEANO_BP_Q = [round(q * 2 ** IR) for q in PEANO_BP]


def peano_table():
    """PEANO-ViT's 7-segment GELU (breakpoints -3, -2.1, -0.75, 0, 0.5, 3); chord coefficients on the
    5 inner segments (the paper's own coefficients are not given in the text)."""
    edges = [-3.0] + PEANO_BP + [3.0]
    out = []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        s = (gelu_f(e1) - gelu_f(e0)) / (e1 - e0)
        out.append((round(s * 2 ** KB), round((gelu_f(e0) - s * e0) * 2 ** IR)))
    return out


def rom_table(b, fi, fo):
    """Direct table: b-bit input code (same range as the 16-bit input) -> 12-bit output code."""
    lo, hi = -(1 << (YB - 1)), (1 << (YB - 1)) - 1
    step = 2.0 ** (XB - b - fi)
    return [max(lo, min(hi, round(gelu_f(c * step) * 2 ** fo))) for c in range(-(1 << (b - 1)), 1 << (b - 1))]


def ibert_consts(fi):
    a, b = -0.2888, -1.769
    s = 2.0 ** -fi / math.sqrt(2)                 # erf input scale
    qb = math.floor(b / s)
    qc = math.floor(1 / (a * s * s))
    s_erf = a * s * s
    q1 = math.floor(1 / s_erf)
    return qb, qc, q1


IB_M, IB_MS = round(0.2888 * 2 ** 16), 16          # |a| as a 16-bit constant multiplier


def model(method, X, fi, fo):
    """Integer model on a torch int64 tensor of 16-bit input codes; returns 12-bit output codes."""
    import torch

    lo, hi = -(1 << (YB - 1)), (1 << (YB - 1)) - 1
    sh = IR - fi
    XA = X << sh
    a = XA.abs()
    relu = XA.clamp(min=0)
    inwin = a < WIN
    rsh = IR - fo

    def out(v):
        return ((v + (1 << (rsh - 1))) >> rsh).clamp(lo, hi)

    if method == "relu":
        return out(relu)
    if method == "full":
        t = torch.tensor(h_full(), dtype=torch.int64)
        return out(torch.where(inwin, relu - t[a.clamp(max=WIN - 1)], relu))
    if method.startswith("rhi"):
        b = int(method[3:])
        p = torch.tensor(h_points(b), dtype=torch.int64)
        ac = a.clamp(max=WIN - 1)
        j = ac >> (IR + 2 - b)
        f = ac & ((1 << (IR + 2 - b)) - 1)
        hv = p[j] + (((p[j + 1] - p[j]) * f) >> (IR + 2 - b))
        return out(torch.where(inwin, relu - hv, relu))
    if method.startswith("rh"):
        b = int(method[2:])
        t = torch.tensor(h_table(b), dtype=torch.int64)
        j = a.clamp(max=WIN - 1) >> (IR + 2 - b)
        return out(torch.where(inwin, relu - t[j], relu))
    if method.startswith("pwl"):
        k = int(method[3:])
        tab = pwl_table(k)
        s = torch.tensor([t[0] for t in tab], dtype=torch.int64)
        c = torch.tensor([t[1] for t in tab], dtype=torch.int64)
        j = ((XA.clamp(-WIN, WIN - 1) + WIN) >> (IR + 3 - int(math.log2(k))))
        v = ((s[j] * XA) >> KB) + c[j]
        return out(torch.where(inwin, v, relu))
    if method == "peano":
        tab = peano_table()
        s = torch.tensor([t[0] for t in tab], dtype=torch.int64)
        c = torch.tensor([t[1] for t in tab], dtype=torch.int64)
        j = sum((XA >= q).long() for q in PEANO_BP_Q)
        v = ((s[j] * XA) >> KB) + c[j]
        pin = (XA >= -3 * (1 << IR)) & (XA < 3 * (1 << IR))
        return out(torch.where(pin, v, relu))
    if method.startswith("rom"):
        b = int(method[3:])
        t = torch.tensor(rom_table(b, fi, fo), dtype=torch.int64)
        xb = ((X + (1 << (XB - b - 1))) >> (XB - b)).clamp(-(1 << (b - 1)), (1 << (b - 1)) - 1)
        return t[xb + (1 << (b - 1))]
    if method == "ibert":
        qb, qc, q1 = ibert_consts(fi)
        q = X
        sgn = torch.sign(q)
        qa = torch.minimum(q.abs(), torch.tensor(-qb))
        ql = sgn * ((qa + qb) ** 2 + qc)
        qo = q * (ql + q1)                          # scale S * S_erf / 2 = a * S**3 / 4 (a < 0)
        # y = qo * a * 2**(-3 fi - 2); Y = round(y * 2**fo) = round(-qo * |a| * 2**(fo - 3 fi - 2))
        n = IB_MS + 3 * fi + 2 - fo
        return ((-qo * IB_M + (1 << (n - 1))) >> n).clamp(lo, hi)
    if method == "shiftgelu":
        # z = 1.702 x ~ x + x/2 + x/8 + x/16 (I-ViT), at resolution 2**-IR
        z = XA + (XA >> 1) + (XA >> 3) + (XA >> 4)
        u = z.abs()                                   # e^{-|z|} = 2^{-|z| log2 e}
        ul = u + (u >> 1) - (u >> 4)                  # * log2 e ~ 1.4375
        q = (ul >> IR).clamp(max=31)
        f = ul & ((1 << IR) - 1)
        e = ((1 << IR) - (f >> 1)) >> q               # 2^{-f} ~ 1 - f/2, then >> q; e in (0, 1] at 2**-IR
        one = 1 << IR
        num = torch.where(z >= 0, torch.full_like(e, one), e)
        sig = (num << K_DIV) // (one + e)             # sigma(z) to K_DIV fraction bits
        v = (XA * sig) >> K_DIV
        return out(v)
    raise ValueError(method)


def accuracy() -> None:
    torch, model_, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact
    fi, fo = formats()
    lo, hi = -(1 << (XB - 1)), (1 << (XB - 1)) - 1

    ref, labels = GS.run(torch, model_, batches)
    fp32 = sum(p == l for p, l in zip(ref, labels))
    rows = []
    for m in METHODS:
        def fn(x, i, m=m):
            X = torch.clamp(torch.round(x.double() * 2 ** fi[i]), lo, hi).long()
            return (model(m, X, fi[i], fo[i]).double() * 2.0 ** -fo[i]).to(x.dtype)
        pr, _ = GS.run(torch, model_, batches, fn)
        c = sum(p == l for p, l in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + c - fp32) // 2
        rows.append(dict(design=m, correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g)))
        print(f"{m:10s} {100 * c / len(labels):6.2f}%  flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)
    ACC_OUT.write_text(json.dumps(dict(fp32_correct=fp32, total=len(labels), input_frac=fi, output_frac=fo,
                                       results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {ACC_OUT}")


def error_table() -> None:
    """Max / mean absolute error in output LSBs vs exact rounded GELU, over every 16-bit input, per layer."""
    import torch
    fi, fo = formats()
    X = torch.arange(-(1 << (XB - 1)), 1 << (XB - 1), dtype=torch.int64)
    for m in METHODS:
        errs = []
        for i in range(4):
            ex = torch.tensor([round(gelu_f(v * 2.0 ** -fi[i]) * 2 ** fo[i]) for v in X.tolist()]).clamp(-2048, 2047)
            d = (model(m, X, fi[i], fo[i]) - ex).abs()
            errs.append(f"L{i} max {int(d.max()):4d} mean {float(d.double().mean()):.4f}")
        print(f"{m:10s} " + " | ".join(errs), flush=True)


if __name__ == "__main__":
    {"accuracy": accuracy, "error": error_table}[sys.argv[1]]()
