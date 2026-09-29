"""Bit-exact integer models of LayerNorm methods from the 2020-2026 literature, on TinyBERT.

Common contract (widths from scripts/layernorm_stats.py and layernorm_ptf.py):

  input   x_int, 20-bit signed, one power-of-two scale per LayerNorm instance ("u20"), or
          8-bit signed with a per-channel power-of-two scale ("ptf8", FQ-ViT PTF, full shift span)
  stats   S = sum x, Q = sum x^2 over the 312 channels (exact integers), V = D*Q - S^2
          (one pass; no division by D anywhere: (x - mean)/sigma = (D*x - S) * V^-1/2)
  1/sqrt  r ~ V^-1/2, the method under test
  output  y_int = round(A_c * (D*x - S) * r) + B_c, 12-bit signed with one power-of-two scale
          per instance; A_c = gamma_c / s_y and B_c = beta_c / s_y folded per channel (SOLE-style)

rsqrt methods (V normalized by a leading-one detector to m in [1, 4) with even exponent):
  exact      floor-exact reciprocal square root to RB = 24 bits (isqrt + reciprocal, the I-BERT family)
  lut{b}     table of 2**b entries indexed by m's top bits, no refinement (Lu'20, SOLE, HG-PIPE, PEANO)
  nr{b}x{k}  2**b-entry seed then k multiply-only Newton steps r <- r*(3 - m*r*r)/2 (HAAN, Choi'26)
  magic      fast inverse sqrt: exponent-halving bit trick on the normalized value + 1 Newton step

statistics variants (on ptf8 inputs):
  sole       SOLE's dynamic compression: each 8-bit |x| squared from its top 4 significant bits
             (x >> 4 or x >> 2 then squared, shifted back), approximate Q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402

OUT = LS.ROOT / "docs/measurements/layernorm-variants-accuracy--tinybert-sst2.json"
D = 312
RB = 24          # fraction bits kept for 1/sqrt mantissa in the exact method and Newton results
OUT_BITS = 12
GW = 16          # A_c quantized to GW signed bits with one power-of-two scale per instance


def rsqrt_mantissa(m, method):
    """1/sqrt(m) for m in [1, 4) (float tensor), as the method computes it (returns float)."""
    import torch

    if method == "exact":
        return torch.floor(torch.rsqrt(m) * 2 ** RB) / 2 ** RB
    if method.startswith("lut"):
        b = int(method[3:])
        idx = torch.floor((m - 1) / 3 * 2 ** b).clamp(max=2 ** b - 1)
        mid = 1 + (idx + 0.5) * 3 / 2 ** b
        return torch.round(torch.rsqrt(mid) * 2 ** RB) / 2 ** RB
    if method.startswith("nr"):
        b, k = (int(v) for v in method[2:].split("x"))
        idx = torch.floor((m - 1) / 3 * 2 ** b).clamp(max=2 ** b - 1)
        r = torch.round(torch.rsqrt(1 + (idx + 0.5) * 3 / 2 ** b) * 2 ** RB) / 2 ** RB
        for _ in range(k):
            r = torch.floor(r * (3 - m * r * r) / 2 * 2 ** RB) / 2 ** RB
        return r
    if method == "magic":
        # log2 of m in [1,4) by linear interpolation of the mantissa (the bit trick), halve, negate
        lg = torch.where(m < 2, m - 1, 1 + (m - 2) / 2)
        r = torch.exp2(torch.floor(-lg / 2)) * (1 + (-lg / 2 - torch.floor(-lg / 2)))   # antilog, Mitchell
        r = r * 0.9661   # the magic constant's bias correction, as in 0x5f3759df
        r = torch.floor(r * (3 - m * r * r) / 2 * 2 ** RB) / 2 ** RB
        return r
    raise ValueError(method)


def make_ln(method, fmt, xr, yr, chr_, stats="exact"):
    """A patched F.layer_norm computing the integer model; instance ranges from calibration."""
    import torch

    cnt = [0]

    def fn(x, shape, weight=None, bias=None, eps=1e-5):
        i = cnt[0] % 9
        cnt[0] += 1
        xd = x.double()
        if fmt == "u20":
            step = torch.tensor(xr[i] / 2 ** 19, dtype=torch.float64)
            xi = torch.clamp(torch.round(xd / step), -2 ** 19, 2 ** 19 - 1)
            sq = xi * xi
        else:  # ptf8: per-channel power-of-two scale, aligned to the smallest channel range
            rc = chr_[i].double()
            base = rc.min()
            shift = torch.round(torch.log2(rc / base))
            q = torch.clamp(torch.round(xd / (rc / 2 ** 7)), -128, 127)
            xi = q * torch.exp2(shift)          # aligned integer, units base/2**7
            if stats == "sole":
                a = q.abs()
                sh = torch.where(a >= 64, 4.0, torch.where(a >= 16, 2.0, 0.0))
                qc = torch.floor(a / torch.exp2(sh))
                sq = (qc * qc) * torch.exp2(2 * sh) * torch.exp2(2 * shift)
            else:
                sq = xi * xi
            step = base / 2 ** 7
        S = xi.sum(-1, keepdim=True)
        Q = sq.sum(-1, keepdim=True)
        V = (D * Q - S * S).clamp(min=1)
        e = torch.floor(torch.log2(V) / 2) * 2          # even exponent: m = V / 2**e in [1, 4)
        m = V / torch.exp2(e)
        r = rsqrt_mantissa(m, method) * torch.exp2(-e / 2)
        z = (D * xi - S) * r                              # (x - mean) / sigma
        ys = yr[i] / 2 ** (OUT_BITS - 1)
        g = weight.double() / ys
        gs = 2.0 ** (math.ceil(math.log2(float(g.abs().max()))) - (GW - 1))
        A = torch.round(g / gs) * gs
        B = torch.round(bias.double() / ys)
        yi = torch.clamp(torch.round(A * z) + B, -2 ** (OUT_BITS - 1), 2 ** (OUT_BITS - 1) - 1)
        return (yi * ys).to(x.dtype)

    return fn, cnt


def main() -> None:
    torch, model, batches = LS.load()
    _, _, cal_batches = LS.load("train", 256)
    import torch.nn.functional as F
    from lutc.trained_benchmark import _mcnemar_exact

    orig = F.layer_norm
    cnt = [0]
    xmax, ymax, chmax = [0.0] * 9, [0.0] * 9, [None] * 9

    def cal(x, shape, w=None, b=None, eps=1e-5):
        i = cnt[0] % 9
        cnt[0] += 1
        y = orig(x, shape, w, b, eps)
        xmax[i] = max(xmax[i], float(x.abs().max()))
        ymax[i] = max(ymax[i], float(y.abs().max()))
        m = x.abs().amax(dim=tuple(range(x.ndim - 1)))
        chmax[i] = m if chmax[i] is None else torch.maximum(chmax[i], m)
        return y

    def run(fn, bs, c=None):
        torch.nn.functional.layer_norm = fn
        preds, labels = [], []
        if c is not None:
            c[0] = 0
        try:
            with torch.inference_mode():
                for bt in bs:
                    preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += bt["labels"].tolist()
        finally:
            torch.nn.functional.layer_norm = orig
        return preds, labels

    run(cal, cal_batches, cnt)
    xr = [2.0 ** math.ceil(math.log2(v)) for v in xmax]
    yr = [2.0 ** math.ceil(math.log2(v)) for v in ymax]
    chr_ = [torch.exp2(torch.ceil(torch.log2(m.clamp(min=1e-6)))) for m in chmax]
    ref, labels = run(orig, batches)
    fp32 = sum(p == l for p, l in zip(ref, labels))
    print(f"fp32 {100 * fp32 / len(labels):.2f}%")
    configs = [("exact", "u20", "exact"), ("nr6x1", "u20", "exact"), ("nr4x1", "u20", "exact"),
               ("nr4x2", "u20", "exact"), ("lut8", "u20", "exact"), ("lut6", "u20", "exact"),
               ("lut4", "u20", "exact"), ("magic", "u20", "exact"),
               ("exact", "ptf8", "exact"), ("nr6x1", "ptf8", "exact"), ("nr6x1", "ptf8", "sole")]
    rows = []
    for method, fmt, stats in configs:
        fn, c = make_ln(method, fmt, xr, yr, chr_, stats)
        pr, _ = run(fn, batches, c)
        k = sum(p == l for p, l in zip(pr, labels))
        fl = sum(a != q for a, q in zip(pr, ref))
        g = (fl + k - fp32) // 2
        name = f"{fmt}/{stats}/{method}"
        rows.append(dict(config=name, rsqrt=method, input=fmt, stats=stats, correct=k, accuracy=k / len(labels),
                         flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g)))
        print(f"{name:22s} acc {100 * k / len(labels):6.2f}%  flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)
    OUT.write_text(json.dumps(dict(fp32_correct=fp32, total=len(labels), input_ranges=xr, output_ranges=yr,
                                   results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
