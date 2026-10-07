"""FP32 candidate filter on LUT-LLM-style per-position FP32 codebooks (TinyBERT), measured on real activations.

The INT8 filter's candidate lists came from enumerating every INT8 input. In FP32 the lists are computed
geometrically and conservatively, so the filter stays exact for any real input:

  per pair position: an n x n grid over [lo, hi] per axis (the span of that position's centroids, widened by
  --margin); inputs beyond the span land in edge cells that extend to infinity on that side.
  centroid i is a candidate of cell B if  dmin_inf(B, c_i) <= min_j dmax_inf(B, c_j)
  (its closest possible L-infinity distance to the box is no larger than the smallest worst-case distance of any
  centroid; a superset of the true winners, never missing one). For an unbounded edge cell dmax is infinite on
  the open side, so the test is evaluated on the bounded coordinate only where possible (see code).

Codebooks: per position (q/k/v share an input: 4,272 positions), 64 centroids, FP32 L-infinity k-means on 256 SST-2
training sentences (LUT-LLM's layer-wise k-means init). Measured on SST-2 validation activations (live tokens):
exactness against a full FP32 search, candidates per assignment, passes for Kc distance units, share of inputs in
unbounded cells, and table memory (6-bit indices).

  uv run python scripts/fp32_filter_size.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402

ROOT = LS.ROOT
OUT = ROOT / "docs/measurements/fp32-filter--tinybert-sst2.json"
GROUPS = {"qkv": ("attention.self.query",), "attn_out": ("attention.output.dense",),
          "ffn_up": ("intermediate.dense",), "ffn_down": ("output.dense",)}


def collect(model, batches, max_rows=None):
    rows, mask, hs = {}, {}, []
    enc = model.bert.encoder.layer

    def hook(key):
        def f(_m, inputs):
            x = inputs[0][mask["m"].bool()].float()
            rows.setdefault(key, []).append(x)
        return f
    for l, layer in enumerate(enc):
        for g, names in GROUPS.items():
            hs.append(layer.get_submodule(names[0]).register_forward_pre_hook(hook((l, g))))
    with torch.inference_mode():
        for bt in batches:
            mask["m"] = bt["attention_mask"]
            model(**{k: v for k, v in bt.items() if k != "labels"})
    for h in hs:
        h.remove()
    keys = sorted(rows)
    X = torch.cat([torch.cat(rows[k]).reshape(-1, torch.cat(rows[k]).shape[1] // 2, 2).transpose(0, 1) for k in keys])
    return X                                                               # [positions, tokens, 2]


def linf_argmin(x, c):
    """x [P, T, 2], c [P, K, 2] -> [P, T] nearest (L-inf, lowest index on ties)."""
    out = torch.empty(x.shape[:2], dtype=torch.long)
    for s in range(0, x.shape[0], 32):
        d = (x[s:s + 32, :, None, :] - c[s:s + 32, None, :, :]).abs().amax(-1)
        out[s:s + 32] = d.argmin(-1)
    return out


def candidates(c, lo, hi, n):
    """c [P, K, 2]; per-position grid bounds lo, hi [P, 2]. Returns cand [P, n, n, K] bool.
    Cell (iy, ix) spans [edges[i], edges[i+1]] per axis; edge cells are open (to +-inf) on the outer side."""
    P, K, _ = c.shape
    e = lo[:, None, :] + (hi - lo)[:, None, :] * torch.linspace(0, 1, n + 1)[None, :, None]   # [P, n+1, 2]
    blo = e[:, :-1, :].clone()
    bhi = e[:, 1:, :].clone()
    blo[:, 0, :] = -float("inf")
    bhi[:, -1, :] = float("inf")
    cand = torch.zeros(P, n, n, K, dtype=torch.bool)
    for iy in range(n):
        for ix in range(n):
            lx, hx = blo[:, ix, 0], bhi[:, ix, 0]                         # [P]
            ly, hy = blo[:, iy, 1], bhi[:, iy, 1]
            cx, cy = c[..., 0], c[..., 1]                                 # [P, K]
            dxmin = torch.clamp(torch.maximum(lx[:, None] - cx, cx - hx[:, None]), min=0)
            dymin = torch.clamp(torch.maximum(ly[:, None] - cy, cy - hy[:, None]), min=0)
            dmin = torch.maximum(dxmin, dymin)
            dxmax = torch.maximum((cx - lx[:, None]).abs(), (hx[:, None] - cx).abs())
            dymax = torch.maximum((cy - ly[:, None]).abs(), (hy[:, None] - cy).abs())
            dmax = torch.maximum(dxmax, dymax)                            # inf for open cells
            bound = dmax.amin(-1, keepdim=True)
            cand[:, iy, ix] = dmin <= bound
    return cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2048)
    ap.add_argument("--ns", default="4,8,16")
    ap.add_argument("--kcs", default="4,8")
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--val-tokens", type=int, default=4000)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch_, model, val = LS.load()
    _, _, cal = LS.load("train", 256)
    Xc = collect(model, cal)
    g = torch.Generator().manual_seed(0)
    Xc = Xc[:, torch.randperm(Xc.shape[1], generator=g)[:args.samples]]
    C = torch.cat([Q.batched_kmeans(Xc[i:i + 64], round_out=False) for i in range(0, Xc.shape[0], 64)])
    Xv = collect(model, val)                                              # [P, Tval, 2]
    Xv = Xv[:, torch.randperm(Xv.shape[1], generator=g)[:args.val_tokens]].contiguous()
    P, T = Xv.shape[:2]
    print(f"{P} positions, {T} validation tokens per position, {P * T:,} assignments", flush=True)
    truth = linf_argmin(Xv, C)
    lo, hi = C.amin(1), C.amax(1)
    span = hi - lo
    lo, hi = lo - args.margin * span, hi + args.margin * span
    res = dict(positions=P, val_tokens=T, margin=args.margin, results=[])
    for n in [int(v) for v in args.ns.split(",")]:
        cand = candidates(C, lo, hi, n)                                   # [P, n, n, K]
        Kcell = cand.sum(-1)
        # cell of each validation input
        f = ((Xv - lo[:, None, :]) / (hi - lo)[:, None, :] * n).floor().clamp(0, n - 1).long()   # [P, T, 2]
        cell_k = Kcell[torch.arange(P)[:, None], f[..., 1], f[..., 0]]   # [P, T]
        outside = ((Xv < lo[:, None, :]) | (Xv > hi[:, None, :])).any(-1)
        # exactness: argmin over candidates == truth
        bad = 0
        for s in range(0, P, 32):
            cm = cand[s:s + 32][torch.arange(min(32, P - s))[:, None], f[s:s + 32, :, 1], f[s:s + 32, :, 0]]  # [p, T, K]
            d = (Xv[s:s + 32, :, None, :] - C[s:s + 32, None, :, :]).abs().amax(-1)
            d = torch.where(cm, d, torch.full_like(d, float("inf")))
            bad += int((d.argmin(-1) != truth[s:s + 32]).sum())
        for kc in [int(v) for v in args.kcs.split(",")]:
            passes = torch.ceil(cell_k.float() / kc)
            over = torch.clamp(Kcell - kc, min=0).sum().item()
            ptr_b = max(1, math.ceil(math.log2(over + 1)))
            mem = P * n * n * (kc * 6 + 7 + ptr_b) + over * 6
            r = dict(n=n, kc=kc, mean_candidates=float(cell_k.float().mean()), p99_candidates=float(cell_k.reshape(-1)[::17].float().quantile(0.99)),
                     mean_passes=float(passes.mean()), worst_passes=int(passes.max()), share_outside_grid=float(outside.float().mean()),
                     share_one_pass=float((cell_k <= kc).float().mean()), mean_cell_list=float(Kcell.float().mean()),
                     table_mbit=mem / 1e6, codebook_mbit_fp32=P * 64 * 2 * 32 / 1e6, mismatches=bad, assignments=P * T)
            res["results"].append(r)
            print(f"grid {n:2d}x{n:<2d} Kc={kc}: mean candidates {r['mean_candidates']:.2f} (p99 {r['p99_candidates']:.0f}), "
                  f"one pass {100 * r['share_one_pass']:.2f}%, mean {r['mean_passes']:.3f} cycles, worst {r['worst_passes']}, "
                  f"outside grid {100 * r['share_outside_grid']:.2f}% | table {r['table_mbit']:.1f} Mbit | mismatches {bad}/{P * T:,}",
                  flush=True)
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
