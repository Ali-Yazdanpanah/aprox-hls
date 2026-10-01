"""Qwen3-1.7B: more pinned extreme centroids, and MADDNESS at LLM scale.

Follows scripts/qwen_outlier_diag.py (8 pinned extreme centroids per 64-centroid codebook took exact
per-position codebooks from perplexity 168 to 37.5; FP32 19.4, INT8 codes 22.1 on the same 2 test sequences).
Same calibration (16 x 512 WikiText-2 train tokens, 1,024 samples per position plus every sequence's first
token) and the same 2 x 512 test tokens:

  exact pinned P    each position's codebook = its P most extreme samples (largest L-infinity norm) + 64 - P
                    L-infinity k-means centroids; P in --pins
  mad6              MADDNESS as published at 64 buckets (Blalock & Guttag, ICML 2021): a depth-6 balanced
                    regression tree per position (level-shared split dimension, per-node thresholds, greedy SSE),
                    bucket-mean prototypes; trees fitted in parallel worker processes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_outlier_diag as D  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402

ROOT = Q.ROOT
OUT = ROOT / "docs/measurements/qwen-pin-maddness--wikitext2.json"
DEPTH = 6


def _init():
    torch.set_num_threads(1)


def _fit_chunk(codes: torch.Tensor):
    import maddness_vs_exact as MV
    L = 1 << DEPTH
    dims, thr, means = [], [], []
    for p in range(codes.shape[0]):
        d, t, leaf = MV.learn_tree(codes[p].contiguous(), DEPTH)
        cnt = torch.bincount(leaf, minlength=L)
        m = torch.zeros(L, 2).index_add_(0, leaf, codes[p]) / cnt.clamp(min=1)[:, None].float()
        empty = cnt == 0
        m[empty] = m[torch.arange(L)[empty] ^ 1]          # an unreached leaf takes its sibling's prototype
        dims.append(d)
        thr.append(t)
        means.append(m)
    return torch.stack(dims), torch.stack(thr), torch.stack(means)


def fit_trees(allcodes: torch.Tensor, workers: int, chunk: int = 2048):
    parts = [allcodes[i:i + chunk].clone() for i in range(0, allcodes.shape[0], chunk)]
    with Pool(workers, initializer=_init) as pool:
        res = pool.map(_fit_chunk, parts)
    return tuple(torch.cat([r[j] for r in res]) for j in range(3))


class TreeReplacer:
    def __init__(self, model, trees, calib):
        import maddness_vs_exact as MV
        self.apply = MV.apply_trees
        self.handles = []
        for li, m in enumerate(Q.group_modules(model)):
            for gname, mods in m.items():
                k = (li, gname)
                for mod in mods:
                    self.handles.append(mod.register_forward_pre_hook(self._hook(calib[k]["scale"], *trees[k])))

    def _hook(self, scale, dims, thr, means):
        def f(_m, inputs):
            x = inputs[0]
            shp = x.shape
            c = torch.round(x.float().reshape(-1, shp[-1] // 2, 2) / scale[None, :, None]).clamp(-127, 127)
            leaf = self.apply(c, dims, thr)
            y = torch.gather(means[None].expand(c.shape[0], -1, -1, -1), 2,
                             leaf[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
            return ((y * scale[None, :, None]).reshape(shp).to(x.dtype),)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-seqs", type=int, default=16)
    ap.add_argument("--eval-seqs", type=int, default=2)
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--pins", default="16,32")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    torch.manual_seed(0)
    model, calib_b, eval_b = Q.load(args)
    calib = D.calibrate_with_first(model, calib_b, args.samples)
    keys = sorted(calib)
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    allcodes = torch.cat([calib[k]["codes"] for k in keys])
    print(f"calibrated {total:,} positions, {allcodes.shape[1]} samples each", flush=True)

    def split(t):
        out, i = {}, 0
        for k in keys:
            out[k] = t[i:i + npos[k]]
            i += npos[k]
        return out

    rows = []

    def record(label, rep, t):
        try:
            ppl = Q.perplexity(model, eval_b)
        finally:
            if rep:
                rep.remove()
        rows.append(dict(config=label, perplexity=ppl, seconds=time.time() - t))
        print(f"{label:22s} ppl {ppl:10.3f}   ({time.time() - t:.0f} s)", flush=True)

    record("fp", None, time.time())
    record("int8 codes", Q.Replacer(model, None, calib, "int8"), time.time())
    for pin in [int(v) for v in args.pins.split(",")]:
        t = time.time()
        books = split(torch.cat([D.pinned_kmeans(allcodes[i:i + 128], pin=pin) for i in range(0, total, 128)]))
        print(f"  pinned-{pin} codebooks {time.time() - t:.0f} s", flush=True)
        record(f"exact pinned {pin}", Q.Replacer(model, books, calib, "cent"), time.time())
        del books
    t = time.time()
    dims, thr, means = fit_trees(allcodes, args.workers)
    print(f"  MADDNESS depth-{DEPTH} trees for {total:,} positions in {time.time() - t:.0f} s", flush=True)
    trees = {k: v for k, v in zip(keys, zip(*(split(a).values() for a in (dims, thr, means))))}
    record("mad6 (bucket means)", TreeReplacer(model, trees, calib), time.time())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(model="smoke" if args.smoke else args.model, calib_seqs=args.calib_seqs,
                                        eval_seqs=args.eval_seqs, samples=args.samples, results=rows), indent=2) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
