"""Why do 64-centroid activation codebooks break Qwen3-1.7B? Outlier diagnostics.

scripts/qwen_shared_dag.py found INT8 codes alone near FP32 (perplexity 23.9 vs 22.8) but exact per-position
64-centroid codebooks catastrophic (2,377) and the best shared pool (R = 1,024) at 43. Hypothesis: the model's
rare massive activations (first token, a few channels) are snapped to small centroids by k-means, which places
centroids where the mass is. Two diagnostics on the same calibration and test tokens:

  passthrough d   replace a pair by its nearest centroid only if that centroid is within d code units
                  (L-infinity); otherwise keep the INT8 code. Tests the hypothesis (not a DAG encoder as is).
  pinned          calibration always includes every sequence's first-token rows; each codebook reserves P = 8 of
                  its 64 centroids for the position's P most extreme samples (largest L-infinity norm) and fits the
                  other 56 by L-infinity k-means. DAG-compatible: it only changes codebook contents.

Configurations: fp, int8, exact, exact + passthrough 4 / 16, exact pinned, pool 1024, pool 1024 + passthrough 16,
pool 1024 pinned. Perplexity on --eval-seqs WikiText-2 test sequences (default 2).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_shared_dag as Q  # noqa: E402

ROOT = Q.ROOT
OUT = ROOT / "docs/measurements/qwen-outlier-diagnostics--wikitext2.json"
PIN = 8


def calibrate_with_first(model, batches, samples, seed=0):
    """As Q.calibrate, but every sequence's first-token row is always kept in the samples."""
    mods = Q.group_modules(model)
    store = {}
    g = torch.Generator().manual_seed(seed)

    def hook(key):
        def f(_m, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            st = store.setdefault(key, dict(amax=torch.zeros(x.shape[1]), rows=[], first=[]))
            st["amax"] = torch.maximum(st["amax"], x.abs().amax(0))
            st["first"].append(x[:1])
            pool = torch.cat(st["rows"] + [x[1:]]) if st["rows"] else x[1:]
            st["rows"] = [pool[torch.randperm(pool.shape[0], generator=g)[:samples]]]
        return f

    hs = [m[gname][0].register_forward_pre_hook(hook((li, gname))) for li, m in enumerate(mods) for gname in Q.GROUPS]
    with torch.inference_mode():
        for b in batches:
            model.model(input_ids=b)   # decoder only: the hooks are inside the layers; skip the 151,936-wide lm_head
    for h in hs:
        h.remove()
    out = {}
    for key, st in store.items():
        x = torch.cat(st["first"] + st["rows"])
        scale = st["amax"].reshape(-1, 2).amax(1).clamp(min=1e-8) / 127
        codes = torch.round(x.reshape(x.shape[0], -1, 2) / scale[None, :, None]).clamp(-127, 127)
        out[key] = dict(scale=scale, codes=codes.transpose(0, 1).contiguous())
    return out


def pinned_kmeans(points: torch.Tensor, k=64, pin=PIN) -> torch.Tensor:
    """points [B, P, 2] -> codebooks [B, k, 2]: the `pin` largest-L-infinity-norm samples plus k - pin k-means centroids."""
    norm = points.abs().amax(-1)                                            # [B, P]
    top = norm.topk(pin, dim=1).indices
    ext = torch.gather(points, 1, top[:, :, None].expand(-1, -1, 2))
    rest = Q.batched_kmeans(points, k=k - pin)
    return torch.cat([rest, torch.round(ext).clamp(-128, 127)], 1)


class Passthrough:
    """Forward pre-hooks: nearest centroid if within d code units (L-infinity), else the INT8 code itself."""

    def __init__(self, model, books, calib, d):
        self.handles, self.stats = [], [0, 0]
        for li, m in enumerate(Q.group_modules(model)):
            for gname, mods in m.items():
                key = (li, gname)
                for mod in mods:
                    self.handles.append(mod.register_forward_pre_hook(self._hook(calib[key]["scale"], books[key], d)))

    def _hook(self, scale, cb, d):
        def f(_m, inputs):
            x = inputs[0]
            shp = x.shape
            codes = torch.round(x.float().reshape(-1, shp[-1] // 2, 2) / scale[None, :, None]).clamp(-127, 127)
            y = torch.empty_like(codes)
            for i in range(0, codes.shape[0], 64):
                c = codes[i:i + 64]
                dist = (c[:, :, None, :] - cb[None]).abs().amax(-1)
                dmin, arg = dist.min(-1)
                near = torch.gather(cb[None].expand(c.shape[0], -1, -1, -1), 2, arg[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
                far = dmin > d
                self.stats[0] += int(far.sum())
                self.stats[1] += far.numel()
                y[i:i + 64] = torch.where(far[..., None], c, near)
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
    ap.add_argument("--pool", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    torch.manual_seed(0)
    model, calib_b, eval_b = Q.load(args)
    t0 = time.time()
    calib = calibrate_with_first(model, calib_b, args.samples)
    keys = sorted(calib)
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    allcodes = torch.cat([calib[k]["codes"] for k in keys])
    print(f"calibrated {total:,} positions, {allcodes.shape[1]} samples each (first tokens included) "
          f"in {time.time() - t0:.0f} s", flush=True)

    def split(cb):
        out, i = {}, 0
        for k in keys:
            out[k] = cb[i:i + npos[k]]
            i += npos[k]
        return out

    rows = []

    def run(label, books=None, mode="fp", d=None):
        t = time.time()
        rep = None
        if mode == "pass":
            rep = Passthrough(model, books, calib, d)
        elif mode != "fp":
            rep = Q.Replacer(model, books, calib, mode)
        try:
            ppl = Q.perplexity(model, eval_b)
        finally:
            if rep:
                rep.remove()
        frac = rep.stats[0] / max(rep.stats[1], 1) if mode == "pass" else None
        rows.append(dict(config=label, perplexity=ppl, passthrough_fraction=frac, seconds=time.time() - t))
        print(f"{label:28s} ppl {ppl:10.3f}" + (f"   passthrough {100 * frac:.3f}% of pairs" if frac is not None else "")
              + f"   ({time.time() - t:.0f} s)", flush=True)

    run("fp")
    run("int8 codes", mode="int8")
    t = time.time()
    exact = split(torch.cat([Q.batched_kmeans(allcodes[i:i + 128]) for i in range(0, total, 128)]))
    print(f"  exact codebooks {time.time() - t:.0f} s", flush=True)
    run("exact", exact, "cent")
    run("exact + passthrough 4", exact, "pass", 4)
    run("exact + passthrough 16", exact, "pass", 16)
    t = time.time()
    pinned = split(torch.cat([pinned_kmeans(allcodes[i:i + 128]) for i in range(0, total, 128)]))
    print(f"  pinned codebooks {time.time() - t:.0f} s", flush=True)
    run("exact pinned", pinned, "cent")
    del exact, pinned

    feat = Q.density_features(allcodes)
    grp = Q.feature_kmeans(feat, args.pool)
    g = torch.Generator().manual_seed(args.pool)
    pts = []
    for j in range(args.pool):
        m = (grp == j).nonzero()[:, 0]
        if m.numel() == 0:
            m = torch.randint(0, total, (1,), generator=g)
        p = allcodes[m].reshape(-1, 2)
        pts.append(p[torch.randint(0, p.shape[0], (8192,), generator=g)])
    for label, fit in ((f"pool {args.pool}", Q.batched_kmeans), (f"pool {args.pool} pinned", pinned_kmeans)):
        pool = torch.cat([fit(torch.stack(pts[i:i + 32])) for i in range(0, args.pool, 32)])
        books = split(pool[grp])
        run(label, books, "cent")
        if not label.endswith("pinned"):
            run(f"pool {args.pool} + passthrough 16", books, "pass", 16)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(model="smoke" if args.smoke else args.model, calib_seqs=args.calib_seqs,
                                        eval_seqs=args.eval_seqs, samples=args.samples, pinned=PIN, results=rows),
                                   indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
