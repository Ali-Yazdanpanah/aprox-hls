"""How many shared codebooks R does a model with N activation-pair positions need? Growth and distortion curves.

Global codebook sharing (scripts/qwen_shared_dag.py, qwen_outlier_diag.py) worked on Qwen3-1.7B at R = 1,024 for
N = 172,032 positions. Larger models have more positions (Llama-7B ~370k, 70B ~2.1M), so R must come from a model,
not a constant. This fits one, from calibration statistics only (no model evaluation):

  distortion  for position p with pool codebook C: mean over HELD-OUT samples of ||x - C[argmin_Linf]||^2 in code
              units (each position's samples are split in half: fit / score), averaged over positions; the
              per-position (own codebook) distortion is the lower bound
  part 2      D(R) ~ c * R^-alpha at fixed N (log-log fit per N), plus the TwoNN intrinsic dimension of the
              per-position distribution features
  part 1      R*(N) = smallest R with D <= D* (log-log interpolation in the R grid) for targets D* taken from the
              full-N curve at R = 256 / 1024 / 4096; fit R* ~ a * N^gamma; validate by fitting on N <= 86k only
              and predicting R* at N = 172k; bootstrap over positions for confidence intervals

  python scripts/qwen_pool_scaling.py            # calibrates Qwen3-1.7B once (cached), then runs the grid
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
import qwen_outlier_diag as D  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402

ROOT = Q.ROOT
CACHE = ROOT / "build-synth" / "qwen-calib-codes.pt"
OUT = ROOT / "docs/measurements/qwen-pool-scaling.json"
NS = [5000, 10000, 20000, 43008, 86016, 172032]
RS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def codes_cache(args):
    if CACHE.exists():
        return torch.load(CACHE)
    model, calib_b, _ = Q.load(argparse.Namespace(**{**vars(args), "eval_seqs": 1}))
    calib = D.calibrate_with_first(model, calib_b, args.samples)
    codes = torch.cat([calib[k]["codes"] for k in sorted(calib)]).to(torch.int8)
    CACHE.parent.mkdir(exist_ok=True)
    torch.save(codes, CACHE)
    return codes


def distortion(points: torch.Tensor, books: torch.Tensor) -> torch.Tensor:
    """points [N, S, 2], books [N, 64, 2] -> per-position mean squared error of L-inf nearest-centroid assignment."""
    out = torch.empty(points.shape[0])
    for i in range(0, points.shape[0], 512):
        p, b = points[i:i + 512], books[i:i + 512]
        idx = Q.assign_linf(p, b)
        rec = torch.gather(b, 1, idx[..., None].expand(-1, -1, 2))
        out[i:i + 512] = ((p - rec) ** 2).sum(-1).mean(-1)
    return out


def pool_books(fit_pts, feat, R, seed):
    """Group positions by density features into R groups; one L-inf k-means codebook per group (pooled points)."""
    grp = Q.feature_kmeans(feat, R, seed=seed)
    g = torch.Generator().manual_seed(seed)
    pts = []
    for j in range(R):
        m = (grp == j).nonzero()[:, 0]
        if m.numel() == 0:
            m = torch.randint(0, fit_pts.shape[0], (1,), generator=g)
        p = fit_pts[m].reshape(-1, 2)
        pts.append(p[torch.randint(0, p.shape[0], (4096,), generator=g)])
    pool = torch.cat([Q.batched_kmeans(torch.stack(pts[i:i + 64]), seed=seed, round_out=False) for i in range(0, R, 64)])
    return pool[grp]


def twonn(feat: torch.Tensor, n: int = 20000, seed: int = 0) -> float:
    """TwoNN intrinsic dimension (Facco et al. 2017): d = N / sum log(r2 / r1)."""
    g = torch.Generator().manual_seed(seed)
    x = feat[torch.randperm(feat.shape[0], generator=g)[:n]]
    mu = []
    for i in range(0, x.shape[0], 1024):
        d = torch.cdist(x[i:i + 1024], x)
        d[torch.arange(d.shape[0]), torch.arange(i, i + d.shape[0])] = float("inf")
        r = d.topk(2, largest=False).values
        mu.append((r[:, 1] / r[:, 0].clamp(min=1e-12)).clamp(min=1 + 1e-9))
    mu = torch.cat(mu)
    return float(mu.numel() / torch.log(mu).sum())


def loglog_fit(x, y):
    lx, ly = torch.log(torch.tensor(x, dtype=torch.float64)), torch.log(torch.tensor(y, dtype=torch.float64))
    A = torch.stack([lx, torch.ones_like(lx)], 1)
    sol = torch.linalg.lstsq(A, ly[:, None]).solution[:, 0]
    return float(sol[0]), float(math.exp(sol[1]))          # slope, prefactor


def r_star(rs, ds, target):
    """Smallest R (log-log interpolated) with distortion <= target; None if not reached in the grid."""
    for i, (r, d) in enumerate(zip(rs, ds)):
        if d <= target:
            if i == 0:
                return float(r)
            r0, d0 = rs[i - 1], ds[i - 1]
            t = (math.log(target) - math.log(d0)) / (math.log(d) - math.log(d0))
            return float(math.exp(math.log(r0) + t * (math.log(r) - math.log(r0))))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-seqs", type=int, default=16)
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    torch.manual_seed(0)
    codes = codes_cache(args).float()                                   # [172032, S, 2]
    total, S = codes.shape[0], codes.shape[1]
    g = torch.Generator().manual_seed(0)
    perm_s = torch.randperm(S, generator=g)
    fit_pts, eval_pts = codes[:, perm_s[:S // 2]].contiguous(), codes[:, perm_s[S // 2:S // 2 + 256]].contiguous()
    feat = Q.density_features(fit_pts)
    print(f"{total:,} positions, {S} samples ({fit_pts.shape[1]} fit / {eval_pts.shape[1]} held-out)", flush=True)

    t = time.time()
    dim = twonn(feat)
    print(f"TwoNN intrinsic dimension of the position-distribution features: {dim:.2f}  ({time.time() - t:.0f} s)", flush=True)

    ns = [n for n in NS if n <= total]
    grid = []
    for seed in range(args.seeds):
        order = torch.randperm(total, generator=torch.Generator().manual_seed(100 + seed))   # nested subsets
        for n in ns:
            sel = order[:n]
            own = None
            if seed == 0:       # own-codebook lower bound (one seed)
                own = torch.cat([Q.batched_kmeans(fit_pts[sel[i:i + 256]], round_out=False) for i in range(0, n, 256)])
                d_own = float(distortion(eval_pts[sel], own).mean())
            else:
                d_own = None
            for R in [r for r in RS if r <= n // 4]:
                t = time.time()
                books = pool_books(fit_pts[sel], feat[sel], R, seed)
                dist = distortion(eval_pts[sel], books)
                grid.append(dict(seed=seed, N=n, R=R, distortion=float(dist.mean()),
                                 distortion_p95=float(dist.quantile(0.95)), own_distortion=d_own))
                print(f"seed {seed} N {n:7,d} R {R:5d}: D {float(dist.mean()):8.3f}  (own {d_own if d_own is None else round(d_own, 3)})"
                      f"  {time.time() - t:.0f} s", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(dict(positions=total, twonn_dim=dim, grid=grid), indent=2) + "\n", encoding="utf-8")

    # ---- part 2: D(R) ~ c R^-alpha per N (mean over seeds)
    def curve(n):
        rs = sorted({e["R"] for e in grid if e["N"] == n})
        ds = [sum(e["distortion"] for e in grid if e["N"] == n and e["R"] == r) /
              sum(1 for e in grid if e["N"] == n and e["R"] == r) for r in rs]
        return rs, ds

    fits = {}
    for n in ns:
        rs, ds = curve(n)
        slope, c = loglog_fit(rs, ds)
        fits[n] = dict(alpha=-slope, c=c, R=rs, D=ds)
        print(f"N {n:7,d}: D(R) ~ {c:.2f} R^-{-slope:.3f}", flush=True)

    # ---- part 1: R*(N) for three targets, power law in N, validation at the largest N
    full_rs, full_ds = curve(ns[-1])
    targets = {f"D at R={r} (N={ns[-1]:,})": full_ds[full_rs.index(r)] for r in (256, 1024, 4096) if r in full_rs}
    part1 = {}
    for name, dstar in targets.items():
        pts = [(n, r_star(*curve(n), dstar)) for n in ns]
        pts = [(n, r) for n, r in pts if r is not None]
        res = dict(target=dstar, R_star={str(n): r for n, r in pts})
        if len(pts) >= 3:
            gamma, a = loglog_fit([n for n, _ in pts], [r for _, r in pts])
            train = [(n, r) for n, r in pts if n <= 86016]
            if len(train) >= 3 and pts[-1][0] > 86016:
                gt, at = loglog_fit([n for n, _ in train], [r for _, r in train])
                res["validation"] = dict(fit_on_N_le=86016, gamma=gt, predicted_R_star_at=pts[-1][0],
                                         predicted=at * pts[-1][0] ** gt, measured=pts[-1][1])
            res.update(gamma=gamma, a=a, predicted_R_star_1M=a * 1e6 ** gamma, predicted_R_star_2_1M=a * 2.1e6 ** gamma)
        part1[name] = res
        print(f"{name}: R*(N) = {res['R_star']}" + (f"  -> R* ~ {res['a']:.3g} N^{res['gamma']:.3f}; "
              f"1M positions: {res['predicted_R_star_1M']:.0f}" if "gamma" in res else ""), flush=True)
        if "validation" in res:
            v = res["validation"]
            print(f"   validation: fit on N<=86k predicts R*({v['predicted_R_star_at']:,}) = {v['predicted']:.0f}, "
                  f"measured {v['measured']:.0f}", flush=True)

    args.out.write_text(json.dumps(dict(positions=total, twonn_dim=dim, grid=grid, part2=fits, part1=part1), indent=2)
                        + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
