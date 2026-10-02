"""Qwen3-1.7B: dense routing of outlier tokens, and output-aware codebook assignment.

Starts from the cached calibration and R = 1,024 pool of scripts/qwen_r_delta_sweep.py (shared pool + outlier
pass-through costs ~0.25 nats/token vs INT8 codes at ~0.34% pass-through; pass-through was found concentrated in a
few TOKENS -- worst token 20% of its pairs -- not in fixed channels). Same protocol: 8 x 512 WikiText-2 validation
and test tokens, per-sequence NLL, paired bootstrap vs INT8 codes.

Experiment 1, dense outlier tokens: rows routed to the plain INT8-code path (no codebook) when they are the first
token of the sequence ("first") or their activation peak exceeds the calibration quantile tau_q of that Linear group
("norm q" for q = top 0.5 / 1 / 2 % of tokens); every other row goes through the pool with pass-through delta.
A diagnostic first records how pass-throughs distribute over token positions.

Experiment 2, output-aware assignment: the cost of replacing pair x by centroid c is the Linear output error
||W_p (x - c)||^2 = (x - c)^T G_p (x - c), G_p = sum over the group's Linears of W_p^T W_p (2 x 2, W_p the pair's two
weight columns). Positions are grouped into K metric classes by the normalised shape of G_p; pools are fitted inside
each class (R split in proportion to class size) by k-means under the class metric, and the assignment tables use
that metric (any fixed assignment rule compiles to a DAG of the same kind). K in {1, 16}.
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
import qwen_r_delta_sweep as S  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402

ROOT = Q.ROOT
CACHE = S.CACHE
OUT = ROOT / "docs/measurements/qwen-tokens-oa--wikitext2.json"
R = 1024


# ---------------------------------------------------------------- metric classes and output-aware pools

def group_metrics(model, keys, npos):
    """G_p (2 x 2) for every pair position, in key order, summed over the Linears reading that input."""
    mods = Q.group_modules(model)
    out = []
    for (li, g) in keys:
        G = 0
        for m in mods[li][g]:
            w = m.weight.detach().double()                             # [out, in]
            wp = w.reshape(w.shape[0], -1, 2)                          # [out, npos, 2]
            G = G + torch.einsum("opi,opj->pij", wp, wp)
        out.append(G.float())
    return torch.cat(out)                                              # [total, 2, 2]


def metric_classes(G, K, seed=0):
    tr = (G[:, 0, 0] + G[:, 1, 1]).clamp(min=1e-20)
    a = G[:, 0, 0] / tr
    b = G[:, 0, 1] / (G[:, 0, 0] * G[:, 1, 1]).clamp(min=1e-30).sqrt()
    feat = torch.stack([a, b], 1)
    if K == 1:
        cls = torch.zeros(G.shape[0], dtype=torch.int64)
    else:
        cls = Q.feature_kmeans(feat, K, seed=seed)
    Gn = G / tr[:, None, None]
    M = torch.stack([Gn[cls == k].mean(0) if (cls == k).any() else torch.eye(2) / 2 for k in range(K)])
    return cls, M                                                      # class per position, class metric [K, 2, 2]


def qdist(p, c, M):
    """p [B, P, 2], c [B, K, 2], M [B, 2, 2] -> quadratic distances [B, P, K]."""
    d = p[:, :, None, :] - c[:, None, :, :]
    return (d[..., 0] ** 2 * M[:, None, None, 0, 0] + 2 * d[..., 0] * d[..., 1] * M[:, None, None, 0, 1]
            + d[..., 1] ** 2 * M[:, None, None, 1, 1])


def metric_kmeans(points, M, k=64, iters=12, seed=0):
    """k-means under a per-book quadratic metric (the mean minimises it); points [B, P, 2], M [B, 2, 2]."""
    B, P, _ = points.shape
    g = torch.Generator().manual_seed(seed)
    pick = torch.stack([torch.randperm(P, generator=g)[:k] for _ in range(B)])
    cents = torch.gather(points, 1, pick[:, :, None].expand(-1, -1, 2)).clone()
    for _ in range(iters):
        a = qdist(points, cents, M).argmin(-1)                         # [B, P]
        idx = (a + torch.arange(B)[:, None] * k).reshape(-1)
        s = torch.zeros(B * k, 2).index_add_(0, idx, points.reshape(-1, 2))
        n = torch.zeros(B * k).index_add_(0, idx, torch.ones(B * P))
        live = n > 0
        c = cents.reshape(-1, 2)
        c[live] = s[live] / n[live, None]
        cents = c.reshape(B, k, 2)
    return cents.clamp(-128, 127)


def oa_pool(allcodes, feat, cls, M, R, seed=0):
    """Pools fitted inside metric classes; returns pool [R', 64, 2], pool metric [R', 2, 2], group per position."""
    K = M.shape[0]
    total = allcodes.shape[0]
    sizes = torch.bincount(cls, minlength=K)
    alloc = torch.clamp(torch.round(sizes.float() / total * R).long(), min=1) * (sizes > 0)
    grp = torch.empty(total, dtype=torch.int64)
    pools, metrics, base = [], [], 0
    g = torch.Generator().manual_seed(seed + 17)
    for kk in range(K):
        mem = (cls == kk).nonzero()[:, 0]
        if mem.numel() == 0:
            continue
        rk = int(min(alloc[kk], mem.numel()))
        sub = Q.feature_kmeans(feat[mem], rk, seed=seed) if rk > 1 else torch.zeros(mem.numel(), dtype=torch.int64)
        pts = []
        for j in range(rk):
            m = mem[sub == j]
            if m.numel() == 0:
                m = mem[torch.randint(0, mem.numel(), (1,), generator=g)]
            p = allcodes[m].reshape(-1, 2)
            pts.append(p[torch.randint(0, p.shape[0], (8192,), generator=g)])
        Mk = M[kk][None].expand(rk, -1, -1)
        cb = torch.cat([metric_kmeans(torch.stack(pts[i:i + 32]), Mk[i:i + 32], seed=seed) for i in range(0, rk, 32)])
        pools.append(cb)
        metrics.append(Mk)
        grp[mem] = base + sub
        base += rk
    return torch.cat(pools), torch.cat(metrics), grp


def metric_tables(pool, PM):
    """[R, 65536] nearest index under each pool's quadratic metric and 2x the L-infinity distance to it (uint8)."""
    a = torch.arange(1 << 16)
    xy = (torch.stack((a & 255, a >> 8), 1) - 128).float().clamp(-127, 127)
    idx = torch.empty(pool.shape[0], 1 << 16, dtype=torch.int64)
    dist = torch.empty(pool.shape[0], 1 << 16, dtype=torch.uint8)
    for r in range(pool.shape[0]):
        for s in range(0, 1 << 16, 16384):
            p = xy[s:s + 16384][None]
            i = qdist(p, pool[r][None], PM[r][None])[0].argmin(-1)
            idx[r, s:s + 16384] = i
            linf = (p[0] - pool[r][i]).abs().amax(-1)
            dist[r, s:s + 16384] = torch.clamp(torch.ceil(linf * 2), max=255).to(torch.uint8)
    return idx, dist


# ---------------------------------------------------------------- routing hook

class Route:
    def __init__(self, model, calib, tables, delta, first=False, tau=None, seq_len=512):
        self.handles, self.pt, self.dense = [], [0, 0], [0, 0]
        self.pos_pt = torch.zeros(seq_len)
        idx_t, dist_t, cent, grp = tables
        for li, m in enumerate(Q.group_modules(model)):
            for gname, mods in m.items():
                key = (li, gname)
                th = tau[key] if tau is not None else None
                for mod in mods:
                    self.handles.append(mod.register_forward_pre_hook(
                        self._hook(calib[key]["scale"], idx_t, dist_t, cent, grp[key], delta, first, th, seq_len)))

    def _hook(self, scale, idx_t, dist_t, cent, grp, delta, first, th, seq_len):
        def f(_m, inputs):
            x = inputs[0]
            shp = x.shape
            xf = x.float().reshape(-1, shp[-1] // 2, 2)
            codes = torch.round(xf / scale[None, :, None]).clamp(-127, 127)
            addr = (codes[..., 0].long() + 128) + 256 * (codes[..., 1].long() + 128)
            flat = grp[None, :] * 65536 + addr
            near = cent[grp[None, :].expand_as(addr), idx_t.reshape(-1)[flat]]
            far = (dist_t.reshape(-1)[flat].float() / 2 > delta) if delta is not None else torch.zeros(addr.shape, dtype=torch.bool)
            rows = torch.arange(codes.shape[0]) % seq_len
            dense = torch.zeros(codes.shape[0], dtype=torch.bool)
            if first:
                dense |= rows == 0
            if th is not None:
                dense |= xf.abs().amax((1, 2)) > th
            far_eff = far & ~dense[:, None]
            y = torch.where((far | dense[:, None])[..., None], codes, near)
            self.pt[0] += int(far_eff.sum())
            self.pt[1] += far_eff.numel()
            self.dense[0] += int(dense.sum())
            self.dense[1] += dense.numel()
            self.pos_pt.index_add_(0, rows, far.sum(1).float())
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
    ap.add_argument("--eval-seqs", type=int, default=8)
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pool-r", type=int, default=R)
    args = ap.parse_args()
    torch.manual_seed(0)
    cache = CACHE if not args.smoke else CACHE / "smoke"
    res = json.loads(args.out.read_text()) if args.out.exists() and not args.smoke else dict(configs={})
    done = res["configs"]

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    model, calib_b, val_b, test_b = S.load(args)
    calib = torch.load(cache / "calib.pt")
    keys = sorted(calib)
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    allcodes = torch.cat([calib[k]["codes"] for k in keys])

    def split(t):
        out, i = {}, 0
        for k in keys:
            out[k] = t[i:i + npos[k]]
            i += npos[k]
        return out

    def run(name, mk, **meta):
        if name in done:
            return
        t = time.time()
        e = dict(meta)
        for sname, batches in (("val", val_b), ("test", test_b)):
            H = mk()
            try:
                e[sname] = S.seq_nll(model, batches)
            finally:
                if H is not None:
                    H.remove()
            if isinstance(H, Route):
                pos = H.pos_pt / H.pos_pt.sum().clamp(min=1)
                srt = pos.sort(descending=True).values.cumsum(0)
                e[f"{sname}_stats"] = dict(passthrough=H.pt[0] / max(H.pt[1], 1), dense_tokens=H.dense[0] / max(H.dense[1], 1),
                                           first_token_share=float(pos[0]), tokens_for_half=int((srt < 0.5).sum()) + 1)
        e["val_dnll_vs_int8"] = S.paired(e["val"], done["int8 codes"]["val"]) if "int8 codes" in done else None
        e["test_dnll_vs_int8"] = S.paired(e["test"], done["int8 codes"]["test"]) if "int8 codes" in done else None
        done[name] = e
        save()
        st = e.get("val_stats", {})
        print(f"{name:30s} val {S.ppl(e['val']):8.3f}  test {S.ppl(e['test']):8.3f}"
              + (f"  dNLL(test) {e['test_dnll_vs_int8'][0]:+.3f} [{e['test_dnll_vs_int8'][1]:+.3f},{e['test_dnll_vs_int8'][2]:+.3f}]"
                 if e["test_dnll_vs_int8"] else "")
              + (f"  pass {100 * st['passthrough']:.3f}%  dense tok {100 * st['dense_tokens']:.2f}%  tok0 share "
                 f"{100 * st['first_token_share']:.1f}%  tokens for half {st['tokens_for_half']}" if st else "")
              + f"  ({time.time() - t:.0f} s)", flush=True)

    run("int8 codes", lambda: S.install(model, calib, "int", bits=8), kind="ref")
    run("fp", lambda: None, kind="ref")

    Rn = args.pool_r
    pf0 = cache / f"pool{Rn}_s0.pt"
    if not pf0.exists():                       # not cached by the sweep: fit it the same way
        p0, g0 = S.pool_fit(allcodes, Q.density_features(allcodes), Rn, 0)
        torch.save((p0, g0, *S.pool_tables(p0)), pf0)
    pool, grp, idx_t, dist_t = torch.load(pf0)
    base = (idx_t, dist_t, pool, split(grp))

    # ---- experiment 1
    gcodes = {k: calib[k]["codes"] for k in keys}
    tau = {}
    for q in (0.005, 0.01, 0.02):
        tau[q] = {}
        for k in keys:
            peak = (gcodes[k].abs().amax(-1) * calib[k]["scale"][:, None]).amax(0)        # per sampled token
            tau[q][k] = float(torch.quantile(peak, 1 - q))
    for d in (None, 32, 16):
        run(f"pool d{d}", lambda d=d: Route(model, calib, base, d, seq_len=args.seq_len), kind="route", delta=d)
        run(f"pool d{d} + first dense", lambda d=d: Route(model, calib, base, d, first=True, seq_len=args.seq_len),
            kind="route", delta=d, first=True)
    for q in (0.005, 0.01, 0.02):
        for d in (None, 16):
            run(f"pool d{d} + first + norm {100 * q:g}% dense",
                lambda d=d, q=q: Route(model, calib, base, d, first=True, tau=tau[q], seq_len=args.seq_len),
                kind="route", delta=d, first=True, norm_q=q)

    # ---- experiment 2
    G = group_metrics(model, keys, npos)
    feat = Q.density_features(allcodes)
    for K in (1, 16):
        pf = cache / f"oa_pool{Rn}_K{K}.pt"
        if pf.exists():
            opool, PM, ogrp, oidx, odist = torch.load(pf)
        else:
            t = time.time()
            cls, M = metric_classes(G, K)
            opool, PM, ogrp = oa_pool(allcodes, feat, cls, M, Rn)
            oidx, odist = metric_tables(opool, PM)
            torch.save((opool, PM, ogrp, oidx, odist), pf)
            print(f"  output-aware pool K={K}: {opool.shape[0]} codebooks, fitted + tables in {time.time() - t:.0f} s", flush=True)
        ot = (oidx, odist, opool, split(ogrp))
        for d in (None, 32, 16):
            run(f"OA K{K} d{d}", lambda d=d, ot=ot: Route(model, calib, ot, d, seq_len=args.seq_len), kind="oa", K=K, delta=d)
        run(f"OA K{K} d16 + first + norm 1% dense",
            lambda ot=ot: Route(model, calib, ot, 16, first=True, tau=tau[0.01], seq_len=args.seq_len),
            kind="oa+route", K=K, delta=16)
        run(f"OA K{K} dNone + first + norm 1% dense",
            lambda ot=ot: Route(model, calib, ot, None, first=True, tau=tau[0.01], seq_len=args.seq_len),
            kind="oa+route", K=K, delta=None)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
