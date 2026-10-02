"""MADDNESS's learned hash-tree encoder against our exact L-infinity nearest-centroid encoder, on TinyBERT.

MADDNESS (Blalock & Guttag, ICML 2021, arXiv 2106.10860) replaces product-quantization search with one
balanced binary regression tree per subspace: every node at level t splits on the same input dimension
j_t with its own threshold; j_t and the thresholds are chosen greedily to minimise the summed SSE of the
children; the leaves are the buckets and their prototypes are the bucket means (the paper then refines the
prototypes by ridge regression against the matmul output; that step is not reproduced here).

Setting (the same as scripts/tinybert_shared_dag.py): every activation pair of every TinyBERT encoder
Linear-group input (4,272 positions), INT8 codes with a per-position scale, calibration on 256 SST-2 training
sentences, held-out measurement on SST-2 validation activations.

  exact        our encoder: 64 centroids per position (L-infinity k-means), exact L-infinity argmin
  mad6-ours    MADDNESS tree, depth 6 (64 leaves), each leaf labelled with the majority exact nearest
               centroid of its training points -> disagreement rate against the exact encoder
  mad6-mean    MADDNESS as published at 64 buckets: depth-6 tree, bucket-mean prototypes
  mad4-mean    MADDNESS's default 16 buckets: depth-4 tree, bucket-mean prototypes

Reported per method: disagreement with the exact encoder (index-level, where comparable), reconstruction
error in code units (mean squared, mean L-infinity), and SST-2 accuracy with the encoder in all 24 Linears.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402
import tinybert_shared_dag as T  # noqa: E402

OUT = LS.ROOT / "docs/measurements/maddness-vs-exact--tinybert-sst2.json"


# ---------------------------------------------------------------- MADDNESS tree

def learn_tree(pts: torch.Tensor, depth: int):
    """pts [P, 2] float codes. Returns (dims [depth], thr [2**depth - 1] heap order, node id of every point
    at the leaves [P], node means per level list)."""
    P = pts.shape[0]
    nid = torch.zeros(P, dtype=torch.int64)
    dims = torch.zeros(depth, dtype=torch.int64)
    thr = torch.full((2 ** depth - 1,), float("inf"))
    for t in range(depth):
        n_nodes = 1 << t
        best = None
        for j in (0, 1):
            key = nid * 1024 + (pts[:, j] + 512)
            order = torch.argsort(key, stable=True)
            v = pts[order, j]
            x = pts[order]
            node = nid[order]
            cnt = torch.bincount(node, minlength=n_nodes)
            start = torch.cumsum(cnt, 0) - cnt
            rank = torch.arange(P) - start[node]                              # position within its node
            cs = torch.cumsum(x, 0)
            cs2 = torch.cumsum(x * x, 0)
            base = torch.cat([torch.zeros(1, 2), cs])[start][node]
            base2 = torch.cat([torch.zeros(1, 2), cs2])[start][node]
            tot = torch.zeros(n_nodes, 2).index_add_(0, node, x)[node]
            tot2 = torch.zeros(n_nodes, 2).index_add_(0, node, x * x)[node]
            nl = (rank + 1).double()[:, None]
            nr = (cnt[node] - rank - 1).double()[:, None]
            sl, sl2 = (cs - base).double(), (cs2 - base2).double()
            sr, sr2 = (tot - (cs - base)).double(), (tot2 - (cs2 - base2)).double()
            sse = (sl2 - sl * sl / nl).sum(1) + torch.where(nr[:, 0] > 0, (sr2 - sr * sr / nr.clamp(min=1)).sum(1),
                                                             torch.zeros(P, dtype=torch.float64))
            # a split after this element is valid only if the next element is in the same node with a larger value
            nxt_v = torch.cat([v[1:], v[-1:]])
            nxt_node = torch.cat([node[1:], torch.full((1,), -1)])
            valid = (nxt_node == node) & (nxt_v > v)
            node_sse = (tot2 - tot * tot / cnt[node].clamp(min=1)[:, None].float()).sum(1).double()
            cand = torch.where(valid, sse, node_sse)                          # no split: the node's own SSE
            minl = torch.full((n_nodes,), float("inf"), dtype=torch.float64).scatter_reduce(0, node, cand, "amin")
            is_min = cand == minl[node]
            first = torch.full((n_nodes,), P, dtype=torch.int64).scatter_reduce(
                0, node, torch.where(is_min, torch.arange(P), torch.full((P,), P)), "amin")
            t_node = torch.full((n_nodes,), float("inf"))
            ok = first < P
            fi = first[ok]
            split_ok = valid[fi]
            thr_vals = torch.where(split_ok, (v[fi] + nxt_v[fi]) / 2, torch.full_like(v[fi], float("inf")))
            t_node[ok] = thr_vals
            loss = float(minl[torch.isfinite(minl)].sum())
            if best is None or loss < best[0]:
                best = (loss, j, t_node)
        _, j, t_node = best
        dims[t] = j
        thr[(1 << t) - 1:(1 << (t + 1)) - 1] = t_node
        nid = nid * 2 + (pts[:, j] > t_node[nid]).long()
    return dims, thr, nid


def apply_trees(codes: torch.Tensor, dims: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
    """codes [N, npos, 2]; dims [npos, depth]; thr [npos, 2**depth - 1] -> leaf index [N, npos]."""
    N, npos, _ = codes.shape
    depth = dims.shape[1]
    idx = torch.zeros(N, npos, dtype=torch.int64, device=codes.device)
    ar = torch.arange(npos, device=codes.device)[None].expand(N, -1)
    for t in range(depth):
        x = torch.gather(codes, 2, dims[None, :, t, None].expand(N, -1, 1))[..., 0]
        th = thr[ar, (1 << t) - 1 + idx]
        idx = idx * 2 + (x > th).long()
    return idx


def fit_all(codes: torch.Tensor, depth: int, exact: torch.Tensor):
    """codes [npos, S, 2]. Returns dims, thr, bucket means [npos, L, 2], majority exact labels [npos, L]."""
    npos = codes.shape[0]
    L = 1 << depth
    dims = torch.zeros(npos, depth, dtype=torch.int64)
    thr = torch.zeros(npos, L - 1)
    means = torch.zeros(npos, L, 2)
    labels = torch.zeros(npos, L, dtype=torch.int64)
    ex_idx = Q.assign_linf(codes, exact)                                      # [npos, S]
    for p in range(npos):
        d, t, leaf = learn_tree(codes[p], depth)
        dims[p], thr[p] = d, t
        cnt = torch.bincount(leaf, minlength=L).clamp(min=1)[:, None].float()
        m = torch.zeros(L, 2).index_add_(0, leaf, codes[p]) / cnt
        empty = torch.bincount(leaf, minlength=L) == 0
        # an unreached leaf (unsplittable parent) takes its sibling's prototype
        sib = torch.arange(L) ^ 1
        m[empty] = m[sib[empty]]
        means[p] = m
        votes = torch.zeros(L, 64).index_put_((leaf, ex_idx[p]), torch.ones_like(leaf, dtype=torch.float), accumulate=True)
        lab = votes.argmax(1)
        near = Q.assign_linf(m[None], exact[p][None])[0]
        labels[p] = torch.where(empty | (votes.sum(1) == 0), near, lab)
    return dims, thr, means, labels


def main() -> None:
    torch_, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact
    torch.manual_seed(0)
    enc = model.bert.encoder.layer
    G = T.GROUPS

    def capture(bs, cap):
        rows, amax, mask = {}, {}, {}

        def hook(key):
            def f(_m, inputs):
                x = inputs[0][mask["m"].bool()].float()
                amax[key] = torch.maximum(amax.get(key, torch.zeros(x.shape[1])), x.abs().amax(0))
                rows.setdefault(key, []).append(x)
            return f
        hs = [layer.get_submodule(n[0]).register_forward_pre_hook(hook((l, g))) for l, layer in enumerate(enc) for g, n in G.items()]
        with torch.inference_mode():
            for bt in bs:
                mask["m"] = bt["attention_mask"]
                model(**{k: v for k, v in bt.items() if k != "labels"})
        for h in hs:
            h.remove()
        gen = torch.Generator().manual_seed(0)
        out = {}
        for k, r in rows.items():
            x = torch.cat(r)
            out[k] = (x[torch.randperm(x.shape[0], generator=gen)[:cap]], amax[k])
        return out

    _, _, cal = LS.load("train", 256)
    cal_x = capture(cal, 2048)
    val_x = capture(batches, 1024)
    keys = sorted(cal_x)
    scale = {k: cal_x[k][1].reshape(-1, 2).amax(1).clamp(min=1e-8) / 127 for k in keys}

    def codes_of(x, k):
        return torch.round(x.reshape(x.shape[0], -1, 2) / scale[k][None, :, None]).clamp(-127, 127)

    cal_c = {k: codes_of(cal_x[k][0], k).transpose(0, 1).contiguous() for k in keys}      # [npos, S, 2]
    val_c = {k: codes_of(val_x[k][0], k) for k in keys}                                  # [N, npos, 2]

    t0 = time.time()
    exact = {k: torch.cat([Q.batched_kmeans(cal_c[k][i:i + 64]) for i in range(0, cal_c[k].shape[0], 64)]) for k in keys}
    print(f"exact codebooks in {time.time() - t0:.0f} s", flush=True)
    trees = {}
    for depth in (6, 4):
        t0 = time.time()
        trees[depth] = {k: fit_all(cal_c[k], depth, exact[k]) for k in keys}
        print(f"MADDNESS depth-{depth} trees for all positions in {time.time() - t0:.0f} s", flush=True)

    # ---- held-out disagreement and reconstruction error
    stats = {m: dict(dis=0, n=0, se=0.0, linf=0.0) for m in ("exact", "mad6-ours", "mad6-mean", "mad4-mean")}
    for k in keys:
        c = val_c[k]                                                                      # [N, npos, 2]
        ex = exact[k]
        ei = torch.cat([torch.stack([Q.assign_linf(c[i:i + 64, p][None], ex[p][None])[0] for p in range(c.shape[1])], 1)
                        for i in range(0, c.shape[0], 64)])                               # [N, npos]
        rec = {"exact": torch.gather(ex[None].expand(c.shape[0], -1, -1, -1), 2, ei[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]}
        d6, t6, m6, l6 = trees[6][k]
        leaf6 = apply_trees(c, d6, t6)
        lab = torch.gather(l6[None].expand(c.shape[0], -1, -1), 2, leaf6[..., None])[..., 0]
        rec["mad6-ours"] = torch.gather(ex[None].expand(c.shape[0], -1, -1, -1), 2, lab[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        rec["mad6-mean"] = torch.gather(m6[None].expand(c.shape[0], -1, -1, -1), 2, leaf6[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        d4, t4, m4, _ = trees[4][k]
        leaf4 = apply_trees(c, d4, t4)
        rec["mad4-mean"] = torch.gather(m4[None].expand(c.shape[0], -1, -1, -1), 2, leaf4[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        for m, r in rec.items():
            e = r - c
            s = stats[m]
            s["se"] += float((e * e).sum(-1).sum())
            s["linf"] += float(e.abs().amax(-1).sum())
            s["n"] += e.shape[0] * e.shape[1]
        stats["mad6-ours"]["dis"] += int((lab != ei).sum())
    for m, s in stats.items():
        s["disagreement"] = s["dis"] / s["n"] if m == "mad6-ours" else (0.0 if m == "exact" else None)
        s["mse_codes"] = s["se"] / s["n"]
        s["mean_linf_codes"] = s["linf"] / s["n"]
        print(f"{m:10s} disagreement {s['disagreement'] if s['disagreement'] is not None else '   n/a':>8}   "
              f"MSE {s['mse_codes']:8.3f}   mean L-inf {s['mean_linf_codes']:7.3f}  (code units, held-out)", flush=True)

    # ---- SST-2 with each encoder in all 24 Linears
    def predict():
        p, l = [], []
        with torch.inference_mode():
            for bt in batches:
                p += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                l += bt["labels"].tolist()
        return p, l

    ref, labels = predict()
    fp32 = sum(a == b for a, b in zip(ref, labels))

    def tree_hook(sc, dims, thr, table):
        def f(_m, inputs):
            x = inputs[0]
            shp = x.shape
            c = torch.round(x.float().reshape(-1, shp[-1] // 2, 2) / sc[None, :, None]).clamp(-127, 127)
            leaf = apply_trees(c, dims, thr)
            y = torch.gather(table[None].expand(c.shape[0], -1, -1, -1), 2, leaf[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
            return ((y * sc[None, :, None]).reshape(shp).to(x.dtype),)
        return f

    rows = []
    for m in ("exact", "mad6-ours", "mad6-mean", "mad4-mean"):
        hs = []
        for l, layer in enumerate(enc):
            for g, names in G.items():
                k = (l, g)
                if m == "exact":
                    f = Q.Replacer._hook(scale[k], exact[k], "cent")
                else:
                    depth = 6 if m.startswith("mad6") else 4
                    d, t, means, lab = trees[depth][k]
                    table = means if m.endswith("mean") else torch.gather(exact[k], 1, lab[..., None].expand(-1, -1, 2))
                    f = tree_hook(scale[k], d, t, table)
                hs += [layer.get_submodule(n).register_forward_pre_hook(f) for n in names]
        try:
            pr, _ = predict()
        finally:
            for h in hs:
                h.remove()
        c = sum(a == b for a, b in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g_ = (fl + c - fp32) // 2
        rows.append(dict(method=m, correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g_, fl - g_),
                         **{kk: stats[m][kk] for kk in ("disagreement", "mse_codes", "mean_linf_codes")}))
        print(f"{m:10s} SST-2 {100 * c / len(labels):6.2f}%  flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)

    OUT.write_text(json.dumps(dict(positions=sum(cal_c[k].shape[0] for k in keys), fp32_correct=fp32, total=len(labels),
                                   note="MADDNESS prototypes are bucket means (the paper's ridge-regression refinement "
                                        "is not reproduced)", results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
