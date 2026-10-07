"""Alternatives to the bit-serial decision DAG for the compiled centroid encoder, sized on the real TinyBERT pools.

The bit-wise DAG reads one address bit per level, so an assignment is 16 dependent memory reads. Two ways to cut the
chain, both exact against the assignment tables (L-infinity nearest, lowest index on ties):

  option 1  k-bit decision diagram: each node consumes k address bits (k/2 of x and k/2 of y, MSB first, so a level
            is a quadtree split for k = 2), has 2^k children, and is shared across all R pool codebooks (a node whose
            children are all equal is replaced by that child). Depth 16/k reads. Stored as a flat child table,
            one ref-wide word per (node, k-bit chunk); refs are fixed width ceil(log2(64 + nodes)).
  option 2  coarse table + local search: the top c bits of x and y select a cell (4^c cells per codebook). A cell
            stores the centroids that win anywhere inside it (its candidates); a uniform cell answers directly, a
            border cell finishes with an L-infinity search over its K candidates only. One read + a K-way compare.

Pools come from scripts/tinybert_shared_dag.py --dump-pools. Every structure is checked on random inputs against
the tables.

  uv run python scripts/encoder_structures.py --pools 256,1024
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
POOLS = ROOT / "build-synth/pool-encoder/pools"
OUT = ROOT / "docs/measurements/encoder-structures--tinybert-pools.json"
BRAM36 = 36 * 1024


def assignment_tables(books: torch.Tensor) -> np.ndarray:
    """[R, 64, 2] centroids -> [R, 256 (y byte), 256 (x byte)] nearest index, as lutc/centroid.py (x low byte)."""
    a = torch.arange(1 << 16)
    xy = torch.stack((a & 255, a >> 8), 1)
    xy = torch.where(xy >= 128, xy - 256, xy).float()
    out = np.empty((books.shape[0], 1 << 16), dtype=np.uint8)
    for r in range(books.shape[0]):
        for s in range(0, 1 << 16, 16384):
            d = (xy[s:s + 16384, None, :] - books[r][None].float()).abs().amax(-1)
            out[r, s:s + 16384] = d.argmin(-1).numpy().astype(np.uint8)
    return out.reshape(-1, 256, 256)


def mdd(tab: np.ndarray, k: int):
    """Reduced, shared k-bit decision diagram. Returns node children rows (global ids; < 64 = terminal), node levels,
    roots and per-level node counts."""
    R, f = tab.shape[0], 1 << (k // 2)
    ids, nb, rows, levels, per_level, nxt = tab.astype(np.int64), 256, [], [], [], 64
    lvl = 16 // k
    while nb > 1:
        lvl -= 1
        nb2 = nb // f
        blk = ids.reshape(R, nb2, f, nb2, f).transpose(0, 1, 3, 2, 4).reshape(-1, f * f)
        same = (blk == blk[:, :1]).all(1)
        new = np.empty(len(blk), dtype=np.int64)
        new[same] = blk[same, 0]
        uniq, inv = np.unique(blk[~same], axis=0, return_inverse=True)
        new[~same] = nxt + inv.reshape(-1)
        rows.append(uniq)
        levels.append(np.full(len(uniq), lvl))
        per_level.append(len(uniq))
        nxt += len(uniq)
        ids, nb = new.reshape(R, nb2, nb2), nb2
    rows = np.concatenate(rows) if rows else np.zeros((0, f * f), np.int64)
    return rows, np.concatenate(levels) if levels else np.zeros(0, np.int64), ids.reshape(R), per_level[::-1]


def walk(rows, levels, roots, k, r, uy, ux):
    f, ref, reads = 1 << (k // 2), roots[r].copy(), np.zeros(len(r), dtype=np.int64)
    while True:
        live = ref >= 64
        if not live.any():
            return ref, reads
        node = ref[live] - 64
        side = 256 // f ** levels[node]          # side of the block this node splits (level 0 = whole plane)
        cs = side // f
        idx = ((uy[live] % side) // cs) * f + (ux[live] % side) // cs
        ref[live] = rows[node, idx]
        reads[live] += 1


def option1(tab, k, rng, n_check):
    rows, levels, roots, per_level = mdd(tab, k)
    nodes = len(rows)
    ref = math.ceil(math.log2(nodes + 64 + 1))
    bits = nodes * (1 << k) * ref + tab.shape[0] * ref
    r = rng.integers(0, tab.shape[0], n_check)
    uy, ux = rng.integers(0, 256, n_check), rng.integers(0, 256, n_check)
    got, reads = walk(rows, levels, roots, k, r, uy, ux)
    bad = int((got != tab[r, uy, ux]).sum())
    return dict(k=k, max_reads=16 // k, mean_reads_uniform_inputs=float(reads.mean()), nodes=int(nodes),
                nodes_per_level=[int(v) for v in per_level], ref_bits=ref, bits=int(bits), mbit=bits / 1e6,
                bram36_lower_bound=math.ceil(bits / BRAM36), checked=n_check, mismatches=bad)


def option2(tab, books, c, rng, n_check):
    R, n, s = tab.shape[0], 1 << c, 256 >> c
    K = np.empty((R, n, n), dtype=np.int64)
    masks = []
    for r0 in range(0, R, 64):
        t = tab[r0:r0 + 64].astype(np.uint64)
        m = np.bitwise_or.reduce(np.bitwise_or.reduce((np.uint64(1) << t).reshape(-1, n, s, n, s), axis=4), axis=2)
        masks.append(m)
        K[r0:r0 + 64] = np.unpackbits(m.reshape(-1, 1).view(np.uint8), axis=1).sum(1).reshape(m.shape)
    masks = np.concatenate(masks)
    kmax = int(K.max())
    # check exactness: the true winner is always among the cell's candidates, and L-inf over candidates picks it
    r = rng.integers(0, R, n_check)
    uy, ux = rng.integers(0, 256, n_check), rng.integers(0, 256, n_check)
    yv, xv = np.where(uy >= 128, uy - 256, uy), np.where(ux >= 128, ux - 256, ux)
    b = books.numpy()
    bad = 0
    for i in range(n_check):
        m = int(masks[r[i], uy[i] // s, ux[i] // s])
        cand = [q for q in range(64) if m >> q & 1]
        d = [max(abs(xv[i] - b[r[i], q, 0]), abs(yv[i] - b[r[i], q, 1])) for q in cand]
        bad += cand[int(np.argmin(d))] != tab[r[i], uy[i], ux[i]]
    hist = {str(v): float((K == v).mean()) for v in range(1, min(kmax, 8) + 1)}
    hist["more"] = float((K > 8).mean())
    cells = R * n * n
    idx_bits = cells * (kmax * 6 + max(1, math.ceil(math.log2(kmax + 1))))
    coord_bits = cells * (kmax * (6 + 16) + max(1, math.ceil(math.log2(kmax + 1))))
    cap = {}
    for kc in (2, 3, 4):
        spill = float((K > kc).mean())
        cap[str(kc)] = dict(spill_cells=spill, bits_index_entries=int(cells * (kc * 6 + 3)),
                            mbit_index_entries=cells * (kc * 6 + 3) / 1e6)
    # fraction of the 65,536 inputs that land in a uniform cell (answered with no arithmetic)
    inputs_uniform = float((K == 1).mean())
    return dict(c=c, cells_per_codebook=n * n, cell_side_codes=s, k_max=kmax,
                k_p999=float(np.quantile(K, 0.999)), share_uniform_cells=inputs_uniform, k_hist=hist,
                mbit_entries_index_only=idx_bits / 1e6, mbit_entries_with_coords=coord_bits / 1e6,
                codebook_coords_mbit=R * 64 * 16 / 1e6, capped=cap, checked=n_check, mismatches=int(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="256,1024")
    ap.add_argument("--ks", default="2,4,8")
    ap.add_argument("--cs", default="3,4,5,6,7")
    ap.add_argument("--check", type=int, default=200_000)
    args = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for R in [int(v) for v in args.pools.split(",")]:
        books = torch.load(POOLS / f"pool{R}.pt", weights_only=False)["pool"]
        tab = assignment_tables(books)
        rng = np.random.default_rng(R)
        row = res.setdefault(str(R), dict(option1=[], option2=[]))
        row["option1"], row["option2"] = [], []
        for k in [int(v) for v in args.ks.split(",")]:
            o = option1(tab, k, rng, args.check)
            row["option1"].append(o)
            print(f"R={R:5d} option1 k={k}: {o['max_reads']} reads, nodes {o['nodes']:,}, {o['mbit']:.1f} Mbit "
                  f"(>= {o['bram36_lower_bound']} BRAM36), mean reads {o['mean_reads_uniform_inputs']:.2f}, "
                  f"mismatches {o['mismatches']}/{o['checked']:,}", flush=True)
            OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        for c in [int(v) for v in args.cs.split(",")]:
            o = option2(tab, books, c, rng, min(args.check, 20_000))
            row["option2"].append(o)
            print(f"R={R:5d} option2 c={c}: {o['cells_per_codebook']} cells/codebook, uniform {100 * o['share_uniform_cells']:.1f}%, "
                  f"K max {o['k_max']} (p99.9 {o['k_p999']:.0f}), entries {o['mbit_entries_index_only']:.1f} Mbit "
                  f"(K<=4 capped {o['capped']['4']['mbit_index_entries']:.1f} Mbit, spill {100 * o['capped']['4']['spill_cells']:.3f}%), "
                  f"mismatches {o['mismatches']}/{o['checked']:,}", flush=True)
            OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
