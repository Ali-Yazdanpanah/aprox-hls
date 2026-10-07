"""Candidate-filter encoder, sized exactly on the TinyBERT pools.

A coarse table on the top c bits of x and y (4^c cells per pool codebook) lists, per cell, every centroid that wins
somewhere inside the cell (ascending index). The engine reads the cell entry and runs an exact INT8 L-infinity search
over the candidates with Kc distance units; a cell with K > Kc candidates keeps the first Kc inline and the rest in an
overflow list, scanned Kc per extra cycle (exact, lowest index on ties since candidates are in index order).

Layouts:
  A  entries hold indices only (6 bit each); centroid coordinates come from a centroid memory (R x 64 x 16 bit),
     replicated Kc/2 times so Kc coordinates can be read per cycle (dual-port)
  B  entries hold index + INT8 coordinates (22 bit per candidate); no centroid memory

Reported: memory (Mbit), share of cells answered in one pass, mean passes over uniform inputs (equal-size cells), worst
case passes, distance units. Exactness is checked on random inputs against the assignment tables.

  python scripts/candidate_filter_size.py --pools 128,256,1024
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import encoder_structures as ES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/measurements/candidate-filter--tinybert-pools.json"


def cell_masks(tab, c):
    R, n, s = tab.shape[0], 1 << c, 256 >> c
    cells = tab.reshape(R, n, s, n, s).transpose(0, 1, 3, 2, 4)
    m = np.bitwise_or.reduce(np.bitwise_or.reduce(np.uint64(1) << cells.astype(np.uint64), axis=4), axis=3)
    K = np.unpackbits(m.reshape(-1, 1).view(np.uint8), axis=1).sum(1).reshape(m.shape).astype(np.int64)
    return m, K


def check(tab, books, m, c, rng, n=20000):
    s = 256 >> c
    R = tab.shape[0]
    b, uy, ux = rng.integers(0, R, n), rng.integers(0, 256, n), rng.integers(0, 256, n)
    bk = books.numpy().astype(np.int64)
    yv, xv = np.where(uy >= 128, uy - 256, uy), np.where(ux >= 128, ux - 256, ux)
    bad = 0
    for i in range(n):
        mm = int(m[b[i], uy[i] // s, ux[i] // s])
        cand = [q for q in range(64) if mm >> q & 1]
        d = [max(abs(xv[i] - bk[b[i], q, 0]), abs(yv[i] - bk[b[i], q, 1])) for q in cand]
        bad += cand[int(np.argmin(d))] != tab[b[i], uy[i], ux[i]]
    return int(bad), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="128,256,1024")
    ap.add_argument("--cs", default="3,4,5")
    ap.add_argument("--kcs", default="4,6,8")
    args = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for R in [int(v) for v in args.pools.split(",")]:
        books = torch.load(ES.POOLS / f"pool{R}.pt", weights_only=False)["pool"]
        tab = ES.assignment_tables(books)
        rng = np.random.default_rng(R)
        rows = []
        for c in [int(v) for v in args.cs.split(",")]:
            m, K = cell_masks(tab, c)
            bad, n = check(tab, books, m, c, rng)
            cells = K.size
            ovf_total = None
            for kc in [int(v) for v in args.kcs.split(",")]:
                passes = np.ceil(K / kc)
                over = np.maximum(K - kc, 0)
                ptr_bits = max(1, math.ceil(math.log2(max(1, int(over.sum())) + 1)))
                cnt_bits = max(1, math.ceil(math.log2(int(K.max()) + 1)))
                entA = kc * 6 + cnt_bits + ptr_bits
                entB = kc * 22 + cnt_bits + ptr_bits
                memA = cells * entA + int(over.sum()) * 6 + (kc // 2) * R * 64 * 16
                memB = cells * entB + int(over.sum()) * 22
                r = dict(c=c, kc=kc, cells_per_codebook=(1 << c) ** 2, one_pass_cells=float((K <= kc).mean()),
                         mean_passes=float(passes.mean()), worst_passes=int(passes.max()), k_max=int(K.max()),
                         overflow_entries=int(over.sum()), mem_mbit_A=memA / 1e6, mem_mbit_B=memB / 1e6,
                         distance_units=kc, mismatches=bad, checked=n)
                rows.append(r)
                print(f"R={R:5d} c={c} Kc={kc}: one pass {100 * r['one_pass_cells']:6.2f}% of cells, mean "
                      f"{r['mean_passes']:.3f} cycles, worst {r['worst_passes']} | memory A {r['mem_mbit_A']:6.2f} Mbit, "
                      f"B {r['mem_mbit_B']:6.2f} Mbit | {kc} distance units | mismatches {bad}/{n:,}", flush=True)
        res[str(R)] = rows
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
