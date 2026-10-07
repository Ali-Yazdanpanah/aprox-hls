"""Shorter-chain compiled encoders: a 2-bit decision diagram (8 reads) and a coarse-table hybrid, sized and built in RTL.

Both compute the same function as the bit-wise DAG interpreter (scripts/pool_encoder_rtl.py): (pair position, INT8
pair) -> nearest of the 64 centroids of that position's pool codebook (L-infinity, lowest index on ties).

  mdd2    k = 2 decision diagram shared by all R pool codebooks: every node splits its block 2 x 2 on one bit of x
          and one bit of y (MSB first), 8 levels; a node whose 4 children are equal is replaced by that child.
          RTL: one memory per level holding (node, 2-bit chunk) -> child ref, 2 pipeline stages per level, as the
          bit-wise interpreter. Refs are global (nodes ordered by level, terminals after them); a ref that is not
          a node of the current level passes through.
  hybrid  a coarse table on the top c bits of x and y per codebook. A cell with at most Kc winning centroids
          stores them (index + INT8 coordinates) and is finished by an exact Kc-way L-infinity search; a cell
          with more points to a shared k = 2 diagram over its own block (8 - c levels). One pipeline, both paths
          aligned. Exact because every centroid that wins anywhere in a cell is among its candidates.

  size     exact sizes for --pools, hybrid grid --cs and caps --kcs; Python checks against the tables
  verify   Verilator: each engine exhaustively over all R codebooks (R x 65,536), and the full 4,272-position
           design on random inputs
  route    the 4,272-position designs, Vivado 2019.1 OOC, xc7a200t, 4 ns (same flow as the bit-wise engine)

  uv run python scripts/encoder_hybrid_rtl.py size|verify|route [--pools 128] [--c 4 --kc 4]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from encoder_structures import assignment_tables  # noqa: E402

WT = ROOT / "build-synth/dagwt"
POOLS = ROOT / "build-synth/pool-encoder/pools"
BUILD = ROOT / "build-synth/encoder-hybrid"
OUT = ROOT / "docs/measurements/encoder-hybrid--tinybert-pools.json"
THRESH = 2048            # memories shallower than this use distributed ROM (as the bit-wise engine)


# ---------------------------------------------------------------- structures

def mdd2(blocks: np.ndarray):
    """Reduced, shared 2-bit diagram over [B, S, S] (y, x) blocks. Ids < 64 are terminals."""
    B, S, _ = blocks.shape
    ids, nb, rows, lv, nxt, L = blocks.astype(np.int64), S, [], [], 64, int(math.log2(S))
    lvl = L
    while nb > 1:
        lvl -= 1
        nb2 = nb // 2
        blk = ids.reshape(B, nb2, 2, nb2, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 4)
        same = (blk == blk[:, :1]).all(1)
        new = np.empty(len(blk), dtype=np.int64)
        new[same] = blk[same, 0]
        uniq, inv = np.unique(blk[~same], axis=0, return_inverse=True)
        new[~same] = nxt + inv.reshape(-1)
        rows.append(uniq)
        lv.append(np.full(len(uniq), lvl))
        nxt += len(uniq)
        ids, nb = new.reshape(B, nb2, nb2), nb2
    rows = np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)
    lv = np.concatenate(lv) if lv else np.zeros(0, np.int64)
    return pack(rows, lv, ids.reshape(B), L)


def pack(rows, lv, roots, L):
    N = len(rows)
    order = np.argsort(lv, kind="stable")
    newpos = np.empty(N, dtype=np.int64)
    newpos[order] = np.arange(N)
    ren = lambda a: np.where(np.asarray(a) < 64, N + np.asarray(a), newpos[np.maximum(np.asarray(a) - 64, 0)])  # noqa: E731
    levels = lv[order]
    base = [int(np.searchsorted(levels, l)) for l in range(L)] + [N]
    return dict(N=N, child=ren(rows[order]) if N else np.zeros((0, 4), np.int64), base=base, roots=ren(roots), L=L,
                W=max(1, math.ceil(math.log2(N + 64))))


def eval_mdd(pk, b, uy, ux):
    ref = pk["roots"][b].copy()
    for l in range(pk["L"]):
        lo, hi = pk["base"][l], pk["base"][l + 1]
        hit = (ref >= lo) & (ref < hi)
        bit = pk["L"] - 1 - l
        ch = ((uy >> bit) & 1) * 2 + ((ux >> bit) & 1)
        ref[hit] = pk["child"][ref[hit], ch[hit]]
    return ref - pk["N"]


def mdd_bits(pk):
    return pk["N"] * 4 * pk["W"]


def hybrid(tab, books, c, kc):
    R, n, s = tab.shape[0], 1 << c, 256 >> c
    cells = tab.reshape(R, n, s, n, s).transpose(0, 1, 3, 2, 4)                 # [R, cy, cx, s, s]
    m = np.bitwise_or.reduce(np.bitwise_or.reduce(np.uint64(1) << cells.astype(np.uint64), axis=4), axis=3)
    K = np.unpackbits(m.reshape(-1, 1).view(np.uint8), axis=1).sum(1).reshape(m.shape)
    local = K <= kc
    spill_idx = np.argwhere(~local)                                              # [ns, 3] (r, cy, cx)
    sub = mdd2(np.ascontiguousarray(cells[~local])) if len(spill_idx) else None
    W2 = sub["W"] if sub else 1
    entry = 1 + max(3 + 22 * kc, W2)
    return dict(c=c, kc=kc, K=K, mask=m, local=local, spill_idx=spill_idx, sub=sub, entry_bits=entry,
                coarse_bits=R * n * n * entry, sub_bits=mdd_bits(sub) if sub else 0)


def eval_hybrid(h, tab, books, b, uy, ux):
    c, s = h["c"], 256 >> h["c"]
    cy, cx = uy // s, ux // s
    out = np.empty(len(b), dtype=np.int64)
    loc = h["local"][b, cy, cx]
    # local: exact search over candidates
    bk = books.numpy().astype(np.int64)
    yv, xv = np.where(uy >= 128, uy - 256, uy), np.where(ux >= 128, ux - 256, ux)
    for i in np.nonzero(loc)[0]:
        mm = int(h["mask"][b[i], cy[i], cx[i]])
        cand = [q for q in range(64) if mm >> q & 1]
        d = [max(abs(xv[i] - bk[b[i], q, 0]), abs(yv[i] - bk[b[i], q, 1])) for q in cand]
        out[i] = cand[int(np.argmin(d))]
    sp = np.nonzero(~loc)[0]
    if len(sp):
        key = {tuple(v): k for k, v in enumerate(h["spill_idx"].tolist())}
        roots = np.array([key[(int(b[i]), int(cy[i]), int(cx[i]))] for i in sp])
        out[sp] = eval_mdd(h["sub"], roots, uy[sp] % s, ux[sp] % s)
    return out


# ---------------------------------------------------------------- RTL

def hexfile(path, words, width):
    d = max(1, -(-width // 4))
    path.write_text("\n".join(f"{int(w) & ((1 << width) - 1):0{d}x}" for w in words) + "\n", encoding="ascii")


def emit_levels(pk, d: Path, prefix, ref_in, a_in, v_in, bit_of_level):
    """Two stages per level; returns (sv, ref_out, a_out, v_out, stages)."""
    W, sv = pk["W"], []
    r, a, v = ref_in, a_in, v_in
    for l in range(pk["L"]):
        lo, hi = pk["base"][l], pk["base"][l + 1]
        n = hi - lo
        nr, na, nv = f"{prefix}r{l + 1}", f"{prefix}a{l + 1}", f"{prefix}v{l + 1}"
        if n == 0:
            sv.append(f"  logic [{W - 1}:0] {prefix}m{l}, {nr}; logic [15:0] {prefix}ap{l}, {na}; logic {prefix}vp{l}, {nv};\n"
                      f"  always_ff @(posedge clk) begin {prefix}m{l} <= {r}; {prefix}ap{l} <= {a}; {prefix}vp{l} <= {v}; end\n"
                      f"  always_ff @(posedge clk) begin {nr} <= {prefix}m{l}; {na} <= {prefix}ap{l}; {nv} <= {prefix}vp{l}; end\n")
        else:
            nb = max(1, (n - 1).bit_length())
            depth = 4 << nb
            words = np.zeros(depth, dtype=np.int64)
            words[:4 * n] = pk["child"][lo:hi].reshape(-1)
            hexfile(d / f"{prefix}lvl{l}.hex", words, W)
            style = "distributed" if 4 * n < THRESH else "block"
            yb, xb = bit_of_level(l)
            sv.append(f"""  (* rom_style = "{style}" *) logic [{W - 1}:0] {prefix}mem{l} [0:{depth - 1}];
  initial $readmemh("{prefix}lvl{l}.hex", {prefix}mem{l});
  logic [{W - 1}:0] {prefix}d{l}, {prefix}m{l}, {nr}; logic {prefix}h{l}; logic [15:0] {prefix}ap{l}, {na}; logic {prefix}vp{l}, {nv};
  wire [{W - 1}:0] {prefix}o{l} = {r} - {W}'d{lo};
  always_ff @(posedge clk) begin
    {prefix}d{l} <= {prefix}mem{l}[{{{prefix}o{l}[{nb - 1}:0], {a}[{yb}], {a}[{xb}]}}];
    {prefix}h{l} <= ({r} >= {W}'d{lo}) && ({r} < {W}'d{hi}); {prefix}m{l} <= {r}; {prefix}ap{l} <= {a}; {prefix}vp{l} <= {v};
  end
  always_ff @(posedge clk) begin {nr} <= {prefix}h{l} ? {prefix}d{l} : {prefix}m{l}; {na} <= {prefix}ap{l}; {nv} <= {prefix}vp{l}; end
""")
        r, a, v = nr, na, nv
    return "".join(sv), r, a, v, 2 * pk["L"]


def book_rom(d, name, values, width, nbooks):
    bb = max(1, math.ceil(math.log2(nbooks)))
    words = np.zeros(1 << bb, dtype=np.int64)
    words[:len(values)] = values
    hexfile(d / f"{name}.hex", words, width)
    return bb, (f'  (* rom_style = "distributed" *) logic [{width - 1}:0] {name} [0:{(1 << bb) - 1}];\n'
                f'  initial $readmemh("{name}.hex", {name});\n')


def rtl_mdd2(pk, d: Path, book_roots):
    """book_roots: root ref per book (codebook or position)."""
    d.mkdir(parents=True, exist_ok=True)
    W = pk["W"]
    bb, rom = book_rom(d, "rootrom", book_roots, W, len(book_roots))
    lv, r, a, v, st = emit_levels(pk, d, "", "r0", "a0", "v0", lambda l: (8 + 7 - l, 7 - l))
    sv = f"""module dut(input logic clk, input logic in_valid, input logic [{bb - 1}:0] book, input logic [15:0] addr,
           output logic out_valid, output logic [5:0] y);
{rom}  logic [{W - 1}:0] r0; logic [15:0] a0; logic v0;
  always_ff @(posedge clk) begin r0 <= rootrom[book]; a0 <= addr; v0 <= in_valid; end
{lv}  always_ff @(posedge clk) begin y <= 6'({r} - {W}'d{pk['N']}); out_valid <= {v}; end
endmodule
"""
    return sv, st + 4


def rtl_hybrid(h, tab, books, d: Path, book_pool, R):
    d.mkdir(parents=True, exist_ok=True)
    c, kc, n, s = h["c"], h["kc"], 1 << h["c"], 256 >> h["c"]
    sub, EW = h["sub"], h["entry_bits"]
    W2 = sub["W"] if sub else 1
    gb = max(1, math.ceil(math.log2(R)))
    # coarse entries, address {g, cy, cx}
    bk = books.numpy().astype(np.int64)
    key = {tuple(v): k for k, v in enumerate(h["spill_idx"].tolist())}
    words = []
    for g in range(R):
        for cy in range(n):
            for cx in range(n):
                if h["local"][g, cy, cx]:
                    mm = int(h["mask"][g, cy, cx])
                    cand = [q for q in range(64) if mm >> q & 1]
                    w = len(cand)
                    for k, q in enumerate(cand):
                        w |= ((q | ((int(bk[g, q, 0]) & 255) << 6) | ((int(bk[g, q, 1]) & 255) << 14)) << (3 + 22 * k))
                else:
                    w = (1 << (EW - 1)) | int(sub["roots"][key[(g, cy, cx)]])
                words.append(w)
    hexfile(d / "coarse.hex", words, EW)
    bb, rom = book_rom(d, "poolrom", book_pool, gb, len(book_pool))
    L2 = 8 - c
    lv, r, a, v, st = emit_levels(sub, d, "s", "sr0", "sa0", "sv0", lambda l: (8 + L2 - 1 - l, L2 - 1 - l)) if sub else ("", None, None, None, 0)
    # local path: Kc distances, valid mask, argmin tree (ties -> lower slot = lower index)
    cand = "".join(f"""    lid{k} <= e[{3 + 22 * k} +: 6];
    dx{k} <= absd(a1[7:0], e[{3 + 22 * k + 6} +: 8]); dy{k} <= absd(a1[15:8], e[{3 + 22 * k + 14} +: 8]); lok{k} <= ({k} < e[2:0]);
""" for k in range(kc))
    decl = "".join(f"  logic [7:0] dx{k}, dy{k}; logic [5:0] lid{k}; logic lok{k}; logic [8:0] dd{k}; logic [5:0] di{k};\n" for k in range(kc))
    dist = "".join(f"    dd{k} <= lok{k} ? {{1'b0, (dx{k} > dy{k}) ? dx{k} : dy{k}}} : 9'h1ff; di{k} <= lid{k};\n" for k in range(kc))
    tree, cur, lvl, m = [], [(f"dd{k}", f"di{k}") for k in range(kc)], 0, kc
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                (da, ia), (db, ib) = cur[i], cur[i + 1]
                nd, ni = f"td{lvl}_{i // 2}", f"ti{lvl}_{i // 2}"
                tree.append(f"  logic [8:0] {nd}; logic [5:0] {ni};\n  always_ff @(posedge clk) if ({db} < {da}) begin {nd} <= {db}; {ni} <= {ib}; end else begin {nd} <= {da}; {ni} <= {ia}; end\n")
                nxt.append((nd, ni))
            else:
                (da, ia) = cur[i]
                nd, ni = f"td{lvl}_{i // 2}", f"ti{lvl}_{i // 2}"
                tree.append(f"  logic [8:0] {nd}; logic [5:0] {ni};\n  always_ff @(posedge clk) begin {nd} <= {da}; {ni} <= {ia}; end\n")
                nxt.append((nd, ni))
        cur, lvl = nxt, lvl + 1
    lres = cur[0][1]
    # timing (registers after edge En): e after E1; local result after E(1+LP); spill sr0 after E2, diagram result
    # after E(2+SP), sq[0] after E(3+SP). Pick a common edge D at which flag, local and spill copies all hold this
    # input's values; y is registered at E(D+1).
    LP = 2 + lvl
    SP = st
    D = max(3 + SP, 2 + LP) if sub else 2 + LP
    QL, QS, QF = D - 2 - LP, (D - 3 - SP) if sub else 0, D - 2
    sv = f"""module dut(input logic clk, input logic in_valid, input logic [{bb - 1}:0] book, input logic [15:0] addr,
           output logic out_valid, output logic [5:0] y);
  function automatic logic [7:0] absd(input logic [7:0] a, input logic [7:0] b);
    logic signed [8:0] t; t = $signed({{a[7], a}}) - $signed({{b[7], b}}); return t[8] ? 8'(-t) : t[7:0];
  endfunction
{rom}  (* rom_style = "block" *) logic [{EW - 1}:0] coarse [0:{R * n * n - 1}];
  initial $readmemh("coarse.hex", coarse);
  logic [{gb - 1}:0] g0; logic [15:0] a0, a1; logic v0, v1; logic [{EW - 1}:0] e;
  always_ff @(posedge clk) begin g0 <= poolrom[book]; a0 <= addr; v0 <= in_valid; end
  always_ff @(posedge clk) begin e <= coarse[{{g0, a0[15:{16 - c}], a0[7:{8 - c}]}}]; a1 <= a0; v1 <= v0; end
  // ---- local path
{decl}  always_ff @(posedge clk) begin
{cand}  end
  always_ff @(posedge clk) begin
{dist}  end
{"".join(tree)}  logic [5:0] lq [0:{max(1, QL)}]; logic fq [0:{max(1, QF)}]; logic vq [0:{max(1, QF)}];
  always_ff @(posedge clk) begin
    lq[0] <= {lres};
    for (int i = 1; i <= {max(1, QL)}; i++) lq[i] <= lq[i-1];
    fq[0] <= e[{EW - 1}]; vq[0] <= v1;
    for (int i = 1; i <= {max(1, QF)}; i++) begin fq[i] <= fq[i-1]; vq[i] <= vq[i-1]; end
  end
  // ---- spill path: k = 2 diagram over the cell's low bits
  logic [{W2 - 1}:0] sr0; logic [15:0] sa0; logic sv0;
  always_ff @(posedge clk) begin sr0 <= e[{W2 - 1}:0]; sa0 <= a1; sv0 <= v1; end
{lv}  logic [5:0] sq [0:{max(1, QS)}];
  always_ff @(posedge clk) begin
    sq[0] <= {"6'(" + r + " - " + str(W2) + "'d" + str(sub['N']) + ")" if sub else "6'd0"};
    for (int i = 1; i <= {max(1, QS)}; i++) sq[i] <= sq[i-1];
  end
  always_ff @(posedge clk) begin
    y <= fq[{QF}] ? sq[{QS}] : lq[{QL}];
    out_valid <= vq[{QF}];
  end
endmodule
"""
    return sv, D + 4


# ---------------------------------------------------------------- flows

def load(R):
    d = torch.load(POOLS / f"pool{R}.pt", weights_only=False)
    return d["pool"], d["group"].numpy().astype(np.int64)


def size(args):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for R in [int(v) for v in args.pools.split(",")]:
        books, group = load(R)
        tab = assignment_tables(books)
        rng = np.random.default_rng(R)
        nchk = 200_000
        b, uy, ux = rng.integers(0, R, nchk), rng.integers(0, 256, nchk), rng.integers(0, 256, nchk)
        pk = mdd2(tab)
        bad = int((eval_mdd(pk, b, uy, ux) != tab[b, uy, ux]).sum())
        row = res.setdefault(str(R), {})
        row["mdd2"] = dict(nodes=pk["N"], ref_bits=pk["W"], mbit=mdd_bits(pk) / 1e6, reads=8,
                           nodes_per_level=[pk["base"][l + 1] - pk["base"][l] for l in range(8)], mismatches=bad, checked=nchk)
        print(f"R={R:5d} mdd2: {pk['N']:,} nodes, {mdd_bits(pk) / 1e6:.2f} Mbit, 8 reads, mismatches {bad}", flush=True)
        row["hybrid"] = []
        for c in [int(v) for v in args.cs.split(",")]:
            for kc in [int(v) for v in args.kcs.split(",")]:
                h = hybrid(tab, books, c, kc)
                n2 = 20_000
                bad = int((eval_hybrid(h, tab, books, b[:n2], uy[:n2], ux[:n2]) != tab[b[:n2], uy[:n2], ux[:n2]]).sum())
                tot = h["coarse_bits"] + h["sub_bits"]
                o = dict(c=c, kc=kc, local_cells=float(h["local"].mean()), spill_cells=int((~h["local"]).sum()),
                         entry_bits=h["entry_bits"], coarse_mbit=h["coarse_bits"] / 1e6,
                         sub_nodes=h["sub"]["N"] if h["sub"] else 0, sub_mbit=h["sub_bits"] / 1e6, total_mbit=tot / 1e6,
                         worst_reads=1 + (8 - c), local_reads=1, mismatches=bad, checked=n2)
                row["hybrid"].append(o)
                print(f"R={R:5d} hybrid c={c} Kc={kc}: local cells {100 * o['local_cells']:.2f}%, coarse {o['coarse_mbit']:.2f} Mbit "
                      f"+ spill diagram {o['sub_mbit']:.2f} Mbit ({o['sub_nodes']:,} nodes) = {o['total_mbit']:.2f} Mbit, "
                      f"worst {o['worst_reads']} reads, mismatches {bad}/{n2:,}", flush=True)
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def rtl_i8pool(books, d: Path, book_pool, R):
    """Strong INT8 search baseline: shared pool of R codebooks in one 1,024-bit-wide memory, the position's
    codebook read in full every cycle (no reload stall at any batch size), then the pipelined L-infinity search."""
    d.mkdir(parents=True, exist_ok=True)
    gb = max(1, math.ceil(math.log2(R)))
    bk = books.numpy().astype(np.int64)
    words = [sum((((int(bk[g, c, 0]) & 255) | ((int(bk[g, c, 1]) & 255) << 8)) << (16 * c)) for c in range(64)) for g in range(R)]
    hexfile(d / "cbmem.hex", words, 1024)
    bb, rom = book_rom(d, "poolrom", book_pool, gb, len(book_pool))
    tree, cur, lv = [], "dd", 0
    n = 64
    while n > 1:
        m = n // 2
        li = f"ti{lv - 1}[2*j]" if lv else "6'(2*j)"
        ri = f"ti{lv - 1}[2*j+1]" if lv else "6'(2*j+1)"
        tree.append(f"""  logic [7:0] td{lv} [0:{m - 1}]; logic [5:0] ti{lv} [0:{m - 1}]; logic tv{lv};
  always_ff @(posedge clk) begin
    tv{lv} <= {"vd" if lv == 0 else f"tv{lv - 1}"};
    for (int j = 0; j < {m}; j++)
      if ({cur}[2*j+1] < {cur}[2*j]) begin td{lv}[j] <= {cur}[2*j+1]; ti{lv}[j] <= {ri}; end
      else begin td{lv}[j] <= {cur}[2*j]; ti{lv}[j] <= {li}; end
  end
""")
        cur, n, lv = f"td{lv}", m, lv + 1
    sv = f"""module dut(input logic clk, input logic in_valid, input logic [{bb - 1}:0] book, input logic [15:0] addr,
           output logic out_valid, output logic [5:0] y);
  function automatic logic [7:0] absd(input logic [7:0] a, input logic [7:0] b);
    logic signed [8:0] t; t = $signed({{a[7], a}}) - $signed({{b[7], b}}); return t[8] ? 8'(-t) : t[7:0];
  endfunction
{rom}  (* rom_style = "block" *) logic [1023:0] cbmem [0:{R - 1}];
  initial $readmemh("cbmem.hex", cbmem);
  logic [{gb - 1}:0] g0; logic [15:0] a0, a1; logic v0, v1, va, vd; logic [1023:0] cb;
  logic [7:0] ax [0:63], ay [0:63], dd [0:63];
  always_ff @(posedge clk) begin g0 <= poolrom[book]; a0 <= addr; v0 <= in_valid; end
  always_ff @(posedge clk) begin cb <= cbmem[g0]; a1 <= a0; v1 <= v0; end
  always_ff @(posedge clk) begin
    va <= v1; vd <= va;
    for (int c = 0; c < 64; c++) begin
      ax[c] <= absd(a1[7:0], cb[c*16 +: 8]); ay[c] <= absd(a1[15:8], cb[c*16+8 +: 8]);
      dd[c] <= (ax[c] > ay[c]) ? ax[c] : ay[c];
    end
  end
{"".join(tree)}  always_ff @(posedge clk) begin y <= ti{lv - 1}[0]; out_valid <= tv{lv - 1}; end
endmodule
"""
    return sv, 16


def designs(R, c, kc):
    books, group = load(R)
    tab = assignment_tables(books)
    pk = mdd2(tab)
    h = hybrid(tab, books, c, kc)
    return books, group, tab, pk, h


def xsim_tb(mode, n, bb):
    """SV testbench for xsim: streams one input per cycle and checks every output in order.
    mode 'roots': book = 0..n-1, every address, expected values from golden.txt; 'full': n lines 'book addr want'."""
    drive = (f"""    for (int b = 0; b < {n}; b++) for (int a = 0; a < 65536; a++) begin
      in_valid = 1; book = b; addr = a; @(negedge clk);
    end""" if mode == "roots" else f"""    for (int i = 0; i < {n}; i++) begin
      int b, a, w; void'($fscanf(fs, "%d %d %d", b, a, w)); fifo[wp % 256] = w; wp++;
      in_valid = 1; book = b; addr = a; @(negedge clk);
    end""")
    check = ("void'($fscanf(fg, \"%d\", w)); want = w;" if mode == "roots" else "want = fifo[rp % 256]; rp++;")
    total = n * 65536 if mode == "roots" else n
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic in_valid = 0; logic [{bb - 1}:0] book = 0; logic [15:0] addr = 0; wire out_valid; wire [5:0] y;
  dut d(.clk(clk), .in_valid(in_valid), .book(book), .addr(addr), .out_valid(out_valid), .y(y));
  integer fg, fs, errs = 0, k = 0, wp = 0, rp = 0, w; int fifo [0:255]; logic [5:0] want;
  always @(posedge clk) if (out_valid === 1'b1) begin
    {check}
    if (y !== want) begin errs++; if (errs < 5) $display("MISMATCH %0d got %0d want %0d", k, y, want); end
    k++;
  end
  initial begin
    fg = $fopen("golden.txt", "r"); fs = $fopen("samples.txt", "r");
    repeat (4) @(negedge clk);
{drive}
    in_valid = 0; repeat (80) @(negedge clk);
    if (k == {total} && errs == 0) $display("PASS assignments=%0d II=1", k); else $display("FAIL checked=%0d of {total} errors=%0d", k, errs);
    $finish;
  end
endmodule
"""


def xsim_run(d: Path, sv: str, tb: str) -> str:
    import search_rtl as S
    (d / "design.sv").write_text(sv, encoding="utf-8")
    (d / "tb.sv").write_text(tb, encoding="utf-8")
    out = S.xsim(d, ["design.sv", "tb.sv"])
    line = [l for l in out.splitlines() if l.startswith(("PASS", "FAIL"))]
    if not line or not line[-1].startswith("PASS"):
        raise RuntimeError(out[-3000:])
    return line[-1]


def verify(args):
    R = int(args.pools.split(",")[0])
    books, group, tab, pk, h = designs(R, args.c, args.kc)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    row = res.setdefault(str(R), {}).setdefault("rtl", {})
    flat = tab.reshape(R, -1)
    rng = random.Random(R)
    samples = [(rng.randrange(group.size), rng.randrange(1 << 16)) for _ in range(args.samples)]
    for name in args.designs.split(","):
        for scope in args.scopes.split(","):
            d = BUILD / f"verify-{name}-{scope}-R{R}"
            books_in = list(range(R)) if scope == "roots" else group.tolist()
            if name == "mdd2":
                sv, stages = rtl_mdd2(pk, d, [int(pk["roots"][g]) for g in books_in])
            elif name == "i8pool":
                sv, stages = rtl_i8pool(books, d, books_in, R)
            else:
                sv, stages = rtl_hybrid(h, tab, books, d, books_in, R)
            bb = max(1, math.ceil(math.log2(len(books_in))))
            if scope == "roots":
                (d / "golden.txt").write_text("\n".join(map(str, flat.reshape(-1).tolist())) + "\n", encoding="ascii")
                (d / "samples.txt").write_text("", encoding="ascii")
                out = xsim_run(d, sv, xsim_tb("roots", R, bb))
            else:
                (d / "samples.txt").write_text("\n".join(f"{p} {a} {flat[group[p], a]}" for p, a in samples) + "\n", encoding="ascii")
                (d / "golden.txt").write_text("", encoding="ascii")
                out = xsim_run(d, sv, xsim_tb("full", len(samples), bb))
            row[f"{name}_{scope}"] = out
            print(f"{name:7s} {scope:5s}: {out}", flush=True)
            OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def route(args):
    sys.path.insert(0, str(WT))
    from scripts.centroid_multicodebook import _route
    R = int(args.pools.split(",")[0])
    books, group, tab, pk, h = designs(R, args.c, args.kc)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    row = res.setdefault(str(R), {}).setdefault("routed", {})
    for name in args.designs.split(","):
        d = BUILD / f"route-{name}-R{R}"
        if name == "mdd2":
            sv, _ = rtl_mdd2(pk, d, [int(pk["roots"][g]) for g in group.tolist()])
        elif name == "i8pool":
            sv, _ = rtl_i8pool(books, d, group.tolist(), R)
        else:
            sv, _ = rtl_hybrid(h, tab, books, d, group.tolist(), R)
        (d / "design.sv").write_text(sv, encoding="utf-8")
        try:
            r = _route(sv, d, "xc7a200tfbg676-2")
            row[name] = {k: r[k] for k in ("luts", "flip_flops", "bram", "dsps", "fmax_mhz", "wns_ns") if k in r}
            print(f"{name:7s} routed: LUT {r['luts']} FF {r['flip_flops']} BRAM {r['bram']} DSP {r['dsps']} F_max {r['fmax_mhz']:.1f} MHz", flush=True)
        except Exception as e:
            row[name] = dict(error=str(e)[-1500:])
            print(f"{name} route failed: {str(e)[-300:]}", flush=True)
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["size", "verify", "route"])
    ap.add_argument("--pools", default="128,256,1024")
    ap.add_argument("--cs", default="4,5")
    ap.add_argument("--kcs", default="2,3,4")
    ap.add_argument("--c", type=int, default=4)
    ap.add_argument("--kc", type=int, default=4)
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--designs", default="mdd2,hybrid")
    ap.add_argument("--scopes", default="full,roots")
    args = ap.parse_args()
    {"size": size, "verify": verify, "route": route}[args.cmd](args)


if __name__ == "__main__":
    main()
