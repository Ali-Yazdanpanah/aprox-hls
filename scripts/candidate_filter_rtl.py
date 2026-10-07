"""Candidate-filter encoder in RTL (layout A), verified in xsim and routed on xc7a200t.

Same function as the other encoders: (pair position, INT8 pair) -> nearest of 64 centroids of that position's pool
codebook (L-infinity, lowest index on ties). A coarse table on the top c bits of x and y gives, per cell, the
candidate count, Kc inline candidate indices and a pointer to overflow chunks (Kc indices each). An in-order engine
issues one pass of Kc candidates per cycle; centroid coordinates come from Kc/2 dual-ported copies of the centroid
memory; Kc INT8 L-infinity units and a min tree finish the pass; a running minimum merges passes (later passes hold
higher indices, so a strict-less merge keeps the lowest index on ties). A cell with more than Kc candidates holds the
input (in_ready low) for its extra passes.

  python scripts/candidate_filter_rtl.py verify|route --pools 128 --configs 4x6,3x8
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoder_structures as ES  # noqa: E402
import encoder_hybrid_rtl as EH  # noqa: E402
from candidate_filter_size import cell_masks  # noqa: E402

ROOT = ES.ROOT
BUILD = ROOT / "build-synth/candidate-filter"
OUT = ROOT / "docs/measurements/candidate-filter-rtl--xc7a200t.json"


def build(R, c, kc, books, tab, book_pool, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    m, K = cell_masks(tab, c)
    n = 1 << c
    gb = max(1, math.ceil(math.log2(R)))
    cntb = max(1, math.ceil(math.log2(int(K.max()) + 1)))
    entries, ovf = [], []
    for g in range(R):
        for cy in range(n):
            for cx in range(n):
                mm = int(m[g, cy, cx])
                cand = [q for q in range(64) if mm >> q & 1]
                inline, rest = cand[:kc], cand[kc:]
                ptr = len(ovf)
                for i in range(0, len(rest), kc):
                    ch = rest[i:i + kc]
                    ovf.append(sum(q << (6 * j) for j, q in enumerate(ch)))
                entries.append((len(cand), ptr, inline))
    nov = max(1, len(ovf))
    pb = max(1, math.ceil(math.log2(nov + 1)))
    EW = cntb + pb + 6 * kc
    words = [cnt | (ptr << cntb) | (sum(q << (6 * j) for j, q in enumerate(inl)) << (cntb + pb)) for cnt, ptr, inl in entries]
    EH.hexfile(d / "coarse.hex", words, EW)
    EH.hexfile(d / "ovf.hex", ovf + [0] * (nov - len(ovf)), 6 * kc)
    bk = books.numpy().astype(np.int64)
    EH.hexfile(d / "cbm.hex", [(int(bk[g, q, 0]) & 255) | ((int(bk[g, q, 1]) & 255) << 8) for g in range(R) for q in range(64)], 16)
    bb, rom = EH.book_rom(d, "poolrom", book_pool, gb, len(book_pool))
    npc = (kc + 1) // 2
    cbm = "".join(f'  (* rom_style = "block" *) logic [15:0] cbm{i} [0:{R * 64 - 1}]; initial $readmemh("cbm.hex", cbm{i});\n' for i in range(npc))
    # min tree over kc slots
    tree, cur, lv = [], [(f"dd[{k}]", f"di[{k}]") for k in range(kc)], 0
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            nd, ni = f"td{lv}_{i // 2}", f"ti{lv}_{i // 2}"
            if i + 1 < len(cur):
                (da, ia), (db, ib) = cur[i], cur[i + 1]
                tree.append(f"  logic [8:0] {nd}; logic [5:0] {ni};\n  always_ff @(posedge clk) if ({db} < {da}) begin {nd} <= {db}; {ni} <= {ib}; end else begin {nd} <= {da}; {ni} <= {ia}; end\n")
            else:
                (da, ia) = cur[i]
                tree.append(f"  logic [8:0] {nd}; logic [5:0] {ni};\n  always_ff @(posedge clk) begin {nd} <= {da}; {ni} <= {ia}; end\n")
            nxt.append((nd, ni))
        cur, lv = nxt, lv + 1
    TL = lv
    sv = f"""module dut(input logic clk, input logic in_valid, output logic in_ready, input logic [{bb - 1}:0] book,
           input logic [15:0] addr, output logic out_valid = 1'b0, output logic [5:0] y);
  function automatic logic [7:0] absd(input logic [7:0] a, input logic [7:0] b);
    logic signed [8:0] t; t = $signed({{a[7], a}}) - $signed({{b[7], b}}); return t[8] ? 8'(-t) : t[7:0];
  endfunction
{rom}  (* rom_style = "block" *) logic [{EW - 1}:0] coarse [0:{R * n * n - 1}]; initial $readmemh("coarse.hex", coarse);
  (* rom_style = "block" *) logic [{6 * kc - 1}:0] ovfm [0:{nov - 1}]; initial $readmemh("ovf.hex", ovfm);
{cbm}  // ---- front: position -> pool codebook, coarse read (held while a multi-pass cell issues)
  logic stall; assign in_ready = !stall;
  logic [{gb - 1}:0] g0, g1; logic [15:0] a0, a1; logic v0 = 1'b0, v1 = 1'b0; logic [{EW - 1}:0] e1;
  always_ff @(posedge clk) if (!stall) begin g0 <= poolrom[book]; a0 <= addr; v0 <= in_valid; end
  always_ff @(posedge clk) if (!stall) begin e1 <= coarse[{{g0, a0[15:{16 - c}], a0[7:{8 - c}]}}]; g1 <= g0; a1 <= a0; v1 <= v0; end
  // ---- issue: one pass of {kc} candidates per cycle
  wire [{cntb - 1}:0] cnt1 = e1[{cntb - 1}:0];
  wire [{pb - 1}:0] ptr1 = e1[{cntb + pb - 1}:{cntb}];
  wire [5:0] np1 = 6'(({cntb + 1}'(cnt1) + {cntb + 1}'d{kc - 1}) / {cntb + 1}'d{kc});
  logic [5:0] p = 6'd0;
  wire lastp = (p + 6'd1 >= np1);
  assign stall = v1 && !lastp;
  always_ff @(posedge clk) p <= (v1 && !lastp) ? p + 6'd1 : 6'd0;
  // ---- stage B: overflow chunk read, pass bookkeeping
  logic [{6 * kc - 1}:0] ovw, inl; logic [5:0] pB; logic [{cntb - 1}:0] cB; logic [{gb - 1}:0] gB; logic [15:0] aB; logic vB = 1'b0, fB, lB;
  always_ff @(posedge clk) begin
    ovw <= ovfm[ptr1 + {pb}'(p) - {pb}'d1]; inl <= e1[{EW - 1}:{cntb + pb}];
    pB <= p; cB <= cnt1; gB <= g1; aB <= a1; vB <= v1; fB <= (p == 6'd0); lB <= lastp;
  end
  wire [{6 * kc - 1}:0] candB = (pB == 6'd0) ? inl : ovw;
  wire [{cntb + 6}:0] baseB = {cntb + 7}'(pB) * {cntb + 7}'d{kc};
  // ---- stage C: centroid fetch (kc reads from {npc} dual-port copies)
  logic [15:0] crd [0:{kc - 1}]; logic [5:0] idC [0:{kc - 1}]; logic okC [0:{kc - 1}]; logic [15:0] aC; logic vC = 1'b0, fC, lC;
  always_ff @(posedge clk) begin
{"".join(f"    crd[{k}] <= cbm{k // 2}[{{gB, candB[{6 * k + 5}:{6 * k}]}}]; idC[{k}] <= candB[{6 * k + 5}:{6 * k}]; okC[{k}] <= (baseB + {cntb + 7}'d{k}) < {cntb + 7}'(cB);\n" for k in range(kc))}    aC <= aB; vC <= vB; fC <= fB; lC <= lB;
  end
  // ---- stage D/E: distances
  logic [7:0] dx [0:{kc - 1}], dy [0:{kc - 1}]; logic [5:0] idD [0:{kc - 1}]; logic okD [0:{kc - 1}]; logic vD = 1'b0, fD, lD;
  logic [8:0] dd [0:{kc - 1}]; logic [5:0] di [0:{kc - 1}]; logic vE = 1'b0, fE, lE;
  always_ff @(posedge clk) begin
    for (int k = 0; k < {kc}; k++) begin
      dx[k] <= absd(aC[7:0], crd[k][7:0]); dy[k] <= absd(aC[15:8], crd[k][15:8]); idD[k] <= idC[k]; okD[k] <= okC[k];
      dd[k] <= okD[k] ? {{1'b0, (dx[k] > dy[k]) ? dx[k] : dy[k]}} : 9'h1ff; di[k] <= idD[k];
    end
    vD <= vC; fD <= fC; lD <= lC; vE <= vD; fE <= fD; lE <= lD;
  end
{"".join(tree)}  logic [{TL}:0] vq = '0, fq, lq;
  always_ff @(posedge clk) begin vq <= {{vq[{TL - 1}:0], vE}}; fq <= {{fq[{TL - 1}:0], fE}}; lq <= {{lq[{TL - 1}:0], lE}}; end
  wire [8:0] pd = {cur[0][0]}; wire [5:0] pi = {cur[0][1]};
  wire vT = vq[{TL - 1}], fT = fq[{TL - 1}], lT = lq[{TL - 1}];
  // ---- merge passes
  logic [8:0] bd; logic [5:0] bi;
  wire take = fT || (pd < bd);
  always_ff @(posedge clk) begin
    if (vT && take) begin bd <= pd; bi <= pi; end
    out_valid <= vT && lT;
    y <= take ? pi : bi;
  end
endmodule
"""
    info = dict(c=c, kc=kc, entry_bits=EW, overflow_chunks=len(ovf), mean_passes=float(np.ceil(K / kc).mean()))
    return sv, info


def tb(mode, n, bb):
    drive = (f"""    for (int b = 0; b < {n}; b++) for (int a = 0; a < 65536; a++) send(b, a);""" if mode == "roots" else
             f"""    for (int i = 0; i < {n}; i++) begin
      int b, a, w; void'($fscanf(fs, "%d %d %d", b, a, w)); fifo[wp % 256] = w; wp++; send(b, a);
    end""")
    check = "void'($fscanf(fg, \"%d\", w)); want = w;" if mode == "roots" else "want = fifo[rp % 256]; rp++;"
    total = n * 65536 if mode == "roots" else n
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic in_valid = 0; logic [{bb - 1}:0] book = 0; logic [15:0] addr = 0; wire in_ready, out_valid; wire [5:0] y;
  dut d(.clk(clk), .in_valid(in_valid), .in_ready(in_ready), .book(book), .addr(addr), .out_valid(out_valid), .y(y));
  integer fg, fs, errs = 0, k = 0, wp = 0, rp = 0, w; longint cycles = 0; int fifo [0:255]; logic [5:0] want; logic acc;
  always @(posedge clk) begin acc <= in_ready; cycles++; end
  always @(posedge clk) if (out_valid === 1'b1) begin
    {check}
    if (y !== want) begin errs++; if (errs < 5) $display("MISMATCH %0d got %0d want %0d", k, y, want); end
    k++;
  end
  task automatic send(input int b, input int a);
    in_valid = 1; book = b; addr = a; @(negedge clk);
    while (!acc) @(negedge clk);
  endtask
  initial begin
    fg = $fopen("golden.txt", "r"); fs = $fopen("samples.txt", "r");
    repeat (4) @(negedge clk);
    cycles = 0;
{drive}
    in_valid = 0; repeat (80) @(negedge clk);
    if (k == {total} && errs == 0) $display("PASS assignments=%0d cycles=%0d", k, cycles); else $display("FAIL checked=%0d of {total} errors=%0d", k, errs);
    $finish;
  end
endmodule
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "route"])
    ap.add_argument("--pools", default="128")
    ap.add_argument("--configs", default="4x6,3x8")
    ap.add_argument("--scopes", default="full,roots")
    ap.add_argument("--samples", type=int, default=200_000)
    args = ap.parse_args()
    R = int(args.pools)
    d0 = torch.load(ES.POOLS / f"pool{R}.pt", weights_only=False)
    books, group = d0["pool"], d0["group"].numpy().astype(np.int64)
    tab = ES.assignment_tables(books)
    flat = tab.reshape(R, -1)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    row = res.setdefault(str(R), {})
    rng = random.Random(R)
    samples = [(rng.randrange(group.size), rng.randrange(1 << 16)) for _ in range(args.samples)]
    for cfg in args.configs.split(","):
        c, kc = map(int, cfg.split("x"))
        r = row.setdefault(cfg, {})
        if args.cmd == "verify":
            for scope in args.scopes.split(","):
                d = BUILD / f"verify-{cfg}-{scope}-R{R}"
                bin_ = list(range(R)) if scope == "roots" else group.tolist()
                sv, info = build(R, c, kc, books, tab, bin_, d)
                r.update(info)
                bb = max(1, math.ceil(math.log2(len(bin_))))
                if scope == "roots":
                    (d / "golden.txt").write_text("\n".join(map(str, flat.reshape(-1).tolist())) + "\n", encoding="ascii")
                    (d / "samples.txt").write_text("", encoding="ascii")
                    out = EH.xsim_run(d, sv, tb("roots", R, bb))
                else:
                    (d / "samples.txt").write_text("\n".join(f"{p} {a} {flat[group[p], a]}" for p, a in samples) + "\n", encoding="ascii")
                    (d / "golden.txt").write_text("", encoding="ascii")
                    out = EH.xsim_run(d, sv, tb("full", len(samples), bb))
                r[f"verify_{scope}"] = out
                print(f"filter {cfg} {scope:5s}: {out}", flush=True)
                OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        else:
            sys.path.insert(0, str(EH.WT))
            from scripts.centroid_multicodebook import _route
            d = BUILD / f"route-{cfg}-R{R}"
            sv, info = build(R, c, kc, books, tab, group.tolist(), d)
            (d / "design.sv").write_text(sv, encoding="utf-8")
            rr = _route(sv, d, "xc7a200tfbg676-2")
            r["routed"] = {k: rr[k] for k in ("luts", "flip_flops", "bram", "dsps", "fmax_mhz", "wns_ns") if k in rr}
            print(f"filter {cfg} routed: LUT {rr['luts']} FF {rr['flip_flops']} BRAM {rr['bram']} DSP {rr['dsps']} F_max {rr['fmax_mhz']:.1f} MHz", flush=True)
            OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
