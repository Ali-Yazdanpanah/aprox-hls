"""Distributed Arithmetic for attention scores: the third table orientation, built.

TinyBERT's pre-softmax scores are ``S[j] = sum_d Q[d] * K[j][d]`` per head, with
``d`` running over ``head_dim = 26`` and ``j`` over key positions. Both operands
are runtime values, so no lowering here gets constant folding, which is the
regime ``docs/read-residency-findings.md`` identifies as the only one where a
table beats arithmetic.

The project already measured two lowerings at exactly this shape --
``docs/measurements/weight-residency--k26-w8.json``, K=26 N=8 W8, weights on
ports:

    arith                     23,339 LUT   68.1 MHz
    table (T-MAC) g=1         14,904 LUT   68.7 MHz
    table (T-MAC) g=2         12,134 LUT   65.9 MHz
    table (T-MAC) g=5 (W4)    17,619 LUT   70.5 MHz, 6,360 MUXF

That last row is the point. In the T-MAC orientation the table holds *activation*
subset sums and the index is a *weight* bit, so the contents are runtime data and
a read is a ``2**g``-to-1 multiplexer over live values: cost grows as ``2**g`` and
the optimum collapses to ``g=2``.

This module builds the other orientation. The table holds subset sums of the
*key* row and the index is a bit of ``Q``:

    T[j][m][p] = sum over i in group m where bit_i(p) == 1 of K[j][d_i]

    S[j] = sum_b s_b * 2**b * sum_m T[j][m][ a_m(b) ],   s_b = -1 if b == A-1

    a_m(b) = { bit_b(Q[d]) : d in group m }

The contents now depend on ``K`` alone. ``K`` is a runtime value, so the table
cannot be baked into the bitstream, but it is *persistent*: ``lutc/attention_scores.py``
already holds each head's ``K`` fixed across ``SEQ`` query rows. So the table is
written once per key tile and read ``SEQ`` times, and it lives in SLICEM
distributed RAM where a read costs ``w`` LUT6 for any ``g <= 6`` rather than
``2**g / 4`` LUT6 per bit. That is the whole bet.

Two things this measures that the unit-cost model could not:

* whether the per-table cost holds up inside a real datapath rather than in a
  bare read harness, and
* what the ``A``-fold read-port replication actually costs. Every activation
  bit-plane reads the same table at a *different* address, so a design that
  retires one score per cycle needs ``A`` concurrent reads and Vivado must
  replicate the memory. The bare harness never showed this.

Zero-padding to a multiple of the group size would be exact, but the last group
is left ragged and its table sized to its real ``2**gs`` instead, because padding
would bill the design for entries it never reads.

Usage::

    uv run python -m scripts.da_attention --verify
    uv run python -m scripts.da_attention --verify --measure
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from math import ceil, log2
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "da-attention"
ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass(frozen=True)
class Spec:
    head_dim: int = 26
    keys: int = 8
    group: int = 6
    act_bits: int = 8
    key_bits: int = 8

    @property
    def groups(self) -> list[tuple[int, int]]:
        """``(start, size)`` per group, last one ragged rather than padded."""
        out = []
        d = 0
        while d < self.head_dim:
            size = min(self.group, self.head_dim - d)
            out.append((d, size))
            d += size
        return out

    @property
    def entry_bits(self) -> int:
        """Widest subset sum of ``group`` signed key values."""
        return self.key_bits + ceil(log2(self.group))

    @property
    def plane_bits(self) -> int:
        """Sum of one entry per group: bounded by ``head_dim * 2**(key_bits-1)``."""
        return self.key_bits + ceil(log2(self.head_dim))

    @property
    def out_bits(self) -> int:
        return self.plane_bits + self.act_bits

    @property
    def tables(self) -> int:
        return self.keys * len(self.groups)

    @property
    def sel_bits(self) -> int:
        return max(1, ceil(log2(max(self.tables, 2))))


def reference(spec: Spec, q: list[int], k: list[list[int]]) -> list[int]:
    return [sum(q[d] * k[j][d] for d in range(spec.head_dim)) for j in range(spec.keys)]


def build_tables(spec: Spec, k: list[list[int]]) -> list[list[list[int]]]:
    """``T[j][m][p]``, the golden model of what the hardware should hold."""
    out = []
    for j in range(spec.keys):
        per_group = []
        for start, size in spec.groups:
            per_group.append(
                [
                    sum(k[j][start + i] for i in range(size) if (p >> i) & 1)
                    for p in range(1 << size)
                ]
            )
        out.append(per_group)
    return out


def design_sv(spec: Spec) -> tuple[str, str]:
    """The measured datapath. Tables in distributed RAM, ``A`` planes unrolled."""
    g = spec.groups
    ent, pl, out_w = spec.entry_bits, spec.plane_bits, spec.out_bits
    name = f"da_attn_k{spec.head_dim}_n{spec.keys}_g{spec.group}_a{spec.act_bits}"
    L = [
        f"module {name} (",
        "  input  logic clk,",
        "  input  logic we,",
        f"  input  logic [{spec.sel_bits - 1}:0] wsel,",
        f"  input  logic [{spec.group - 1}:0] waddr,",
        f"  input  logic signed [{ent - 1}:0] wdata,",
        f"  input  logic [{spec.head_dim * spec.act_bits - 1}:0] q,",
        f"  output logic [{spec.keys * out_w - 1}:0] s",
        ");",
    ]

    # One memory per (key, group). A single shared write bus with a decoded
    # select: that is what a real loader looks like, and it keeps the write cost
    # to one decoder rather than one port per table.
    t = 0
    for j in range(spec.keys):
        for m, (_, size) in enumerate(g):
            depth = 1 << size
            L.append(
                f'  (* ram_style = "distributed" *) logic signed [{ent - 1}:0] '
                f"mem{j}_{m} [{depth}];"
            )
            L.append(
                f"  always_ff @(posedge clk) if (we && wsel == {spec.sel_bits}'d{t})"
                f" mem{j}_{m}[waddr[{size - 1}:0]] <= wdata;"
            )
            t += 1

    # Addresses are shared across key positions: bit b of each activation in the
    # group. This is the broadcast that makes the orientation work -- one address
    # per (group, plane) drives every key position's table.
    for b in range(spec.act_bits):
        for m, (start, size) in enumerate(g):
            bits = ", ".join(
                f"q[{(start + i) * spec.act_bits + b}]" for i in reversed(range(size))
            )
            L.append(f"  wire [{size - 1}:0] a{m}_b{b} = {{{bits}}};")

    for j in range(spec.keys):
        for b in range(spec.act_bits):
            terms = []
            for m, (_, size) in enumerate(g):
                L.append(
                    f"  wire signed [{ent - 1}:0] r{j}_{m}_{b} = mem{j}_{m}[a{m}_b{b}];"
                )
                terms.append(f"{pl}'(r{j}_{m}_{b})")
            L.append(
                f"  wire signed [{pl - 1}:0] p{j}_{b} = " + " + ".join(terms) + ";"
            )
        # Sign of the top activation bit is negative: two's complement.
        acc = []
        for b in range(spec.act_bits):
            sign = "-" if b == spec.act_bits - 1 else "+"
            acc.append(f"{sign} ({out_w}'(p{j}_{b}) <<< {b})")
        expr = " ".join(acc).lstrip("+ ")
        L.append(f"  wire signed [{out_w - 1}:0] s{j} = {expr};")
        L.append(f"  assign s[{(j + 1) * out_w - 1}:{j * out_w}] = s{j};")

    L.append("endmodule")
    # Trailing newline: the harness runs Verilator with -Wall, where EOFNEWLINE
    # is an error.
    return "\n".join(L) + "\n", name


def testbench_cpp(spec: Spec, trials: int, seed: int) -> str:
    """Random Q and K, tables loaded through the write port, compared to the
    reference dot product computed independently in the testbench."""
    ent, out_w = spec.entry_bits, spec.out_bits
    g = spec.groups
    return f"""// Generated by scripts/da_attention.py
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "Vdut.h"
#include "verilated.h"

static const int K = {spec.head_dim};
static const int N = {spec.keys};
static const int A = {spec.act_bits};
static const int ENT = {ent};
static const int OUT = {out_w};
static const int NG = {len(g)};
static const int GSTART[NG] = {{{", ".join(str(s) for s, _ in g)}}};
static const int GSIZE[NG]  = {{{", ".join(str(z) for _, z in g)}}};

static void set_bits(uint32_t* w, int lo, int width, uint32_t val) {{
  for (int i = 0; i < width; i++) {{
    int b = lo + i, wi = b >> 5, bi = b & 31;
    if ((val >> i) & 1u) w[wi] |= (1u << bi); else w[wi] &= ~(1u << bi);
  }}
}}

static int64_t get_signed(const uint32_t* w, int lo, int width) {{
  uint64_t v = 0;
  for (int i = 0; i < width; i++) {{
    int b = lo + i, wi = b >> 5, bi = b & 31;
    if ((w[wi] >> bi) & 1u) v |= (1ull << i);
  }}
  if (width < 64 && (v >> (width - 1)) & 1ull) v |= ~((1ull << width) - 1ull);
  return (int64_t)v;
}}

int main(int argc, char** argv) {{
  Verilated::commandArgs(argc, argv);
  Vdut* dut = new Vdut;
  srand({seed});
  int fails = 0;

  for (int trial = 0; trial < {trials}; trial++) {{
    std::vector<int> q(K);
    std::vector<std::vector<int>> kmat(N, std::vector<int>(K));
    for (int d = 0; d < K; d++) q[d] = (rand() % 256) - 128;
    for (int j = 0; j < N; j++)
      for (int d = 0; d < K; d++) kmat[j][d] = (rand() % 256) - 128;

    // Load every table through the shared write bus.
    dut->we = 1;
    int sel = 0;
    for (int j = 0; j < N; j++) {{
      for (int m = 0; m < NG; m++) {{
        for (int p = 0; p < (1 << GSIZE[m]); p++) {{
          int acc = 0;
          for (int i = 0; i < GSIZE[m]; i++)
            if ((p >> i) & 1) acc += kmat[j][GSTART[m] + i];
          dut->wsel = sel;
          dut->waddr = p;
          dut->wdata = acc & ((1 << ENT) - 1);
          dut->clk = 0; dut->eval();
          dut->clk = 1; dut->eval();
        }}
        sel++;
      }}
    }}
    dut->we = 0;

    // Apply Q and read the scores back.
    uint32_t* qp = reinterpret_cast<uint32_t*>(&dut->q);
    for (int d = 0; d < K; d++) set_bits(qp, d * A, A, (uint32_t)(q[d] & 0xFF));
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->eval();

    const uint32_t* sp = reinterpret_cast<const uint32_t*>(&dut->s);
    for (int j = 0; j < N; j++) {{
      int64_t got = get_signed(sp, j * OUT, OUT);
      int64_t want = 0;
      for (int d = 0; d < K; d++) want += (int64_t)q[d] * (int64_t)kmat[j][d];
      if (got != want) {{
        if (fails < 8)
          printf("MISMATCH trial=%d j=%d got=%lld want=%lld\\n",
                 trial, j, (long long)got, (long long)want);
        fails++;
      }}
    }}
  }}
  const char* path = (argc > 1) ? argv[1] : "verify.txt";
  FILE* out = fopen(path, "w");
  fprintf(out, "%s trials=%d outputs=%d fails=%d\\n",
          fails ? "FAIL" : "PASS", {trials}, {trials} * N, fails);
  fclose(out);
  printf("%s trials=%d outputs=%d fails=%d\\n",
         fails ? "FAIL" : "PASS", {trials}, {trials} * N, fails);
  delete dut;
  return 0;
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-dim", type=int, default=26)
    parser.add_argument("--keys", type=int, nargs="+", default=[8])
    parser.add_argument("--groups", type=int, nargs="+", default=[6])
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for keys in args.keys:
        for group in args.groups:
            spec = Spec(
                head_dim=args.head_dim,
                keys=keys,
                group=group,
                act_bits=args.act_bits,
            )
            source, top = design_sv(spec)
            work = BUILD / top
            work.mkdir(parents=True, exist_ok=True)
            (work / "design.sv").write_text(source, encoding="utf-8", newline="")
            print(
                f"\n=== K={spec.head_dim} N={spec.keys} g={spec.group} A={spec.act_bits}"
                f" | {len(spec.groups)} groups {spec.groups}"
                f" | entry {spec.entry_bits}b plane {spec.plane_bits}b out {spec.out_bits}b"
                f" | {spec.tables} tables ===",
                flush=True,
            )
            row: dict = {
                "head_dim": spec.head_dim,
                "keys": spec.keys,
                "group": spec.group,
                "act_bits": spec.act_bits,
                "n_groups": len(spec.groups),
                "entry_bits": spec.entry_bits,
                "out_bits": spec.out_bits,
                "tables": spec.tables,
            }

            if args.verify:
                from lutc.sim import _verilate  # noqa: PLC0415
                from lutc.tools import toolchain  # noqa: PLC0415

                (work / "tb.cpp").write_text(
                    testbench_cpp(spec, args.trials, args.seed),
                    encoding="utf-8",
                    newline="",
                )
                tools = toolchain()
                _verilate(tools, work, top, waive=("UNUSEDSIGNAL",))
                tools.run("./obj_dir/sim", "verify.txt", cwd=work)
                verdict = (work / "verify.txt").read_text().strip()
                print(f"  verify: {verdict}", flush=True)
                row["verify"] = verdict
                if "PASS" not in verdict:
                    row["measured"] = False
                    rows.append(row)
                    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                    print("  refusing to measure a design that is not bit-exact")
                    continue

            if args.measure:
                from lutc.vivado import implement  # noqa: PLC0415

                m = implement(
                    source,
                    top,
                    work / "vivado",
                    part=args.part,
                    target_ns=4.0,
                    clocked=True,
                    out_of_context=True,
                    max_dsp=0,
                    stages=1,
                    timeout=3600,
                )
                row.update(
                    luts=m.luts,
                    carry=m.carry,
                    muxf=m.muxf,
                    bram=m.bram,
                    flip_flops=getattr(m, "flip_flops", None),
                    fmax_mhz=m.fmax_mhz,
                )
                print(
                    f"  LUT {m.luts:,}  CARRY {m.carry:,}  MUXF {m.muxf:,}"
                    f"  BRAM {m.bram}  F_max {m.fmax_mhz:.1f} MHz",
                    flush=True,
                )
                print(
                    "  reference at this shape (K=26 N=8 W8, streamed, measured):"
                    " arith 23,339 | T-MAC g=2 12,134 | T-MAC g=1 14,904"
                )
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
