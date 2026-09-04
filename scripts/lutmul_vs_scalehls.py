"""LUTMUL's mechanism against a ScaleHLS-style tuned HLS schedule.

Two published approaches to the same constant-weight mat-vec, both measured
through this project's Vivado path so the numbers are commensurable.

**LUTMUL (ASPDAC'25)** packs each constant multiply into hand-instantiated
``LUT6_2`` primitives. With a constant weight the product is a pure function of
the activation bits, so each product bit is a small truth table. A ``LUT6_2``
yields two such bits per primitive: tie ``I4=0`` and ``I5=1``, put one bit's
truth table in ``INIT[15:0]`` (read by ``O5``, a function of ``I0..I4``) and the
other in ``INIT[47:32]`` (read by ``O6`` with ``I5=1``). The reduction afterwards
is an ordinary adder tree -- their contribution is the multiplier, not the sum.

**ScaleHLS (HPCA'22)** emits HLS C++ carrying schedule directives -- loop
unrolling, pipelining, array partitioning -- and hands it to Vivado HLS. Their
DSE engine searches those directives.  This script does *not* run the upstream
ScaleHLS compiler: it sets the fully-unrolled, II=1 schedule directly and runs
Vivado HLS.  Results are therefore labelled ``tuned-vivado-hls`` and must not be
reported as measurements of ScaleHLS itself.

``LUT6_2`` is a vendor primitive and therefore *outside* this project's verified
seam, which normally forbids them. That is the point of the exercise -- LUTMUL's
advantage rests on exactly the primitive we exclude -- so this script is a
deliberate excursion and its output is not gated by the equivalence harness.
A Python golden is checked instead.

Usage::

    uv run python -m scripts.lutmul_vs_scalehls
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.vivado import VivadoError, implement

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "lutmul-vs-scalehls"
ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    approach: str
    k: int
    n: int
    w_bits: int
    act_bits: int
    luts: int
    lut_logic: int
    dsps: int
    carry: int
    muxf: int
    flip_flops: int
    fmax_mhz: float | None
    seconds: float


def _weights(n: int, k: int, w_bits: int, seed: int) -> tuple[tuple[int, ...], ...]:
    limit = 1 << (w_bits - 1)
    rng = random.Random(seed)
    rows = []
    for index in range(n):
        row = [rng.randrange(-limit, limit) for _ in range(k)]
        if index == 0:
            row[0], row[1] = -limit, limit - 1
        rows.append(tuple(row))
    return tuple(rows)


def _signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value >> (bits - 1) else value


def golden(weights, activations) -> list[int]:
    return [sum(w * a for w, a in zip(row, activations, strict=True)) for row in weights]


# --------------------------------------------------------------------------
# LUTMUL: constant multiply as packed LUT6_2 primitives
# --------------------------------------------------------------------------


def _product_bit_tables(
    weight: int, act_bits: int, prod_bits: int, *, unsigned_act: bool = True
) -> list[int]:
    """Truth table per product bit, over the ``2**act_bits`` activation patterns.

    The weight is constant, so ``w * a`` is a function of the activation bits
    alone. Entry ``i`` of a bit's table is that bit of the product for
    activation pattern ``i``, read as two's complement.

    ``unsigned_act`` matches LUTMUL, whose Figure 5 states the weights are int4
    and the product int8 in two's complement while "activation are all unsigned
    numbers (uint4)". Signing the activations changes every table, so this is not
    a detail that can be left to taste.
    """
    tables = [0] * prod_bits
    for pattern in range(1 << act_bits):
        value = pattern if unsigned_act else _signed(pattern, act_bits)
        product = weight * value
        raw = product & ((1 << prod_bits) - 1)
        for bit in range(prod_bits):
            if (raw >> bit) & 1:
                tables[bit] |= 1 << pattern
    return tables


def _lut6_2_init(low_table: int, high_table: int, act_bits: int) -> int:
    """Pack two functions of ``act_bits`` inputs into one LUT6_2 INIT.

    ``O5`` is a function of I0..I4 and reads ``INIT[31:0]``; ``O6`` is a function
    of I0..I5 and reads all 64 bits. Tying ``I4=0`` confines ``O5`` to
    ``INIT[15:0]``, and tying ``I5=1`` puts ``O6`` at ``INIT[47:32]``, so the two
    halves never alias.
    """
    if act_bits > 5:
        raise ValueError(
            f"a LUT6_2 addresses at most five independent inputs per output, so "
            f"act_bits={act_bits} cannot be packed this way"
        )
    span = 1 << act_bits
    mask = (1 << span) - 1
    return (low_table & mask) | ((high_table & mask) << 32)


def lutmul_verilog(
    weights, act_bits: int, name: str, *, pipelined: bool = True,
    unsigned_act: bool = True,
) -> tuple[str, int, int, int]:
    n, k = len(weights), len(weights[0])
    w_bits = max(2, max(abs(w) for row in weights for w in row).bit_length() + 1)
    prod_bits = w_bits + act_bits
    lo, hi = (0, (1 << act_bits) - 1) if unsigned_act else (
        -(1 << (act_bits - 1)), (1 << (act_bits - 1)) - 1
    )
    acc_low = sum(min(w * lo, w * hi) for row in weights for w in row)
    acc_high = sum(max(w * lo, w * hi) for row in weights for w in row)
    accw = max(acc_low.bit_length(), acc_high.bit_length()) + 2

    lines: list[str] = []
    lines.append("// LUTMUL-style: every constant multiply packed into LUT6_2 primitives.")
    lines.append(
        f"// K={k} N={n} W{w_bits}/A{act_bits}, product {prod_bits} bits,"
        f" acc {accw} bits."
    )
    lines.append(f"module {name} (")
    lines.append("  input  wire clk,")
    lines.append(f"  input  wire [{k * act_bits - 1}:0] addr,")
    lines.append(f"  output wire [{n * accw - 1}:0] y")
    lines.append(");")
    lines.append(f"  reg [{k * act_bits - 1}:0] addr_q;")
    lines.append("  always @(posedge clk) addr_q <= addr;")
    lines.append("  wire gnd = 1'b0;")
    lines.append("  wire vdd = 1'b1;")

    count = 0
    for channel, row in enumerate(weights):
        products: list[str] = []
        for position, weight in enumerate(row):
            base = position * act_bits
            wire = f"prod{channel}_{position}"

            if act_bits <= 5:
                # LUTMUL's packing: two product bits per LUT6_2 primitive.
                ins = ", ".join(
                    f".I{b}(addr_q[{base + b}])" if b < act_bits else
                    (".I4(gnd)" if b == 4 else ".I5(vdd)")
                    for b in range(6)
                )
                tables = _product_bit_tables(
                    weight, act_bits, prod_bits, unsigned_act=unsigned_act
                )
                bits: list[str] = []
                for pair in range(0, prod_bits, 2):
                    low = tables[pair]
                    high = tables[pair + 1] if pair + 1 < prod_bits else 0
                    init = _lut6_2_init(low, high, act_bits)
                    o5 = f"p{channel}_{position}_{pair}"
                    o6 = f"p{channel}_{position}_{pair + 1}"
                    lines.append(f"  wire {o5}, {o6};")
                    lines.append(
                        f"  LUT6_2 #(.INIT(64'h{init:016X})) l{count} ({ins},"
                        f" .O5({o5}), .O6({o6}));"
                    )
                    count += 1
                    bits.append(o5)
                    if pair + 1 < prod_bits:
                        bits.append(o6)
                packed = "{" + ", ".join(reversed(bits[:prod_bits])) + "}"
                lines.append(f"  wire signed [{prod_bits - 1}:0] {wire} = {packed};")
            else:
                # Past five activation bits a product bit is no longer a
                # function of what one LUT6_2 addresses, so the packing is
                # unavailable and the mechanism becomes a table over the whole
                # activation -- 2**act_bits entries -- left for the tool to map
                # into LUT6 cascades. This is LUTMUL's principle without its
                # optimisation, which is precisely why the method targets low
                # activation precision.
                sel = f"a{channel}_{position}"
                lines.append(
                    f"  wire [{act_bits - 1}:0] {sel} ="
                    f" addr_q[{base + act_bits - 1}:{base}];"
                )
                lines.append(f"  reg signed [{prod_bits - 1}:0] {wire}_r;")
                lines.append(f"  always @(*) case ({sel})")
                for pattern in range(1 << act_bits):
                    value = pattern if unsigned_act else _signed(pattern, act_bits)
                    raw = (weight * value) & ((1 << prod_bits) - 1)
                    lines.append(
                        f"    {act_bits}'d{pattern}: {wire}_r ="
                        f" {prod_bits}'h{raw:X};"
                    )
                lines.append("  endcase")
                lines.append(f"  wire signed [{prod_bits - 1}:0] {wire} = {wire}_r;")
                count += 1
            products.append(wire)

        # The reduction, level by level, with an optional register after each.
        # Registering every level is the maximum-throughput form: the critical
        # path becomes one 13-bit add on its carry chain rather than log2(K) of
        # them in series, which is the whole reason HLS reaches a higher clock.
        # Widths grow one bit per level rather than sitting at the accumulator
        # width, so the pipeline is not paying for range it cannot reach.
        level = products
        width = prod_bits
        depth = 0
        while len(level) > 1:
            nxt: list[str] = []
            for index in range(0, len(level) - 1, 2):
                out = f"s{channel}_{depth}_{index // 2}"
                lines.append(f"  wire signed [{width}:0] {out}_c;")
                lines.append(
                    f"  assign {out}_c = $signed({level[index]})"
                    f" + $signed({level[index + 1]});"
                )
                if pipelined:
                    lines.append(f"  reg signed [{width}:0] {out};")
                    lines.append(f"  always @(posedge clk) {out} <= {out}_c;")
                else:
                    lines.append(f"  wire signed [{width}:0] {out} = {out}_c;")
                nxt.append(out)
            if len(level) % 2:
                carried = f"c{channel}_{depth}"
                lines.append(f"  wire signed [{width}:0] {carried}_c;")
                lines.append(f"  assign {carried}_c = $signed({level[-1]});")
                if pipelined:
                    lines.append(f"  reg signed [{width}:0] {carried};")
                    lines.append(f"  always @(posedge clk) {carried} <= {carried}_c;")
                else:
                    lines.append(f"  wire signed [{width}:0] {carried} = {carried}_c;")
                nxt.append(carried)
            level = nxt
            width += 1
            depth += 1
        tree_depth = depth
        lines.append(
            f"  wire signed [{accw - 1}:0] acc{channel} ="
            f" $signed({level[0]});"
        )

    fields = ", ".join(f"acc{c}" for c in reversed(range(n)))
    lines.append(f"  reg [{n * accw - 1}:0] y_q;")
    lines.append("  always @(posedge clk) y_q <= {" + fields + "};")
    lines.append("  assign y = y_q;")
    lines.append("endmodule")
    lines.append("")
    # input register + the LUT stage + one per registered tree level + output
    stages = 2 + (tree_depth if pipelined else 0)
    return "\n".join(lines), accw, count, stages


# --------------------------------------------------------------------------
# ScaleHLS: HLS C++ carrying schedule directives
# --------------------------------------------------------------------------


def scalehls_cpp(weights, act_bits: int, accw: int, name: str) -> str:
    n, k = len(weights), len(weights[0])
    w_bits = max(2, max(abs(w) for row in weights for w in row).bit_length() + 1)
    rows = ",\n".join(
        "    {" + ", ".join(str(w) for w in row) + "}" for row in weights
    )
    return f"""#include <ap_int.h>

// ScaleHLS-style: the same mat-vec with the schedule directives their DSE
// engine converges to for a small kernel -- full unroll, II=1 pipeline, and the
// weight array partitioned completely so every element is readable at once.

void {name}(ap_uint<{k * act_bits}> addr, ap_uint<{n * accw}> *y) {{
#pragma HLS INTERFACE ap_none port=addr
#pragma HLS INTERFACE ap_none port=y
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS PIPELINE II=1

  const ap_int<{w_bits}> w[{n}][{k}] = {{
{rows}
  }};
#pragma HLS ARRAY_PARTITION variable=w complete dim=0

  ap_uint<{n * accw}> out = 0;
  for (int i = 0; i < {n}; ++i) {{
#pragma HLS UNROLL
    ap_int<{accw}> acc = 0;
    for (int j = 0; j < {k}; ++j) {{
#pragma HLS UNROLL
      ap_uint<{act_bits}> a =
          addr.range(j * {act_bits} + {act_bits - 1}, j * {act_bits});
      acc += (ap_int<{accw}>)w[i][j] * (ap_int<{accw}>)a;
    }}
    out.range(i * {accw} + {accw - 1}, i * {accw}) = acc;
  }}
  *y = out;
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--act-bits", type=int, default=4)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hls", default=r"H:/Xilinx/Vivado/2019.1/bin/vivado_hls.bat")
    parser.add_argument(
        "--pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="register every level of the LUTMUL adder tree; --no-pipeline gives "
        "the combinational form, which is the confound the first run had",
    )
    parser.add_argument(
        "--unsigned-act",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="LUTMUL's activations are uint4 (their Figure 5); signing them "
        "changes every table entry",
    )
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    weights = _weights(args.channels, args.k, args.w_bits, args.seed)
    name_l = f"lutmul_k{args.k}_n{args.channels}"
    verilog, accw, prim, stages = lutmul_verilog(
        weights, args.act_bits, name_l, pipelined=args.pipeline,
        unsigned_act=args.unsigned_act,
    )

    print(f"part {args.part}, {args.target_ns} ns, out-of-context, fabric only")
    print(
        f"K={args.k} N={args.channels} W{args.w_bits}/A{args.act_bits}, "
        f"acc={accw} bits, {prim} LUT6_2 primitives, "
        f"{'pipelined' if args.pipeline else 'combinational'} ({stages} stages)"
    )
    header = (
        f"{'approach':<14}{'LUT':>8}{'DSP':>5}{'CARRY':>7}"
        f"{'MUXF':>7}{'FF':>7}{'F_max':>8}{'min':>7}"
    )
    print(header)
    print("-" * len(header))

    rows: list[Row] = []

    # --- LUTMUL
    directory = BUILD / "lutmul"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "design.v").write_text(verilog, encoding="utf-8", newline="\n")
    started = time.time()
    try:
        measured = implement(
            verilog, name_l, directory / "pnr",
            part=args.part, target_ns=args.target_ns, clocked=True,
            out_of_context=True, max_dsp=0, stages=stages, timeout=args.timeout,
        )
        rows.append(Row(
            approach="LUTMUL", k=args.k, n=args.channels, w_bits=args.w_bits,
            act_bits=args.act_bits, luts=measured.luts, lut_logic=measured.lut_logic,
            dsps=measured.dsps, carry=measured.carry, muxf=measured.muxf,
            flip_flops=measured.flip_flops, fmax_mhz=measured.fmax_mhz,
            seconds=round(time.time() - started, 1),
        ))
    except VivadoError as exc:
        print(f"{'LUTMUL':<14}  FAILED: {str(exc)[:60]}")

    # --- ScaleHLS
    name_s = f"scalehls_k{args.k}_n{args.channels}"
    directory = BUILD / "scalehls"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "kernel.cpp").write_text(
        scalehls_cpp(weights, args.act_bits, accw, name_s), encoding="utf-8", newline="\n"
    )
    (directory / "run.tcl").write_text(
        f"open_project -reset proj\nset_top {name_s}\nadd_files kernel.cpp\n"
        f"open_solution -reset sol\nset_part {{{args.part}}}\n"
        f"create_clock -period {args.target_ns} -name default\ncsynth_design\nexit\n",
        encoding="utf-8", newline="\n",
    )
    started = time.time()
    result = subprocess.run(
        [args.hls, "-f", "run.tcl"], cwd=directory, capture_output=True,
        text=True, timeout=args.timeout, env={**os.environ, "MSYS_NO_PATHCONV": "1"},
    )
    (directory / "hls.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    rtl_dir = directory / "proj/sol/syn/verilog"
    if not rtl_dir.is_dir():
        print(f"{'ScaleHLS':<14}  HLS produced no RTL; see {directory / 'hls.log'}")
    else:
        combined = "\n".join(
            p.read_text(encoding="utf-8", errors="replace") for p in sorted(rtl_dir.glob("*.v"))
        )
        top = f"{name_s}_top"
        combined += (
            f"\nmodule {top} (\n  input wire clk,\n"
            f"  input wire [{args.k * args.act_bits - 1}:0] addr,\n"
            f"  output wire [{args.channels * accw - 1}:0] y\n);\n"
            f"  {name_s} u (.ap_clk(clk), .ap_rst(1'b0), .addr_V(addr), .y_V(y));\n"
            f"endmodule\n"
        )
        try:
            measured = implement(
                combined, top, directory / "pnr",
                part=args.part, target_ns=args.target_ns, clocked=True,
                out_of_context=True, max_dsp=0, stages=1, timeout=args.timeout,
            )
            rows.append(Row(
                approach="tuned-vivado-hls", k=args.k, n=args.channels,
                w_bits=args.w_bits,
                act_bits=args.act_bits, luts=measured.luts, lut_logic=measured.lut_logic,
                dsps=measured.dsps, carry=measured.carry, muxf=measured.muxf,
                flip_flops=measured.flip_flops, fmax_mhz=measured.fmax_mhz,
                seconds=round(time.time() - started, 1),
            ))
        except VivadoError as exc:
            print(f"{'tuned HLS':<14}  FAILED: {str(exc)[:60]}")

    nan = float("nan")
    for row in rows:
        print(
            f"{row.approach:<14}{row.luts:>8,}{row.dsps:>5}{row.carry:>7,}"
            f"{row.muxf:>7,}{row.flip_flops:>7,}"
            f"{(row.fmax_mhz if row.fmax_mhz is not None else nan):>8.1f}"
            f"{row.seconds / 60:>7.1f}"
        )
    args.output.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")

    if len(rows) == 2:
        a, b = rows[0], rows[1]
        print()
        print(f"LUTMUL is {b.luts / a.luts:.2f}x smaller in LUTs"
              if a.luts < b.luts else
              f"tuned Vivado HLS is {a.luts / b.luts:.2f}x smaller in LUTs")
        if a.fmax_mhz and b.fmax_mhz:
            print(
                f"F_max: LUTMUL {a.fmax_mhz:.1f} MHz, "
                f"tuned Vivado HLS {b.fmax_mhz:.1f} MHz"
            )
    if not args.keep:
        for sub in ("lutmul/pnr", "scalehls/pnr"):
            shutil.rmtree(BUILD / sub, ignore_errors=True)
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
