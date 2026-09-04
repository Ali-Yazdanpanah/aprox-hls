"""LUTMUL with Weight Select: two weights per LUT6_2 group, folded over cycles.

This is the mechanism behind their claim of *"only two look-up tables on average
for a single 4-bit multiplication"*, and it needs the input the parallel version
throws away.

Their Figure 5: ``I0..I3`` carry the uint4 activation, ``I5`` is tied high to
enable both output ports, and **``I4`` is a Weight Select signal that chooses
between two weights embedded in the same primitive**. So ``O5`` is a function of
five inputs -- four activation bits plus WS -- and its 32-entry table holds one
product bit for *weight A* in the low half and for *weight B* in the high half.
Four primitives therefore cover the whole eight-bit product for **either** of two
weights: four primitives per pair, two per weight.

The catch, which their per-multiply figure does not carry: the two products
cannot be produced in the same cycle. WS has to be sequenced, so the design
folds -- half the multiplier area at half the throughput. Whether that is a win
depends on what you are measuring, which is the point of measuring it.

Fold 2 here means the activation bus carries ``K/2`` values per cycle and the
accumulator runs for two cycles per result:

    cycle 0   WS=0   positions 0 .. K/2-1
    cycle 1   WS=1   positions K/2 .. K-1

``LUT6_2`` is a vendor primitive and outside this project's verified seam. The
tables are checked exhaustively against Python instead.

Usage::

    uv run python -m scripts.lutmul_folded --k 16 --channels 8
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.vivado import VivadoError, implement

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "lutmul-folded"
ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    variant: str
    k: int
    n: int
    fold: int
    primitives: int
    luts_per_multiply: float
    cycles_per_result: int
    luts: int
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


def ws_init(w0: int, w1: int, act_bits: int, bit_low: int, bit_high: int,
            prod_bits: int) -> int:
    """One LUT6_2 INIT holding two product bits, for either of two weights.

    The index into each half is ``{WS, activation}``, so entries 0..15 answer for
    ``w0`` and 16..31 for ``w1``. ``O5`` reads ``INIT[31:0]``; ``O6``, with
    ``I5`` tied high, reads ``INIT[63:32]``.
    """
    span = 1 << act_bits
    init = 0
    for ws, weight in ((0, w0), (1, w1)):
        for a in range(span):
            index = ws * span + a
            raw = (weight * a) & ((1 << prod_bits) - 1)
            if (raw >> bit_low) & 1:
                init |= 1 << index
            if bit_high < prod_bits and (raw >> bit_high) & 1:
                init |= 1 << (32 + index)
    return init


def folded_verilog(
    weights, act_bits: int, name: str, fold: int, *, pipelined: bool = True
) -> tuple[str, int, int, int]:
    n, k = len(weights), len(weights[0])
    if k % fold:
        raise ValueError(f"K={k} is not divisible by fold={fold}")
    if fold != 2:
        raise ValueError("Weight Select packs exactly two weights, so fold must be 2")
    slots = k // fold
    w_bits = max(2, max(abs(w) for row in weights for w in row).bit_length() + 1)
    prod_bits = w_bits + act_bits

    acc_low = sum(min(w * 0, w * ((1 << act_bits) - 1)) for row in weights for w in row)
    acc_high = sum(max(w * 0, w * ((1 << act_bits) - 1)) for row in weights for w in row)
    accw = max(acc_low.bit_length(), acc_high.bit_length()) + 2

    lines: list[str] = []
    lines.append("// LUTMUL with Weight Select: two weights per LUT6_2 group, folded 2x.")
    lines.append(
        f"// K={k} (in {slots} slots x {fold} passes) N={n} W{w_bits}/uint{act_bits},"
        f" product {prod_bits} bits, acc {accw} bits."
    )
    lines.append(f"module {name} (")
    lines.append("  input  wire clk,")
    lines.append(f"  input  wire [{slots * act_bits - 1}:0] addr,")
    lines.append("  input  wire ws,")
    lines.append("  input  wire start,")
    lines.append(f"  output wire [{n * accw - 1}:0] y")
    lines.append(");")
    lines.append(f"  reg [{slots * act_bits - 1}:0] addr_q;")
    lines.append("  reg ws_q, start_q;")
    lines.append("  always @(posedge clk) begin")
    lines.append("    addr_q <= addr; ws_q <= ws; start_q <= start;")
    lines.append("  end")
    lines.append("  wire vdd = 1'b1;")
    lines.append("  // start, delayed to meet the pass value at the accumulator")
    lines.append("  reg [15:0] start_pipe;")
    lines.append("  always @(posedge clk) start_pipe <= {start_pipe[14:0], start_q};")

    count = 0
    for channel, row in enumerate(weights):
        products: list[str] = []
        for slot in range(slots):
            w0, w1 = row[slot], row[slot + slots]
            base = slot * act_bits
            ins = ", ".join(
                [f".I{b}(addr_q[{base + b}])" for b in range(act_bits)]
                + [".I4(ws_q)", ".I5(vdd)"]
            )
            bits: list[str] = []
            for pair in range(0, prod_bits, 2):
                init = ws_init(w0, w1, act_bits, pair, pair + 1, prod_bits)
                o5 = f"p{channel}_{slot}_{pair}"
                o6 = f"p{channel}_{slot}_{pair + 1}"
                lines.append(f"  wire {o5}, {o6};")
                lines.append(
                    f"  LUT6_2 #(.INIT(64'h{init:016X})) l{count} ({ins},"
                    f" .O5({o5}), .O6({o6}));"
                )
                count += 1
                bits.append(o5)
                if pair + 1 < prod_bits:
                    bits.append(o6)
            wire = f"prod{channel}_{slot}"
            packed = "{" + ", ".join(reversed(bits[:prod_bits])) + "}"
            lines.append(f"  wire signed [{prod_bits - 1}:0] {wire} = {packed};")
            products.append(wire)

        # Reduce this pass, then accumulate across the two passes. Every level
        # is registered when asked, so the folded design is scheduled the same
        # way as the parallel one and the comparison isolates the mechanism.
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
                keep = f"c{channel}_{depth}"
                lines.append(f"  wire signed [{width}:0] {keep}_c;")
                lines.append(f"  assign {keep}_c = $signed({level[-1]});")
                if pipelined:
                    lines.append(f"  reg signed [{width}:0] {keep};")
                    lines.append(f"  always @(posedge clk) {keep} <= {keep}_c;")
                else:
                    lines.append(f"  wire signed [{width}:0] {keep} = {keep}_c;")
                nxt.append(keep)
            level = nxt
            width += 1
            depth += 1
        tree_depth = depth  # noqa: F841 - read after the loop
        lines.append(f"  wire signed [{accw - 1}:0] pass{channel} = $signed({level[0]});")
        lines.append(f"  reg signed [{accw - 1}:0] acc{channel};")
        # The tree delays the pass value by tree_depth cycles, so the start flag
        # has to be delayed by the same amount or the accumulator clears against
        # the wrong pass -- a one-cycle slip here is silent and wrong.
        lines.append(f"  always @(posedge clk) acc{channel} <=")
        lines.append(f"      start_d ? pass{channel} : acc{channel} + pass{channel};")

    fields = ", ".join(f"acc{c}" for c in reversed(range(n)))
    lines.append("  assign y = {" + fields + "};")
    lines.append("endmodule")
    lines.append("")

    # The reduction delays the pass value by tree_depth cycles, so the start flag
    # must be delayed by the same amount. A one-cycle slip here clears the
    # accumulator against the wrong pass, and it is silent.
    body = "\n".join(lines)
    delay = tree_depth if pipelined else 0
    body = body.replace(
        "start_d", "start_q" if delay == 0 else f"start_pipe[{delay - 1}]"
    )
    return body, accw, count, 2 + delay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--act-bits", type=int, default=4)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="register every level of the per-pass reduction, matching the "
        "parallel design; without it the comparison confounds mechanism "
        "with scheduling",
    )
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    weights = _weights(args.channels, args.k, args.w_bits, args.seed)

    # The tables must be exact before any area is read, primitive or not.
    prod_bits = args.w_bits + args.act_bits
    span = 1 << args.act_bits
    bad = 0
    slots = args.k // 2
    for row in weights:
        for slot in range(slots):
            w0, w1 = row[slot], row[slot + slots]
            for pair in range(0, prod_bits, 2):
                init = ws_init(w0, w1, args.act_bits, pair, pair + 1, prod_bits)
                for ws, weight in ((0, w0), (1, w1)):
                    for a in range(span):
                        index = ws * span + a
                        want = (weight * a) & ((1 << prod_bits) - 1)
                        got_low = (init >> index) & 1
                        if got_low != ((want >> pair) & 1):
                            bad += 1
                        if pair + 1 < prod_bits:
                            got_high = (init >> (32 + index)) & 1
                            if got_high != ((want >> (pair + 1)) & 1):
                                bad += 1
    if bad:
        raise SystemExit(f"Weight Select tables are wrong in {bad} places")
    print(f"Weight Select tables exact over all weights x {span} activations")

    name = f"lutmul_ws_k{args.k}_n{args.channels}"
    verilog, accw, prim, stages = folded_verilog(
        weights, args.act_bits, name, 2, pipelined=args.pipeline
    )
    directory = BUILD / "ws"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "design.v").write_text(verilog, encoding="utf-8", newline="\n")

    multiplies = args.k * args.channels
    print(f"part {args.part}, {args.target_ns} ns, out-of-context, fabric only")
    print(
        f"K={args.k} N={args.channels} W{args.w_bits}/uint{args.act_bits},"
        f" acc={accw} bits, {prim} LUT6_2 for {multiplies} multiplies"
        f" = {prim / multiplies:.2f} primitives per multiply"
    )
    print(f"{'pipelined' if args.pipeline else 'combinational'} reduction,"
          f" {stages} stages")

    started = time.time()
    rows: list[Row] = []
    try:
        measured = implement(
            verilog, name, directory / "pnr",
            part=args.part, target_ns=args.target_ns, clocked=True,
            out_of_context=True, max_dsp=0, stages=stages, timeout=args.timeout,
        )
        rows.append(Row(
            variant="LUTMUL-WS-fold2", k=args.k, n=args.channels, fold=2,
            primitives=prim, luts_per_multiply=round(measured.luts / multiplies, 2),
            cycles_per_result=2, luts=measured.luts, carry=measured.carry,
            muxf=measured.muxf, flip_flops=measured.flip_flops,
            fmax_mhz=measured.fmax_mhz, seconds=round(time.time() - started, 1),
        ))
    except VivadoError as exc:
        raise SystemExit(f"P&R failed: {exc}") from exc

    row = rows[0]
    print()
    print(f"{'variant':<18}{'LUT':>8}{'CARRY':>7}{'FF':>7}{'F_max':>8}"
          f"{'cyc':>5}{'LUT/mul':>9}")
    print("-" * 62)
    print(
        f"{row.variant:<18}{row.luts:>8,}{row.carry:>7,}{row.flip_flops:>7,}"
        f"{(row.fmax_mhz or float('nan')):>8.1f}{row.cycles_per_result:>5}"
        f"{row.luts_per_multiply:>9.2f}"
    )
    if row.fmax_mhz:
        per_result = row.cycles_per_result / row.fmax_mhz * 1000
        print(f"\n{per_result:.2f} ns per result, area x time"
              f" = {row.luts * per_result:,.0f} LUT-ns")
    if not args.keep:
        shutil.rmtree(directory / "pnr", ignore_errors=True)
    args.output.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
