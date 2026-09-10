"""How much does a table read actually cost? Four implementations, matched.

Two measurements taken hours apart in this project disagree by 15-30x about the
cost of "one table read":

    scripts/vq_decomposition.py     64 entries x 20b, 1 reader   500 LUT, 125 MUXF
    scripts/matcher_and_bram_probe  32 entries x 20b, 8 readers   128 LUT,   0 MUXF

The MUXF column says why. The first delivers the table on input ports, so
synthesis must build a multiplexer tree over data pins. The second declares a
memory with ``ram_style = "distributed"``, so the address decode lands on the
SLICEM F7/F8 muxes -- dedicated silicon that costs no LUT -- and the contents
live in LUT6 configuration memory.

That matters because the first number is the one this project published as "the
table read is 98% of area at N=312". If the read is really an order of magnitude
cheaper, the area decomposition that killed four directions is wrong.

The catch, and the reason this is a real question rather than a simple error: a
written memory can only hold a table that is *persistent*. Our subset-sum table
is transient -- rebuilt for every activation vector -- so it cannot use a write
port at all, which is the finding that ruled out BRAM. LUT-LLM's centroid-product
table *is* persistent. So the cheap read may be available to the method we are
competing against and not to ours.

This script measures all four implementations at matched depth, width and reader
count, with every variant registering its output so none gets a free pipeline
stage, and with each reader taking an independent address.

    mux_ports   contents arrive on input ports every cycle   (transient, honest)
    mux_regs    contents held in flip-flops, combinational read
    lutram      ram_style distributed, one write port        (persistent only)
    bram        ram_style block                              (persistent only)

Usage::

    uv run python -m scripts.read_residency
    uv run python -m scripts.read_residency --vivado
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.synth import synthesize_sv

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "read-residency"
ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    style: str
    depth: int
    width: int
    readers: int
    luts: int
    carry: int
    muxf: int
    bram: float
    fmax_mhz: float | None
    lut_per_reader: float
    lut_per_entry: float


def build_per_reader_sv(style: str, depth: int, width: int, readers: int, seed: int = 7) -> tuple[str, str]:
    """The Distributed Arithmetic geometry: one table per reader, ONE shared address.

    This is the geometry the two orientations differ by, and it is not the same
    measurement as :func:`build_sv`.

    In our weight-indexed orientation one table of activation subset sums is
    shared across all output channels, and each channel reads it at its own
    address derived from its own weight bits. That is ``build_sv``: one table,
    ``readers`` independent addresses.

    In the Distributed Arithmetic orientation the table holds subset sums of the
    *weights*, so every output channel needs its own table, and the address is
    the same ``g`` activation bits broadcast to all of them. That is this
    function: ``readers`` tables, one shared address.

    The point of the comparison is that a ``2**g``-entry table of ``w``-bit words
    addressed by ``g`` bits is ``w`` LUT6 when the contents are configuration --
    a LUT6 *is* a 64-entry one-bit memory -- but ``2**g / 4`` LUT6 per output bit
    when the contents are live data that must pass through a multiplexer.

    ``rom`` bakes the contents as constants, so it cannot be changed without
    re-synthesis. ``lutram`` writes them at runtime. If the two cost the same,
    mutability is free and weights need never enter the bitstream. Per-reader
    write data is distinct, otherwise identical contents under a shared address
    would let the tool merge all the memories into one and the measurement would
    collapse.
    """
    import random

    rng = random.Random(seed)
    abits = max(1, (depth - 1).bit_length())
    name = f"da_{style}_d{depth}_w{width}_n{readers}"
    lines = [
        f"module {name} (",
        "  input logic clk,",
    ]
    if style == "lutram":
        lines.append(f"  input logic [{abits - 1}:0] waddr,")
        lines.append(f"  input logic [{width * readers - 1}:0] wdata,")
        lines.append("  input logic we,")
    lines.append(f"  input logic [{abits - 1}:0] addr,")
    lines.append(f"  output logic [{width * readers - 1}:0] dout")
    lines.append(");")

    for r in range(readers):
        if style == "rom":
            # Constants, so the address decode is absorbed into the LUT function.
            # Values are random to stop logic minimisation from collapsing them.
            # Without the attribute Vivado infers a block RAM for a case-based
            # ROM and reports 0 LUT with 0.5 BRAM per table, which measures
            # nothing about LUT6 configuration storage. At 16,224 tables that
            # mapping would want 8,112 blocks against 365 on the part.
            lines.append(f'  (* rom_style = "distributed" *) logic [{width - 1}:0] q{r};')
        else:
            lines.append(f"  logic [{width - 1}:0] q{r};")
        if style == "rom":
            lines.append("  always_ff @(posedge clk) begin")
            lines.append(f"    case (addr)")
            for i in range(depth):
                lines.append(
                    f"      {abits}'d{i}: q{r} <= {width}'d{rng.randrange(1 << width)};"
                )
            lines.append(f"      default: q{r} <= {width}'d0;")
            lines.append("    endcase")
            lines.append("  end")
        else:
            lines.append(
                f'  (* ram_style = "distributed" *) logic [{width - 1}:0] mem{r} [{depth}];'
            )
            lines.append(
                f"  always_ff @(posedge clk) if (we) mem{r}[waddr] <= "
                f"wdata[{(r + 1) * width - 1}:{r * width}];"
            )
            lines.append(f"  always_ff @(posedge clk) q{r} <= mem{r}[addr];")
        lines.append(f"  assign dout[{(r + 1) * width - 1}:{r * width}] = q{r};")
    lines.append("endmodule")
    return "\n".join(lines), name


def build_sv(style: str, depth: int, width: int, readers: int) -> tuple[str, str]:
    """One module, ``readers`` independent reads of a ``depth`` x ``width`` table.

    Every style registers its output. Every reader gets its own address slice, so
    no style can win by sharing a decode across readers.
    """
    abits = max(1, (depth - 1).bit_length())
    name = f"read_{style}_d{depth}_w{width}_n{readers}"

    ports = [
        f"module {name} (",
        "  input logic clk,",
    ]
    if style == "mux_ports":
        ports.append(f"  input logic [{depth * width - 1}:0] tbl,")
    else:
        ports.append(f"  input logic [{abits - 1}:0] waddr,")
        ports.append(f"  input logic [{width - 1}:0] wdata,")
        ports.append("  input logic we,")
    ports.append(f"  input logic [{abits * readers - 1}:0] sel,")
    ports.append(f"  output logic [{width * readers - 1}:0] dout")
    ports.append(");")
    lines = ports

    if style == "mux_ports":
        # Contents arrive every cycle. Nothing can be stored, so the read has to
        # be a multiplexer over data pins. This is the only honest model for a
        # transient table.
        lines.append(f"  logic [{width - 1}:0] entry [{depth}];")
        for i in range(depth):
            lines.append(f"  assign entry[{i}] = tbl[{(i + 1) * width - 1}:{i * width}];")
        src = "entry"
    elif style == "mux_regs":
        # Contents held in flip-flops with a combinational read. Written so that
        # inference of a RAM primitive is not possible: the array is indexed by a
        # generate-time constant on write, so it is a register file, not a memory.
        lines.append(f"  logic [{width - 1}:0] entry [{depth}];")
        lines.append("  always_ff @(posedge clk) if (we) begin")
        for i in range(depth):
            lines.append(f"    if (waddr == {abits}'d{i}) entry[{i}] <= wdata;")
        lines.append("  end")
        src = "entry"
    else:
        hint = "distributed" if style == "lutram" else "block"
        lines.append(f'  (* ram_style = "{hint}" *) logic [{width - 1}:0] mem [{depth}];')
        lines.append("  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;")
        src = "mem"

    for r in range(readers):
        addr = f"sel[{(r + 1) * abits - 1}:{r * abits}]"
        lines.append(f"  logic [{width - 1}:0] q{r};")
        lines.append(f"  always_ff @(posedge clk) q{r} <= {src}[{addr}];")
        lines.append(f"  assign dout[{(r + 1) * width - 1}:{r * width}] = q{r};")
    lines.append("endmodule")
    return "\n".join(lines), name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--readers", type=int, nargs="+", default=[1, 8])
    parser.add_argument(
        "--styles",
        nargs="+",
        default=["mux_ports", "mux_regs", "lutram", "bram"],
    )
    parser.add_argument(
        "--geometry",
        choices=["shared", "per-reader"],
        default="shared",
        help="shared: one table, independent addresses (our weight-indexed orientation). "
        "per-reader: one table each, broadcast address (the DA orientation).",
    )
    parser.add_argument("--vivado", action="store_true", help="also P&R for BRAM and F_max")
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []

    print(f"Table read, matched at width={args.width}, independent addresses per reader")
    print(f"  {'style':<11}{'depth':>6}{'rdrs':>6}{'LUT':>9}{'MUXF':>7}{'BRAM':>6}"
          f"{'LUT/rdr':>9}{'LUT/entry':>11}{'F_max':>8}")
    print("  " + "-" * 73)

    for depth in args.depths:
        for readers in args.readers:
            for style in args.styles:
                if args.geometry == "per-reader":
                    source, top = build_per_reader_sv(style, depth, args.width, readers)
                else:
                    source, top = build_sv(style, depth, args.width, readers)
                (BUILD / f"{top}.sv").write_text(source, encoding="utf-8")
                bram = 0.0
                fmax = None
                try:
                    if args.vivado:
                        from lutc.vivado import implement

                        m = implement(
                            source,
                            top,
                            BUILD / top,
                            part=args.part,
                            target_ns=4.0,
                            clocked=True,
                            out_of_context=True,
                            max_dsp=0,
                            stages=1,
                            timeout=2400,
                        )
                        luts, carry, muxf = m.luts, m.carry, m.muxf
                        bram, fmax = m.bram, m.fmax_mhz
                    else:
                        m = synthesize_sv(source, top, BUILD / top, flow="xilinx-nodsp")
                        luts, carry, muxf = m.luts, m.carry, m.muxf
                except Exception as exc:  # noqa: BLE001
                    print(f"  {style:<11}{depth:>6}{readers:>6}  FAILED: {str(exc)[:38]}",
                          flush=True)
                    continue
                row = Row(
                    style=style,
                    depth=depth,
                    width=args.width,
                    readers=readers,
                    luts=luts,
                    carry=carry,
                    muxf=muxf,
                    bram=bram,
                    fmax_mhz=fmax,
                    lut_per_reader=round(luts / readers, 2),
                    lut_per_entry=round(luts / (readers * depth), 3),
                )
                rows.append(row)
                nan = float("nan")
                print(
                    f"  {style:<11}{depth:>6}{readers:>6}{row.luts:>9,}{row.muxf:>7,}"
                    f"{row.bram:>6.1f}{row.lut_per_reader:>9.1f}{row.lut_per_entry:>11.3f}"
                    f"{(row.fmax_mhz or nan):>8.1f}",
                    flush=True,
                )
                args.output.write_text(
                    json.dumps({"part": args.part, "rows": [asdict(r) for r in rows]}, indent=2),
                    encoding="utf-8",
                )

    print()
    by = {(r.style, r.depth, r.readers): r for r in rows}
    for depth in args.depths:
        for readers in args.readers:
            mux = by.get(("mux_ports", depth, readers))
            reg = by.get(("mux_regs", depth, readers))
            ram = by.get(("lutram", depth, readers))
            if not (mux and ram):
                continue
            print(f"  depth {depth}, {readers} reader(s):")
            print(f"    lutram vs port-delivered mux : {mux.luts / max(ram.luts, 1):.1f}x cheaper")
            if reg:
                print(f"    lutram vs register file     : {reg.luts / max(ram.luts, 1):.1f}x cheaper")
    print()
    print("  A large ratio means the published 8.2 LUT/entry read cost measured a")
    print("  multiplexer tree, and is only the right cost for a TRANSIENT table.")
    print("  A persistent table -- LUT-LLM's centroid products, not our subset sums --")
    print("  gets the cheap read, so the discount favours the method we compete with.")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
