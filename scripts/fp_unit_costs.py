"""Is a floating-point adder expensive enough to make a table pay?

``scripts/unit_costs.py`` measured the two numbers that decide everything in the
integer case: on this fabric a 13-bit adder and a 13-bit four-to-one multiplexer
both cost 13 LUTs. One LUT per bit, both of them. Because integer adders and
integer multiplexers are *both* linear in width, that ratio is width-independent,
which is why no integer precision -- W2, W4, W8, W16 -- moves us out of the
regime where the table barely pays.

Geens et al. (ISPASS'26) state the criterion this depends on: a table pays when
``a_add >> a_mux + a_inv``, and their large wins require FP16 activations. The
mechanism is that grouping trades *accumulate* adders for build adders and
read-out multiplexers, so when an adder is much dearer than a multiplexer the
optimal group grows and the saving grows with it. FIGLUT (HPCA'25) exploits
exactly this on ASIC with FP16 activations and sub-4-bit integer weights, which
is also the real deployment format for weight-only-quantized LLMs.

Nobody has measured that ratio on FPGA fabric, and it is the whole question. A
floating-point adder aligns, adds, normalizes and rounds, so it is superlinear
in width; a multiplexer over the same bits is still one LUT per bit. If the ratio
is large on fabric, an FP-activation datapath is worth building and our integer
results are a measurement of the unfavourable corner. If it is small, the
direction is closed and we have saved the effort.

This script measures only primitives. It does not build an FP datapath: our IR
seam is integer-only, so that is a substantial piece of work and worth doing only
if the ratio justifies it. The adder below is a plain behavioural half-precision
adder -- align, add, normalize, round-to-nearest-even -- written so synthesis
infers ordinary logic rather than a vendor IP block, because a black box would
tell us nothing about fabric cost.

Usage::

    uv run python -m scripts.fp_unit_costs
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.synth import synthesize_sv

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "fp-unit-costs"

FP16_ADD = r"""
// Half-precision adder: 1 sign, 5 exponent, 10 mantissa.
// Behavioural but structural in intent -- no vendor primitives, so the cost
// reported is what this fabric charges for align/add/normalise/round.
module fp16_add (input logic [15:0] a, input logic [15:0] b, output logic [15:0] y);
  logic        sa, sb;
  logic [4:0]  ea, eb;
  logic [10:0] ma, mb;            // mantissa with implicit leading one
  assign sa = a[15];
  assign sb = b[15];
  assign ea = a[14:10];
  assign eb = b[14:10];
  assign ma = (ea == 5'd0) ? {1'b0, a[9:0]} : {1'b1, a[9:0]};
  assign mb = (eb == 5'd0) ? {1'b0, b[9:0]} : {1'b1, b[9:0]};

  // Order by exponent so the smaller operand is the one shifted.
  logic        swap, sbig, ssml;
  logic [4:0]  ebig, esml;
  logic [10:0] mbig, msml;
  assign swap = (eb > ea) || ((eb == ea) && (mb > ma));
  assign ebig = swap ? eb : ea;
  assign esml = swap ? ea : eb;
  assign mbig = swap ? mb : ma;
  assign msml = swap ? ma : mb;
  assign sbig = swap ? sb : sa;
  assign ssml = swap ? sa : sb;

  // Align: one guard/round/sticky group, saturating the shift.
  logic [4:0]  diff;
  logic [13:0] wide_big, wide_sml, shifted;
  assign diff     = ebig - esml;
  assign wide_big = {mbig, 3'b000};
  assign wide_sml = {msml, 3'b000};
  assign shifted  = (diff >= 5'd14) ? 14'd0 : (wide_sml >> diff);

  // Add or subtract on like/unlike signs.
  logic [14:0] summed;
  assign summed = (sbig == ssml) ? ({1'b0, wide_big} + {1'b0, shifted})
                                 : ({1'b0, wide_big} - {1'b0, shifted});

  // Normalise: leading-zero count then shift. This is the part a multiplexer
  // never pays for, and the reason an FP adder is superlinear in width.
  logic [3:0]  lead;
  always_comb begin
    if      (summed[14]) lead = 4'd0;
    else if (summed[13]) lead = 4'd1;
    else if (summed[12]) lead = 4'd2;
    else if (summed[11]) lead = 4'd3;
    else if (summed[10]) lead = 4'd4;
    else if (summed[9])  lead = 4'd5;
    else if (summed[8])  lead = 4'd6;
    else if (summed[7])  lead = 4'd7;
    else if (summed[6])  lead = 4'd8;
    else if (summed[5])  lead = 4'd9;
    else if (summed[4])  lead = 4'd10;
    else if (summed[3])  lead = 4'd11;
    else if (summed[2])  lead = 4'd12;
    else if (summed[1])  lead = 4'd13;
    else                 lead = 4'd14;
  end

  logic [14:0] normal;
  logic [5:0]  exp_adj;
  assign normal  = summed[14] ? (summed >> 1) : (summed << lead);
  assign exp_adj = summed[14] ? ({1'b0, ebig} + 6'd1)
                              : ({1'b0, ebig} - {2'b00, lead});

  // Round to nearest even on the guard bits.
  logic        round_up;
  logic [11:0] rounded;
  assign round_up = normal[2] & (normal[1] | normal[0] | normal[3]);
  assign rounded  = {1'b0, normal[13:3]} + {11'b0, round_up};

  logic [5:0] exp_final;
  assign exp_final = rounded[11] ? (exp_adj + 6'd1) : exp_adj;
  assign y = (summed[13:0] == 14'd0) ? 16'd0
           : (exp_final[5] || exp_final[4:0] == 5'd31) ? {sbig, 5'd31, 10'd0}
           : {sbig, exp_final[4:0], rounded[11] ? rounded[10:1] : rounded[9:0]};
endmodule
"""

INT_ADD = r"""
module int16_add (input logic [15:0] a, input logic [15:0] b, output logic [15:0] y);
  assign y = a + b;
endmodule
"""

MUX16_4TO1 = r"""
// A four-to-one multiplexer over 16-bit data: the read-out primitive. Four data
// inputs plus two select lines is exactly the six a LUT6 holds, which is why the
// integer optimum sits at a group of two.
module mux16_4to1 (input logic [63:0] d, input logic [1:0] sel, output logic [15:0] y);
  always_comb begin
    case (sel)
      2'd0: y = d[15:0];
      2'd1: y = d[31:16];
      2'd2: y = d[47:32];
      default: y = d[63:48];
    endcase
  end
endmodule
"""

MUX16_8TO1 = r"""
module mux16_8to1 (input logic [127:0] d, input logic [2:0] sel, output logic [15:0] y);
  always_comb begin
    case (sel)
      3'd0: y = d[15:0];
      3'd1: y = d[31:16];
      3'd2: y = d[47:32];
      3'd3: y = d[63:48];
      3'd4: y = d[79:64];
      3'd5: y = d[95:80];
      3'd6: y = d[111:96];
      default: y = d[127:112];
    endcase
  end
endmodule
"""


@dataclass
class Row:
    primitive: str
    width: int
    luts: int
    carry: int
    muxf: int
    cells: int


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", default="xilinx-nodsp")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("int16 add", "int16_add", INT_ADD),
        ("mux16 4:1", "mux16_4to1", MUX16_4TO1),
        ("mux16 8:1", "mux16_8to1", MUX16_8TO1),
        ("fp16 add", "fp16_add", FP16_ADD),
    ]

    print(f"Yosys {args.flow}: what an FP adder costs against a multiplexer, 16-bit data")
    print(f"{'primitive':<14}{'LUT':>7}{'CARRY':>7}{'MUXF':>7}{'LUT/bit':>9}")
    print("-" * 44)

    rows: list[Row] = []
    for label, top, source in jobs:
        result = synthesize_sv(source, top, BUILD / top, flow=args.flow)
        row = Row(
            primitive=label, width=16, luts=result.luts, carry=result.carry,
            muxf=result.muxf, cells=result.total_cells,
        )
        rows.append(row)
        print(
            f"{label:<14}{row.luts:>7}{row.carry:>7}{row.muxf:>7}{row.luts / 16:>9.2f}",
            flush=True,
        )
        args.output.write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )

    by = {r.primitive: r for r in rows}
    mux = by.get("mux16 4:1")
    print()
    if mux and mux.luts:
        for name in ("int16 add", "fp16 add"):
            row = by.get(name)
            if row:
                print(f"  {name:<12} / mux16 4:1 = {row.luts / mux.luts:.2f}x")
    print()
    print("The integer ratio near 1.00x is why no integer precision helps: adders and")
    print("multiplexers are both one LUT per bit. A large FP ratio would mean the")
    print("grouping trade Geens et al. describe finally pays on this fabric, and an")
    print("FP-activation datapath is worth the work of leaving the integer seam.")
    print(f"{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
