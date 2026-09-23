# Vivado synthesis: generated DSP chain vs the hand-written one

Vivado 2025.2 (`/opt/xilinx/2025.2`, found by hand: the repo's `find_vivado` only
looks in `/opt/Xilinx`), out-of-context synthesis, place and route, 4.0 ns clock
constraint. `flow.tcl` is the whole flow; `split_export.py` splits CIRCT's export.

**Part: `xcku5p-ffvb676-2-e` (Kintex UltraScale+), a PROXY.** The project targets the
ZCU102's XCZU9EG, but the Zynq UltraScale+ family is not installed here. The fabric
(LUT6, CARRY8, DSP48E2) is the same and the speed grade (-2) matches the ZCU102's,
so LUT/FF/DSP counts should carry over; timing is indicative only.

## The fair comparison: the SAME K=26 dot product, built two ways

Both are `sum_{k<26} a[k]*b[k]` on i32, one reused multiplier, and both went through
the same CIRCT pipeline (Calyx -> FSM -> hw -> SystemVerilog) and the same Vivado flow.

- **hand**: `../calyx/dot26_dsp_chain.mlir`, hand-written Calyx. Operands are
  streamed in on two ports, one loop over k.
- **generated**: `dot_gen.mlir`, an `fpga.matmul` of `1x26 * 26x1` (i32, `impl = dsp`)
  converted by `convert-fpga-to-calyx`. Operands come from external memories, with
  three loops (i, j, k; i and j run once).

| | LUT | Registers | DSP48E2 | BRAM | worst setup slack @ 4 ns | critical path |
|---|---:|---:|---:|---:|---:|---|
| hand | 64 | 72 | 3 | 0 | 2.442 ns | DSP output -> accumulator, 5 levels |
| generated | 77 | 123 | 3 | 0 | 2.425 ns | the same |

- **DSPs are identical (3).** Vivado maps the 32x32 multiply to 3 DSP48E2 in both.
- **Timing is the same**: the critical path is the DSP output into the accumulator adder
  in both (setup-limited period about 1.56 vs 1.58 ns, roughly 640 MHz, from the
  4 ns run's slack; the clock pulse-width slack was 1.725 ns in all three designs, so
  it does not limit at this clock).
- **Generated costs +13 LUTs (+20%) and +51 registers (+71%).** Visible causes in the
  Verilog and Vivado's log: its state machine has 22 states against 9 (Vivado re-encodes
  both one-hot), 12 state-machine output registers against 5, 3 loop-condition registers
  against 1, two more 1-bit counters, and more `done` flags. These do not add up to all
  51 registers; the rest was not traced.

That gap is what the *interface* costs, not a weaker datapath: the generated component
also drives memory addresses and runs the i and j loops, which the hand version does
not have.

## The file you asked about: `../verilog/matmul_dsp.sv`

`matmul_dsp_i8` (4x5 * 5x6, i8 operands, i32 result), same flow: **142 LUTs, 137
registers, 0 DSPs**, worst slack 2.811 ns. It is a different function and size, so it
is not comparable with the two above.

**It uses no DSP even though its `impl` is `dsp`.** Its multiplier is 32 bits wide but
takes sign-extended 8-bit operands. Vivado's operator statistics list a `32x32`
multiplier (absorbed into a DSP) for both K=26 designs and no multiplier at all for
this one, so it implemented the narrow multiply in logic. `impl = dsp` is a request
that Vivado does not have to honour; the log does not say why, and the sign extension
is the likely reason.

`q_projection_dsp` (f32) was NOT synthesized: it instantiates `std_mulFN` / `std_addFN`,
whose Verilog (Calyx's `mulFN.sv` / `addFN.sv` and the HardFloat library) is not in
this repo.

## Caveats

- Numbers come from one run each; synthesis and placement are deterministic for the
  same inputs, but nothing was varied (clock target, directives, part).
- The clock constraint is applied out of context, so port timing and I/O are not
  part of the result.
- Nothing was simulated: these are area and timing figures, not a functional check.

Reports: `hand/`, `generated/`, `i8_from_examples_file/` (`util_route.rpt`,
`timing.rpt`, `path.rpt`). Regenerate:

```bash
vivado -mode batch -source flow.tcl -tclargs <file.sv> <top> 4.0 <outdir>
```
