# Synthesis: our DSP chain (generated and hand-written) vs Vitis HLS

Tools, both from `/opt/xilinx/2025.2` (found by hand: the repo's `find_vivado` only
looks in `/opt/Xilinx`): **Vivado 2025.2** synthesizes, places and routes every design
(out-of-context, 4.0 ns clock constraint; `flow.tcl`, and `hls/flow2.tcl` for a directory
of Verilog files); **Vitis HLS 2025.2** (`v++ -c --mode hls`) compiles the C++ version
of the dot product to RTL, which then goes through the SAME Vivado flow. So all
resource and timing numbers below are Vivado's, for RTL from three different sources.
`split_export.py` splits CIRCT's export.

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
| hand | 65 | 72 | 3 | 0 | 2.441 ns | DSP output -> accumulator, 5 levels |
| generated | 77 | 123 | 3 | 0 | 2.490 ns | the same |

These are after the `group_done` fix in "Removing the go/done overhead" below;
the numbers before it were 64/72 and 77/123 with slightly different slack (2.442,
2.425 ns) -- the fix does not change area or the critical path, only latency.

- **DSPs are identical (3).** Vivado maps the 32x32 multiply to 3 DSP48E2 in both.
- **Timing is the same**: the critical path is the DSP output into the accumulator adder
  in both (setup-limited period about 1.56 vs 1.58 ns, roughly 640 MHz, from the
  4 ns run's slack; the clock pulse-width slack was 1.725 ns in all three designs, so
  it does not limit at this clock).
- **Generated costs +12 LUTs (+18%) and +51 registers (+71%).** Visible causes in the
  Verilog and Vivado's log: its state machine has 22 states against 9 (Vivado re-encodes
  both one-hot), 12 state-machine output registers against 5, 3 loop-condition registers
  against 1, two more 1-bit counters, and more `done` flags. These do not add up to all
  51 registers; the rest was not traced.

That gap is what the *interface* costs, not a weaker datapath: the generated component
also drives memory addresses and runs the i and j loops, which the hand version does
not have.

## Against Vitis HLS

`hls/dot26.cpp` is the same dot product in C++ (`lhs[26]`, `rhs[26]`, `int *result`);
the array arguments become memory ports (`lhs_address0`, `lhs_ce0`, `lhs_q0`), like
our external memories. Two variants, because HLS's default architecture is not ours:

- **pipelined**: Vitis HLS's default. It auto-pipelines the loop at II=1.
- **not pipelined**: `#pragma HLS PIPELINE off` (`dot26_off.cpp`), a sequential loop,
  the closer counterpart to our multiply / add / increment steps.

Same Vivado flow, same part and clock as above:

| | LUT | Registers | DSP48E2 | worst setup slack @ 4 ns | critical path | latency, K=26 (measured) |
|---|---:|---:|---:|---:|---|---:|
| ours, hand-written Calyx | 65 | 72 | 3 | 2.441 ns | DSP out -> accumulator, 1.51 ns | 214 cycles |
| ours, generated | 77 | 123 | 3 | 2.490 ns | the same, 1.46 ns | 238 cycles |
| Vitis HLS, pipelined (II=1) | 95 | 95 | 3 | 2.946 ns | DSP out -> product register, 1.00 ns | 28 cycles |
| Vitis HLS, not pipelined | 56 | 91 | 3 | 2.967 ns | DSP out -> product register, 0.98 ns | 105 cycles |

- **All four use 3 DSPs**: the multiply maps to the same 3 DSP48E2 blocks whoever wrote it.
- **Area is close, and ours is not worse than HLS.** The hand-written chain (64 LUT,
  72 FF) sits between the two HLS variants on LUTs and below both on registers. The
  generated one (77 LUT, 123 FF) has the most registers, the cost of its extra loops
  and larger state machine noted above.
- **HLS closes timing more easily** (about 0.45-0.5 ns more slack, with a shorter
  critical path): it registers the multiplier's product and adds it in the next stage,
  whereas ours feeds the DSP output straight into a 32-bit adder (3 carry stages) in the
  same cycle. Registering the product, as our f32 path already does, would be the
  equivalent change for the integer path; it was not tried.
- **Latency is measured by simulation, and is after the fix below (next section).**

HLS's own resource estimates (pipelined 195 LUT / 309 FF, not pipelined 161 / 239) are
much higher than what Vivado reports after place and route (95 / 56 LUT); use the
Vivado numbers, which are the ones in the table.

The RTL Vitis HLS generated is in `hls/*/verilog/`. Its interface is not identical to
ours (`ap_start` / `ap_done` handshake, and the result on a valid-qualified port).

## Latency in nanoseconds

Cycles are AFTER the `group_done` fix described below, and are MEASURED by simulation, from the first clock edge with `go` (ours) or
`ap_start` (HLS) high to the first edge that sees `done` high. Every simulation also
checks the result: all four compute the expected 10647.

- **HLS: Vitis C/RTL co-simulation** (`vitis-run --mode hls --cosim`, with `hls/tb.cpp`;
  the simulator underneath is xsim). It reports 28 and 105 cycles (`hls/*/hls_cosim.rpt`),
  against HLS's schedule estimates of 30 and 105.
- **Ours: xsim directly.** Vitis has no flow for hand-written or CIRCT-generated RTL, so
  these run in xsim (the simulator Vitis's co-simulation uses) with `sim/tb_hand.sv` and
  `sim/tb_generated.sv`. As a check that this counts the same way, `sim/tb_hls.sv`
  reproduces Vitis's 28 and 105 exactly on the HLS RTL.

Nanoseconds are cycles times a clock period, and the period is a choice, so two are given:

| | cycles | ns at the 4.0 ns constraint | est. achievable period | ns at that period |
|---|---:|---:|---:|---:|
| ours, hand-written | 214 | 856 | 1.559 ns | 334 |
| ours, generated | 238 | 952 | 1.510 ns | 359 |
| Vitis HLS, pipelined | 28 | 112 | 1.054 ns | 30 |
| Vitis HLS, not pipelined | 105 | 420 | 1.033 ns | 109 |

- The 4.0 ns column uses the clock all four were implemented with, and is what Vitis HLS
  itself reports (0.42 us for the un-pipelined design).
- "Est. achievable period" is 4.0 ns minus each design's worst setup slack from the Vivado
  run. It is EXTRAPOLATED from the 4 ns implementation, which was not re-run at a
  tighter clock, so it is optimistic; it ranks the designs but is not a closed-timing result.
- **Ours now takes about 8-8.2 cycles per loop iteration** (214/26, 238/26; see the fix
  below for what it was before and why), against 1 for pipelined HLS and about 4 for
  un-pipelined HLS. This is still the large gap: about 7.6x to 12x slower than pipelined
  HLS in ns (856-952 vs 112 at 4 ns; 334-359 vs 30 at the estimated periods), even where
  the area is comparable.
- The generated design is 24 cycles (11%) slower than the hand-written one, the SAME gap
  as before the fix (264-240=24, 238-214=24): it is not something the fix touches. The
  likely causes are the extra i and j loops around it and the write-out step that waits
  for the result memory's acknowledge; that split was not measured.

## Removing the go/done overhead: one real fix, and a dead end

The 9 cycles/iteration above came from tracing the FSM's state register in simulation
(`sim/debug_state_trace.sv`, against the pre-fix hand-written design) cycle by cycle: `while_header(1) + while_entry(1) +
MultiplyAccumulate(3) + IncrementIdx(2) + CheckIdx(2) = 9`. Compare Vitis HLS's
non-pipelined design, read directly from its RTL's next-state logic: a straight 4-state
chain, `state2 -> state3 -> state4 -> state5 -> state2`, ONE cycle each, no state ever
waits on a `done` signal -- a schedule fixed at compile time, not a handshake.

**What was tried and does not work here: Calyx's OWN static scheduling
(`calyx.static_group latency<N>`, `calyx.static_repeat`, `calyx.cycle`) is
exactly this mechanism, built into the dialect.** But it is a dead end in this CIRCT
build: `--lower-calyx-to-fsm`, `--materialize-calyx-to-fsm` and `--lower-calyx-to-hw`
have no handling for any of those ops anywhere in their source. They are consumed only
by the dialect's own verifier and by `--export-calyx` (native `.futil` text for the
Rust Calyx compiler, not installed here). A hand-written static version would parse but
could not reach hw in this environment.

**What IS a real fix: `MultiplyAccumulate`'s `group_done` was wired to `acc.done`
(itself a register of `acc.write_en`, which is already `mult.done`) instead of to
`mult.done` directly** -- an unnecessary extra register hop, not a necessary part of the
design. `acc.write_en` and the new `group_done` now both fire on `mult.done`'s edge, so
`acc` still captures correctly (verified: the four K=26 designs' simulations, ALL of
which now use this fix, still compute 10647). This cut `MultiplyAccumulate` from 3
cycles to 2 (confirmed by re-tracing the state register: `..., MultiplyAccumulate(2),
IncrementIdx(2), CheckIdx(2)` -- 8 cycles/iteration, not 9), for 240->214 (hand) and
264->238 (generated) cycles, with no change to area or the critical path. The same fix
was applied to the f32 path's `add_acc` group. `IncrementIdx` and `CheckIdx` were NOT
similarly fixable: each already uses the earliest `done` in its own single-register
chain, so their 2-cycle cost is the minimum a `go`/`done` handshake can cost for one
register write, not a mistake to remove.

**What would close the rest of the gap:** bypassing Calyx's automatic FSM
materialization for this loop entirely, in favor of a hand-built `fsm.machine` (CIRCT's
`fsm` dialect, already proven to lower to hw/SV via `--convert-fsm-to-sv` here -- it is
what our own f32 design's controller already is, just auto-generated) with fixed,
unconditional state transitions like HLS's, instead of transitions gated on a `done`
wire. This was not attempted: it is a bigger change than fixing a wiring mistake, and is
not part of this comparison.

**Assumptions in OUR testbenches.** The hand-written design's operands are streamed
(`a = A[step]`, combinational). The generated design's memories are read
combinationally (the contract in `lib/Conversion/FPGAToCalyx/Lowerings/Matmul.cpp`), and a write to `result` is
acknowledged one cycle later (`result_done`). A memory with a different read or write
latency would change the generated design's cycle count. The HLS testbench models
one-cycle-read RAM, as HLS expects.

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

- Vitis HLS ran with default settings apart from the pipeline pragma; no other directive
  (unrolling, DSP binding, interface changes) was tried.
- Numbers come from one run each; synthesis and placement are deterministic for the
  same inputs, but nothing was varied (clock target, directives, part).
- The clock constraint is applied out of context, so port timing and I/O are not
  part of the result.
- The four K=26 designs were simulated (results checked); the `matmul_dsp_i8` and f32
  designs of the examples files were not.

Reports: `hand/`, `generated/`, `i8_from_examples_file/`, `hls/pipelined/`,
`hls/not_pipelined/` (`util_route.rpt`, `timing.rpt`, `path.rpt`; the HLS ones also
`hls_csynth.rpt`). Regenerate:

```bash
vivado -mode batch -source flow.tcl -tclargs <file.sv> <top> 4.0 <outdir>
```

The HLS flow (from `hls/`):

```bash
v++ -c --mode hls --config default.cfg --work_dir w_default   # or off.cfg for the un-pipelined one
vivado -mode batch -source flow2.tcl -tclargs w_default/hls/syn/verilog dot26 4.0 ap_clk <outdir>
```
