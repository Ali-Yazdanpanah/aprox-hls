# TinyBERT seam findings

## Scope and pinned environment

This note records the seam checks performed while extending the TinyBERT
planning path. The result is specific to the repository's exact dependency pins:

- `xdsl==0.69.0`
- `pycde==0.11.0`
- CIRCT `cc5404666`, bundled inside the pinned pycde wheel

Here, "verified" means more than "the parser accepted the text." An operation must
survive the complete xDSL print -> CIRCT parse -> required lowering -> Verilog
export path, with the exported Verilog matching the control path that did not
take the xDSL print/parse detour. That is the contract represented by
`lutc.verilog.VERIFIED_OPS`.

## New combinational seam evidence

The additional arithmetic operations needed by the TinyBERT work pass the full
round-trip/export check through the pinned pycde CIRCT:

| Operation | CIRCT parses xDSL output | `lower-seq-to-sv` + export | Verdict |
| --- | --- | --- | --- |
| `comb.sub` | pass | pass | verified |
| `comb.shru` | pass | pass | verified |
| `comb.shrs` | pass | pass | verified |

These operations are therefore valid members of `VERIFIED_OPS`. In particular,
the signed and unsigned right shifts were tested separately; support for one is
not evidence for the other.

## `seq.firmem` is not exportable in this toolchain

`seq.firmem` crosses only the first part of the seam:

1. The pinned CIRCT parser accepts a module containing `seq.firmem`.
2. The repository's export pipeline,
   `builtin.module(lower-seq-to-sv)`, leaves the memory operation unlowered.
3. Calling Verilog export directly with the remaining `seq.firmem` is not a
   supported fallback: it crashes instead of producing RTL.
4. The expected `lower-firmem` pass is not registered in the CIRCT shipped in
   `pycde==0.11.0`, so it cannot be inserted into the current Python pipeline.

Parsing alone is not the seam gate. Consequently, `seq.firmem` **must not be
added to `lutc.verilog.VERIFIED_OPS`** for this dependency set. Doing so would
claim an end-to-end export property that the pinned wheel does not provide.

## Current memory boundary

Memory remains outside the verified MLIR-to-SystemVerilog seam. It is modeled
behind a board-neutral external interface: capacity, traffic, buffering, and
scheduling can be reasoned about without encoding a vendor memory primitive in
the compiler IR. The generated hardware remains a registered tile kernel with
flat operand/result ports. A board wrapper is responsible for connecting those
ports to inferred BRAM, external DDR, DMA, and control.

This distinction is intentional:

- the analytical BRAM count is a planning lower bound, not evidence that the
  generated tile contains inferred BRAM;
- registered tile ports keep the compute kernel synthesizable and testable
  through the already-verified `hw`/`comb`/`seq.compreg` seam;
- board-specific storage and transport do not contaminate the board-neutral
  compiler core.

## Safe next options

Any move to represent memory inside the seam should use one of these explicit
routes:

1. **Upgrade and pin a compatible CIRCT distribution.** Select a pycde/CIRCT
   combination that registers a working `seq.firmem` lowering, pin it exactly,
   and rerun the complete per-operation round-trip and export probes before
   changing `VERIFIED_OPS`.
2. **Use an external generated wrapper.** Keep the registered compute tile
   unchanged and generate or maintain a SystemVerilog wrapper whose ordinary
   memory-array coding style is inferred by the FPGA tool. This contains the
   toolchain-specific memory implementation outside the xDSL/CIRCT seam.
3. **Add memory definitions upstream in xDSL.** Contribute the required memory
   operation definitions and assembly support upstream, then pair them with a
   CIRCT version that can lower and export the resulting operation. An xDSL
   definition fixes representation only; it does not by itself fix the missing
   CIRCT lowering.

### Exact BRAM-inference acceptance gate

A memory path may be described as "BRAM-backed" only when all of the following
hold for a representative generated wrapper:

1. simulation proves read/write behavior, latency, and reset/enable semantics
   against the software memory model;
2. Vivado synthesis and implementation complete for the explicit ZCU102 part
   `xczu9eg-ffvb1156-2-e`; and
3. the implemented utilization report contains at least one physical block-RAM
   primitive (`RAMB18E2` or `RAMB36E2`) attributable to the wrapper's memory,
   rather than implementing that storage entirely as flip-flops or distributed
   LUT RAM.

Until all three checks pass, BRAM usage remains an estimate and no memory
operation qualifies for `VERIFIED_OPS`.

## ZCU102 target and official resources

The TinyBERT planning default is the ZCU102's
`xczu9eg-ffvb1156-2-e` device. Design-space exploration can override the resource
envelope with `enumerate_design_space(..., target=Target(...))`, while individual
LUT, DSP, and BRAM budgets can further tighten or override that target.
Post-route measurement can likewise override the device with
`implement(..., part=...)`; claims for this effort must pass the explicit ZCU102
part above so results are not accidentally taken from the former Artix-7
reference.

The repository's ZCU102 envelope is 274,080 LUTs, 548,160 flip-flops, 912
36-Kbit BRAM blocks, 2,520 DSP slices, and **zero UltraRAM blocks**. XCZU9EG has
no UltraRAM; UltraRAM counts from neighboring Zynq UltraScale+ devices must not
be applied to ZCU102.

Official AMD references:

- [ZCU102 Evaluation Board User Guide (UG1182)](https://docs.amd.com/v/u/en-US/ug1182-zcu102-eval-bd)
  identifies the board and its XCZU9EG-2FFVB1156 device.
- [Zynq UltraScale+ MPSoC Data Sheet: Overview (DS891)](https://docs.amd.com/v/u/en-US/ds891-zynq-ultrascale-plus-overview)
  is the authoritative device-resource table, including the XCZU9EG BRAM, DSP,
  logic, and zero-UltraRAM counts.
