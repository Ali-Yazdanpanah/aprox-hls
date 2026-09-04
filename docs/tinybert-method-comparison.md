# TinyBERT operator comparison: reproducible methods

**Measured 3 September 2026.** Target: `xc7a200tfbg676-2`, out-of-context
Vivado 2019.1 implementation, 4 ns target, and `-max_dsp 0`. All ratios below
use post-place-and-route results unless explicitly marked as HLS estimates.

This is an initial compiler-baseline comparison, not yet a complete TinyBERT
benchmark. It separates three cases that cannot honestly be merged: a signed
low-bit contraction tile, an A8 runtime-weight tile, and a composed streamed
FFN block.

## Methods and attribution

| Label | What was implemented | Attribution boundary |
|---|---|---|
| `lutc-arith` | LUTC's exact arithmetic lowering | This project |
| `lutc-table` | LUTC's exact shared-table lowering | This project |
| `lutmul-style` | Constant multiply bits packed into Xilinx `LUT6_2`, followed by a pipelined adder tree | Reproduction of LUTMUL's core mechanism, not its complete system |
| `tuned-vivado-hls` | Fully unrolled, II=1, completely partitioned C++ passed directly to Vivado HLS | ScaleHLS-style schedule; **the upstream ScaleHLS compiler was not run** |

Allo is not included in the numeric table yet. Allo is a composition and
scheduling system; a meaningful comparison requires expressing the composed
FFN with memories and streams, not renaming a Vivado-HLS kernel as Allo.

## Experiment 1: signed W4/A4 contraction tile

Shape: `K=16`, `N=8`. This is a reusable contraction tile for TinyBERT's
`K=312` projections, not a complete layer. All four rows compute signed A4 by
signed W4 dot products. Every design is throughput-pipelined; latency differs.

| Method | LUT | FF | CARRY | Fmax (MHz) | LUT/Fmax (lower is better) |
|---|---:|---:|---:|---:|---:|
| `lutc-arith` | **833** | 148 | 259 | 148.7 | 5.60 |
| `lutc-table`, g=2 | 876 | 152 | **125** | 121.2 | 7.23 |
| `lutmul-style` | 1,402 | 1,443 | 368 | 263.2 | 5.33 |
| `tuned-vivado-hls` | 897 | 1,121 | 210 | **277.8** | **3.23** |

The tuned HLS design is the best area-throughput point in this small,
constant-weight A4 case. LUTC arithmetic uses the fewest LUTs, but its shallow
two-stage implementation is much slower. LUTC's shared-table lowering is not
competitive here. LUTMUL-style packing reaches high frequency but pays 1.56x
the LUTs of tuned HLS.

The earlier unsigned-A4 files are retained as a paper-faithful LUTMUL case, but
they are not used in this like-for-like signed comparison.

Sources:

- `measurements/lutmul-vs-tuned-hls--signed-a4-k16-n8.json`
- `measurements/lutnn-i4--k16-n8-g2.json`

## Experiment 2: streamed W4/A8 contraction tile

Shape: `K=26`, `N=8`, used as one chunk of TinyBERT's `K=312` projections.
Weights are runtime inputs in every row. The tuned HLS row and LUTC rows compute
the same signed integer matvec and are all forced to fabric.

| Method | LUT | FF | Fmax (MHz) | LUT/Fmax (lower is better) |
|---|---:|---:|---:|---:|
| `lutc-arith` | 12,773 | 328 | 77.8 | 164.2 |
| **`lutc-table`, g=2** | **5,972** | **328** | 89.3 | **66.9** |
| `tuned-vivado-hls` | 16,025 | 7,576 | **157.5** | 101.8 |

The tuned HLS pipeline is 1.76x faster than LUTC's table tile, but uses 2.68x
as many LUTs and 23x as many FFs. On LUT/Fmax, the table lowering is 1.52x
better than tuned HLS and 2.45x better than LUTC arithmetic. This is the
strongest current third-party-baseline result for the compiler paper.

Source:

- `measurements/hls-runtime--k26-n8-w4.json`
- `measurements/weight-residency--k26-w4.json`

## Experiment 3: composed streamed TinyBERT FFN tile

Shape: `312/26 -> 16/4 -> 8`, W4/A8, with saturating requantization and tabulated
GELU between the two projections. Both versions run for 16 cycles.

| Method | LUT | FF | CARRY | Fmax (MHz) | ns/vector | Area x time advantage |
|---|---:|---:|---:|---:|---:|---:|
| `lutc-arith` | 28,101 | 429 | 6,928 | 78.5 | 203.9 | 1.00x |
| **`lutc-table`** | **13,837** | 429 | **2,621** | **80.8** | **198.0** | **2.09x** |

The table advantage survives composition, but drops from the bare-kernel
2.45--2.70x range because GELU, requantization, registers, and control are common
overhead. This is still a streamed port model: BRAM banks and their delivery
network are not implemented yet.

Source: `measurements/ffn-streaming-tile--k312-h16.json`.

## TinyBERT-depth HLS attempt

A fully unrolled runtime-weight HLS kernel at `K=312`, `N=4`, W4/A8 initially
failed because Vivado HLS 2019.1 cannot instantiate 2,496- and 4,992-bit
`ap_uint` values. The generator now splits those logical buses into <=512-bit
arguments without changing the function.

After the fix, HLS synthesis completed with these estimates:

- latency 10 cycles, initiation interval 1;
- 32,080 LUT, 30,844 FF, and 736 DSP before the fabric-only post-route policy;
- 3.630 ns estimated clock;
- estimated maximum control fanout 30,844.

The fabric-only Vivado implementation was manually stopped after remaining
CPU-active for roughly half an hour, so no post-route row is claimed. The
measurement JSON explicitly records the synthesis-only status and null
post-route result. The next fair experiment is a tiled HLS schedule rather than
unlimited full unrolling.

## Compiler conclusions so far

1. No implementation wins everywhere. Tuned HLS wins the small baked A4 tile;
   LUTC's table lowering wins the streamed A8 tile and composed FFN.
2. Activation precision and weight residency must be compiler inputs.
3. Pipeline depth must be selected jointly with arithmetic representation;
   comparing a shallow LUTC tree with a deeply pipelined HLS tree using area or
   frequency alone is misleading.
4. A scalable compiler must reject or retile schedules whose unrolled port,
   fanout, or implementation cost exceeds the target.
5. Actual ScaleHLS and Allo runs remain required before claiming comparisons
   against those systems.

## Next implementation

Build one common TinyBERT schedule with `K` chunking, output tiling, BRAM-backed
weights, and the same initiation interval, then plug in three compute bodies:

1. tuned arithmetic HLS;
2. LUTC arithmetic;
3. LUTC shared table.

Express the same composed schedule in Allo if its current toolchain supports the
target and external RTL modules. Run upstream ScaleHLS separately and preserve
its generated schedule as a distinct baseline.
