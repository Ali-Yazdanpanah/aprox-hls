# Centroid specialization feasibility study

## Result of the minimal hypothesis test

The first codebook supports the hypothesis for the declared static INT8
encoder. Both circuits agree on all 65,536 input pairs.

- Balanced distance search uses 2,620 LUTs, zero BRAM, and a routed period of
  21.082 ns.
- The specialized decision graph uses 843 LUTs, zero BRAM, and a routed period
  of 4.828 ns.

This is 67.8% fewer LUTs and a 4.37x reduction in the timing-derived period,
at the same one-interval latency and initiation interval. The LUT-times-period
product improves by 13.57x for this microkernel. Neither design meets the 4 ns
target. These are out-of-context routed estimates, not measured board speeds.

The result justifies investigating specialization further. It does not show
an end-to-end transformer speedup, a win over the official LUT-LLM pipeline,
or a novel contribution by itself. A pipelined arithmetic search may change
the tradeoff substantially, and the compiled graph is currently immutable.

The larger batch had finished before the request to narrow the test arrived.
Its results are retained as supporting observations, not a requirement for
rerunning the minimal test. No further synthesis was launched after that request.
The other two index encoders use 919 and 950 LUTs versus 2,578 and 2,595 for
search, with periods of 4.961 and 4.841 ns versus 20.491 and 20.411 ns. The
direct-ROM reference uses six LUTs and twelve BRAM tiles at 2.949 ns for each
codebook, demonstrating a different resource tradeoff rather than free area.

Fusion is not an area win in the tested form. The first codebook's fused graph
uses 3,256 LUTs and zero BRAM at 6.620 ns, versus search followed by a row lookup
at 2,619 LUTs and 1.5 BRAM tiles at 21.484 ns. All 64 output rows are distinct.
The direct 128-bit output ROM uses 200 BRAM tiles and 100 LUTs at 2.949 ns.
That expansion is why a faster raw lookup does not establish a scalable design.

All twelve completed hardware variants passed exhaustive simulation, totaling
786,432 input/variant checks. The 18 focused pytest tests passed as well.

Raw routed results are in
[encoder results](measurements/centroid-specialization.json) and
[fused probe results](measurements/centroid-specialization-fused.json).
The default rerun now selects only codebook zero, index output, and the search
and DAG variants. It writes a separate `centroid-specialization-minimal.json`
so it does not overwrite the completed sweep.

## Research question

Can an exact compiler transformation reduce the cost of a finite-domain
nearest-centroid encoder, optionally fused with its product-row lookup?

The proposed transformation specializes a fixed codebook into a reduced
decision graph. It preserves an explicitly defined integer function. This is
an experimental hardware lowering, not a reproduction of the LUT-LLM system
or a demonstrated new research contribution.

## Semantic contract

Inputs are pairs of signed INT8 values. Centroids are signed INT8 pairs.
Distance is the maximum of the two absolute coordinate differences. The
lowest centroid index wins equal-distance ties, including duplicate centroids.
The input word packs x in the low eight bits and y in the high eight bits,
using two's-complement bit patterns. Every one of the 65,536 pairs is defined.

The index output uses six bits for the 64-centroid fixtures. The optional
fused output contains sixteen signed INT8 centroid-product entries packed
into 128 bits, with entry zero in the least significant byte. Fusion preserves
the integer row table supplied to the experiment, including its quantization.

There is no calibration-only don't-care region and no approximate decision
tree. Exhaustive agreement covers the entire declared input domain.

## Codebook provenance

`scripts/centroid_specialization.py --prepare` uses the pinned cached
`Vishnou/TinyBERT_SST2` checkpoint and the first 64 training sentences from the
pinned SST-2 dataset. Sequence length is capped at 64 and padding is excluded.
It captures the first activation pair at three projection inputs

- Layer 0 query
- Layer 3 query
- Layer 0 FFN intermediate dense

Each fixture is fitted from 832 token vectors using the existing repository
midrange-update fitting routine, 12 iterations, seed zero. This is a small
activation-derived pilot, not author-provided codebooks or the paper's training
recipe. One input-pair position per module does not establish whole-model
representativeness.

The fixture stores floating-point centroids, the scale, rounded INT8 centroids,
and observed assignment disagreements caused by converting inputs and centroids
to INT8. Those disagreements are 18, 27, and 28 out of 832 respectively. They
measure assignment changes, not downstream model accuracy. The compiler's
exactness claim starts after this conversion.

Weight codebooks for the fused-row probe are fitted from each source module's
weights using the existing routine. They are not GPTVQ codebooks. Products are
formed from integer centroids and quantized to signed INT8 with a recorded
scale. No full transformer accuracy claim follows from this microkernel.

## Candidate implementations

All candidates bake exactly the same codebook and output labels. All have
registered inputs and outputs, initiation interval one, and one internal clock
interval from input capture to the corresponding output. Their achievable
periods can differ. Registers have no reset, so verification explicitly fills
the input stage before checking output.

- `search` computes all integer distances and uses a balanced tournament with
  stable ties. This improves on the earlier serial-argmin probe. Row mode adds
  the same centroid-index-to-row function that the fused alternative absorbs.
- `rom` materializes the complete function as an initialized synchronous ROM,
  requesting block RAM. It needs 48 KiB for the index function or 1 MiB for the
  sixteen-entry product row, per codebook before memory primitive padding.
- `dag` uses a reduced ordered multi-terminal decision graph. Identical
  subgraphs share nodes; identical branches eliminate a decision. Three bit
  orders are tried and the smallest node count is selected. This is a simple
  structural heuristic, not a calibrated FPGA area or timing optimizer.

This does not yet compare deeply pipelined or time-multiplexed search engines.
In particular, the balanced static search circuit is not LUT-LLM's bandwidth-
aware FP32 search pipeline.

## Verification and measurement

An independent scalar oracle is compared with the vectorized assignment map
over every input pair. The compiled graph is then checked against that map.
Each emitted SystemVerilog candidate is streamed through a Verilator C++
testbench over the whole input domain before its area can be measured.
Additional pytest RTL cases exercise duplicate centroids, signed extremes,
ties, shared output labels, and values spanning the full 128-bit output.

The runner uses the existing Vivado adapter on `xc7a200tfbg676-2`, out of
context, 4 ns target, constrained ports, and `-max_dsp 0`. Reports include LUT,
FF, BRAM, carry, timing slack, and achieved period. Resource types stay separate.
Fmax is a timing-derived estimate from routing, not a board measurement. A
4 ns target does not mean a circuit meets 250 MHz.

Fixtures and emitted RTL are fingerprinted in the result JSON. Build logs,
golden vectors, ROM initialization, utilization, and timing reports live under
`build-synth/centroid-specialization`. Build products are already gitignored.

## Reproduce

Run from the repository root with the existing pinned Python environment.
Preparation requires the benchmark optional dependencies and the cached model
and training dataset. All preparation reads use offline cache mode.

```powershell
.\.venv\Scripts\python.exe -m scripts.centroid_specialization --prepare
$env:LUTC_TOOL_WRAPPER='wsl -d Ubuntu -e'
$env:LUTC_VERILATOR='/home/ali/oss-cad-suite/bin/verilator'
$env:LUTC_VIVADO='H:\Xilinx\Vivado\2019.1\bin\vivado.bat'
.\.venv\Scripts\python.exe -m pytest tests/test_centroid.py -q
.\.venv\Scripts\python.exe -m scripts.centroid_specialization --verify --measure
```

On native Linux, omit the wrapper and use the local tool paths. `--verify`
without `--measure` runs exhaustive simulation without Vivado. The default
fixture is committed, so preparation is not needed to reproduce the hardware
experiment.

The command above is the minimal two-circuit hypothesis test. Optional
`--variants search rom dag --books 0 1 2` reproduces the broader index sweep;
`--kinds row --variants search rom dag --books 0` selects the fused-output
experiment. Supply `--output` to keep those studies in separate result files.

## Interpretation gates

A benefit at this stage would establish a result for a fixed integer encoder.
It would not establish a win over LUT-LLM. Baked graphs do not support runtime
codebook changes. A deployable follow-up must cost either resident circuits for
all required codebooks or an executable decision structure that can be reloaded,
including its interpreter, storage, loading bandwidth, and startup latency.

Before claiming a system benefit, compare a complete projection with identical
numeric semantics, codebooks, memory bandwidth, resource constraints, and
pipeline choices. Count transfers, accumulation, and all conversion costs.
Include DSP arithmetic and the official search architecture as appropriate.
Proceed to decoder prefill/decode only if those gates show a useful benefit.

Prior work prevents claiming that decision-tree encoding, DA, or table-based
inference is itself new. The research question is whether joint exact
specialization, fusion, and representation selection produce a substantive
compiler result beyond those established techniques.

## Sources

- [LUT-LLM paper](https://arxiv.org/abs/2511.06174)
- [Official LUT-LLM encoder](https://github.com/LUT-FPGA/LUT-LLM/blob/master/ccu/ccu_fp32.h)
- [MADDNESS](https://arxiv.org/abs/2106.10860)
- [Stella Nera](https://arxiv.org/abs/2311.10207)
- [da4ml](https://arxiv.org/abs/2507.04535)
