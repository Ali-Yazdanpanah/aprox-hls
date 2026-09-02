"""lutc -- a compiler from trained LUT networks to verified FPGA hardware.

A trained, quantized network of truth tables goes in; synthesizable SystemVerilog
comes out, proven bit-exact against a software model and measured on a real part.

**Back end.** MLIR text in the ``hw``/``comb``/``seq`` dialects is the seam: everything
above produces it, everything below consumes it and does not change.

    verilog   emit_verilog -- the only module that touches CIRCT
    tools     locating and running the external EDA tools
    synth     Yosys cell accounting
    vivado    post-place-and-route utilization, F_max, latency
    sim       Verilator harnesses: exhaustive combinational, and pipelined

**Front end.** The network as MLIR, lowered into ops the back end already emits.

    dialect   the lutnn.lut op (IRDL) and its verifier
    network   build and verify a network as xDSL IR
    lut       one table as a mux tree -- the hardware primitive
    lower     walk a verified network -> hw/comb/seq text, plus the software golden
    neuron    weights -> truth table
    linalg    static linalg.quantized_matmul -> hw/comb/seq text
    attention Q/K/V projections and QK^T, as Linalg and as hardware
    lutdot    one dot product two ways -- constant-weight arithmetic, or LUT cones
    tmac      the weight-indexed orientation: subset-sum tables shared across N
    arith     the low-bit arithmetic mat-vec both orientations are measured against

**Scaling past what fits in fabric.** A layer whose weights exceed the part has
to reuse hardware, and reuse means the weights arrive as data rather than as
logic. What that costs is measured, not assumed.

    runtime    both orientations with the weights on a port instead of baked in
    sequential the contraction split over cycles, one core reused across chunks
    ffn        up-projection, tabulated GELU, down-projection, as one block
    ffn_streaming  the same block, weights as data and one core per projection

**Training and benchmarks.**

    deep      sparse networks of any depth, trained quantization-aware
    benchmark the field's benchmarks -- jet substructure, quantized

Findings from work that is no longer in the tree -- the arithmetic crossover, table
decomposition, don't-care fills, cone fusion, cross-table sharing, and learned tables --
are written up under ``docs/``. Each was measured, each is documented, and each was removed once it
stopped being on the path forward. Git history has the code.
"""

from lutc.attention import (
    AttentionSpec,
    generate_attention_mlir,
    lower_attention_to_hw,
    parse_attention_mlir,
)
from lutc.ffn import FfnSpec, evaluate_ffn, ffn_mlir
from lutc.ffn_streaming import (
    StreamingFfnSpec,
    evaluate_streaming_ffn,
    streaming_ffn_mlir,
)
from lutc.linalg import generate_linalg_matmul_mlir, lower_linalg_to_hw
from lutc.lowbit import classifier_agreement_study, mixed_w2_w4, symmetric_w4, ternary_weights
from lutc.lutdot import LutDotSpec, arith_dot_mlir, evaluate_dot, lut_dot_mlir
from lutc.sequential import SequentialSpec, sequential_matvec_mlir
from lutc.streaming import ZCU102_DDR, build_encoder_schedule, tinybert_estimate
from lutc.synth import FLOWS, SynthResult, synthesize_sv
from lutc.tiled import (
    ZCU102_TARGET,
    GemmWorkload,
    TileShape,
    generate_tile_mlir,
    tiled_gemm,
)
from lutc.tools import Toolchain, ToolError, toolchain
from lutc.transformer import (
    ModelManifest,
    QuantizationSpec,
    TinyBertClassifier,
    TinyBertConfig,
    TinyBertModel,
    TinyBertWeights,
    load_model_npz,
    save_model_npz,
)
from lutc.verilog import CirctError, circt_parse_check, emit_verilog

__all__ = [
    "FLOWS",
    "AttentionSpec",
    "FfnSpec",
    "SequentialSpec",
    "StreamingFfnSpec",
    "LutDotSpec",
    "CirctError",
    "SynthResult",
    "GemmWorkload",
    "ModelManifest",
    "QuantizationSpec",
    "TileShape",
    "TinyBertConfig",
    "TinyBertClassifier",
    "TinyBertModel",
    "TinyBertWeights",
    "ToolError",
    "Toolchain",
    "ZCU102_DDR",
    "ZCU102_TARGET",
    "build_encoder_schedule",
    "arith_dot_mlir",
    "circt_parse_check",
    "classifier_agreement_study",
    "emit_verilog",
    "evaluate_dot",
    "evaluate_ffn",
    "ffn_mlir",
    "evaluate_streaming_ffn",
    "streaming_ffn_mlir",
    "generate_attention_mlir",
    "generate_linalg_matmul_mlir",
    "generate_tile_mlir",
    "lower_linalg_to_hw",
    "load_model_npz",
    "lower_attention_to_hw",
    "lut_dot_mlir",
    "mixed_w2_w4",
    "parse_attention_mlir",
    "save_model_npz",
    "sequential_matvec_mlir",
    "symmetric_w4",
    "synthesize_sv",
    "tiled_gemm",
    "tinybert_estimate",
    "ternary_weights",
    "toolchain",
]
