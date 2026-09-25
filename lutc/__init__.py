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
from lutc.centroid_interpreter import (
    PackedLevelDag,
    emit_pipelined_interpreter_sv,
    pack_level_dag,
    write_level_memories,
)
from lutc.centroid_schedule import (
    CentroidEngineCost,
    CentroidMapping,
    CentroidPlan,
    CentroidWorkload,
    RuntimeSchedule,
    pareto_centroid_plans,
    resource_fraction,
    runtime_schedule,
    select_centroid_plan,
    select_complete_centroid_plan,
)
from lutc.checkpoint import (
    BoundaryMismatch,
    CheckpointRun,
    compare_boundary_archives,
    load_boundary_archive,
    run_checkpoint,
    save_boundary_archive,
)
from lutc.dynamic import (
    DynamicMatmulMapping,
    DynamicMatmulSpec,
    ProbabilityValueSpec,
    probabilities_times_v,
    qk_transpose,
    runtime_runtime_mlir,
)
from lutc.encoder import (
    EncoderLayerPlan,
    EncoderLayerTrace,
    EncoderStage,
    default_encoder_plans,
    execute_encoder_layer,
)
from lutc.evaluation import EncoderEvaluation, LayerEvaluation, evaluate_encoder_layers
from lutc.ffn import FfnSpec, evaluate_ffn, ffn_mlir
from lutc.ffn_memory import BramBackedFfn, bram_backed_ffn_sv
from lutc.ffn_streaming import (
    StreamingFfnSpec,
    evaluate_streaming_ffn,
    streaming_ffn_mlir,
)
from lutc.fixedpoint import (
    FixedSoftmaxSpec,
    LayerNormSpec,
    fixed_softmax,
    residual_add,
    residual_layer_norm,
)
from lutc.global_search import GlobalSchedule, OperationCandidates, search_global_schedule
from lutc.linalg import generate_linalg_matmul_mlir, lower_linalg_to_hw
from lutc.lowbit import classifier_agreement_study, mixed_w2_w4, symmetric_w4, ternary_weights
from lutc.lutdot import LutDotSpec, arith_dot_mlir, evaluate_dot, lut_dot_mlir
from lutc.memory import SyncRomSpec, chunked_weight_words, render_sync_rom, weight_rom
from lutc.qkv import QkvWeights, fused_qkv_mlir
from lutc.schedule import (
    ARTIX7_200T,
    ZCU102_TARGET_DESCRIPTION,
    ComputeStyle,
    FfnOp,
    FfnSchedule,
    MemoryPlan,
    MemoryResidency,
    ProjectionOp,
    ProjectionSchedule,
    QkvOp,
    QkvSchedule,
    ResourceBudget,
    TargetDescription,
)
from lutc.selection import (
    CandidateEvaluation,
    CostEstimate,
    RecordedCostModel,
    ResourceEstimate,
    SelectionObjective,
    SelectionResult,
    generate_projection_candidates,
    select_projection,
)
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
    "BoundaryMismatch",
    "CheckpointRun",
    "CentroidEngineCost",
    "CentroidMapping",
    "CentroidPlan",
    "CentroidWorkload",
    "PackedLevelDag",
    "EncoderEvaluation",
    "GlobalSchedule",
    "LayerEvaluation",
    "OperationCandidates",
    "ARTIX7_200T",
    "ComputeStyle",
    "CandidateEvaluation",
    "CostEstimate",
    "DynamicMatmulMapping",
    "DynamicMatmulSpec",
    "EncoderLayerPlan",
    "EncoderLayerTrace",
    "EncoderStage",
    "FfnOp",
    "FfnSchedule",
    "FixedSoftmaxSpec",
    "LayerNormSpec",
    "MemoryPlan",
    "MemoryResidency",
    "ProjectionOp",
    "ProjectionSchedule",
    "ProbabilityValueSpec",
    "QkvOp",
    "QkvSchedule",
    "QkvWeights",
    "RecordedCostModel",
    "ResourceEstimate",
    "ResourceBudget",
    "RuntimeSchedule",
    "TargetDescription",
    "SelectionObjective",
    "SelectionResult",
    "ZCU102_TARGET_DESCRIPTION",
    "FLOWS",
    "AttentionSpec",
    "BramBackedFfn",
    "FfnSpec",
    "SequentialSpec",
    "StreamingFfnSpec",
    "LutDotSpec",
    "CirctError",
    "SynthResult",
    "SyncRomSpec",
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
    "bram_backed_ffn_sv",
    "arith_dot_mlir",
    "circt_parse_check",
    "classifier_agreement_study",
    "compare_boundary_archives",
    "chunked_weight_words",
    "emit_verilog",
    "emit_pipelined_interpreter_sv",
    "default_encoder_plans",
    "evaluate_dot",
    "evaluate_encoder_layers",
    "evaluate_ffn",
    "ffn_mlir",
    "evaluate_streaming_ffn",
    "execute_encoder_layer",
    "fixed_softmax",
    "streaming_ffn_mlir",
    "generate_attention_mlir",
    "generate_projection_candidates",
    "generate_linalg_matmul_mlir",
    "generate_tile_mlir",
    "lower_linalg_to_hw",
    "fused_qkv_mlir",
    "load_model_npz",
    "load_boundary_archive",
    "lower_attention_to_hw",
    "lut_dot_mlir",
    "mixed_w2_w4",
    "parse_attention_mlir",
    "pareto_centroid_plans",
    "pack_level_dag",
    "resource_fraction",
    "runtime_schedule",
    "probabilities_times_v",
    "qk_transpose",
    "render_sync_rom",
    "residual_add",
    "residual_layer_norm",
    "runtime_runtime_mlir",
    "run_checkpoint",
    "save_model_npz",
    "save_boundary_archive",
    "sequential_matvec_mlir",
    "symmetric_w4",
    "select_projection",
    "select_centroid_plan",
    "select_complete_centroid_plan",
    "search_global_schedule",
    "synthesize_sv",
    "tiled_gemm",
    "tinybert_estimate",
    "ternary_weights",
    "toolchain",
    "weight_rom",
    "write_level_memories",
]
