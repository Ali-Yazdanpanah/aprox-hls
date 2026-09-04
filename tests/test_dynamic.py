import numpy as np

from lutc.dynamic import (
    DynamicMatmulMapping,
    DynamicMatmulSpec,
    ProbabilityValueSpec,
    probabilities_times_v,
    qk_transpose,
    runtime_runtime_mlir,
)
from lutc.verilog import circt_parse_check


def test_qk_transpose_matches_explicit_integer_matmul() -> None:
    q = np.array([[[[1, 2], [3, 4]]]], dtype=np.int64)
    k = np.array([[[[5, 6], [7, 8]]]], dtype=np.int64)
    assert np.array_equal(qk_transpose(q, k), q @ k.swapaxes(-1, -2))


def test_fabric_and_dsp_baselines_have_identical_ir_semantics() -> None:
    fabric = DynamicMatmulSpec("qk", 2, 3, 2, mapping=DynamicMatmulMapping.FABRIC)
    dsp = DynamicMatmulSpec("qk", 2, 3, 2, mapping=DynamicMatmulMapping.DSP)
    assert runtime_runtime_mlir(fabric) == runtime_runtime_mlir(dsp)
    assert fabric.synthesis_max_dsp == 0
    assert dsp.synthesis_max_dsp is None
    circt_parse_check(runtime_runtime_mlir(fabric))


def test_probabilities_times_v_rounds_and_saturates() -> None:
    spec = ProbabilityValueSpec(probability_bits=3, value_bits=8, output_bits=8)
    probabilities = np.array([[[[7, 0], [3, 4]]]], dtype=np.int64)
    value = np.array([[[[10, -10], [20, 30]]]], dtype=np.int64)
    result = probabilities_times_v(probabilities, value, spec)
    assert result.tolist() == [[[[10, -10], [16, 13]]]]
