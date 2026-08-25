"""Linalg is a real front end: parse high-level matmul, lower, then emit RTL."""

from __future__ import annotations

import re

import pytest

from lutc.linalg import (
    LinalgLoweringError,
    generate_linalg_matmul_mlir,
    lower_linalg_to_hw,
    parse_linalg_matmul,
)
from lutc.matmul import MatmulSpec, generate_matmul_mlir
from lutc.verilog import VERIFIED_OPS, circt_parse_check, emit_verilog


def test_generate_and_parse_rectangular_matmul() -> None:
    spec = MatmulSpec(2, 3, 4)
    source = generate_linalg_matmul_mlir(spec)

    assert "linalg.quantized_matmul" in source
    assert "tensor<2x3xi8>" in source
    assert "tensor<3x4xi8>" in source
    assert parse_linalg_matmul(source) == spec


def test_linalg_lowers_to_proven_hardware_path() -> None:
    spec = MatmulSpec(2)
    source = generate_linalg_matmul_mlir(spec)
    hardware = lower_linalg_to_hw(source)

    # The old generator is now the implementation of this narrow lowering. Exact
    # equality proves Linalg reaches the already measured, bit-exact circuit.
    assert hardware == generate_matmul_mlir(spec)
    circt_parse_check(hardware)
    assert "module matmul_2x2x2" in emit_verilog(hardware)


def test_linalg_lowering_only_emits_verified_ops() -> None:
    hardware = lower_linalg_to_hw(generate_linalg_matmul_mlir(MatmulSpec(2)))
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", hardware))
    assert used
    assert used <= VERIFIED_OPS


def test_linalg_rejects_nonzero_zero_point() -> None:
    source = generate_linalg_matmul_mlir(MatmulSpec(2)).replace(
        "%zero = arith.constant 0 : i32",
        "%zero = arith.constant 1 : i32",
    )
    with pytest.raises(LinalgLoweringError, match="zero points"):
        lower_linalg_to_hw(source)


def test_plain_linalg_matmul_is_rejected_with_clear_error() -> None:
    source = """builtin.module {
  func.func @matmul(%a: tensor<2x2xi32>, %b: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %empty = tensor.empty() : tensor<2x2xi32>
    %zero = arith.constant 0 : i32
    %init = linalg.fill ins(%zero : i32)
        outs(%empty : tensor<2x2xi32>) -> tensor<2x2xi32>
    %out = linalg.matmul ins(%a, %b : tensor<2x2xi32>, tensor<2x2xi32>)
        outs(%init : tensor<2x2xi32>) -> tensor<2x2xi32>
    func.return %out : tensor<2x2xi32>
  }
}
"""
    with pytest.raises(LinalgLoweringError, match="quantized_matmul"):
        lower_linalg_to_hw(source)
