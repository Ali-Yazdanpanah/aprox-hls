"""The attention front end: Linalg in, verified hardware MLIR out.

The interesting checks are the *structural* ones. A parser that only looked at
tensor types would accept a program that wires K into the scores matmul and V
into the transpose, so the tests below deliberately corrupt the dataflow and
require a rejection.
"""

from __future__ import annotations

import re

import pytest

from lutc.attention import (
    AttentionFrontError,
    AttentionSpec,
    generate_attention_mlir,
    lower_attention_to_hw,
    parse_attention_mlir,
)
from lutc.verilog import VERIFIED_OPS

SMALL = AttentionSpec(seq=4, hidden=6, head_size=3, heads=2)


def _ops(text: str) -> set[str]:
    return set(re.findall(r"= ((?:hw|comb|seq)\.[a-z_]+)", text)) | set(
        re.findall(r"^\s*(hw\.output|hw\.module)", text, re.M)
    )


def test_tinybert_defaults_match_the_published_model() -> None:
    """TinyBERT-4 is 312 hidden over 12 heads, so a head is 26 wide."""
    spec = AttentionSpec()
    assert (spec.hidden, spec.heads, spec.head_size) == (312, 12, 26)
    assert spec.heads * spec.head_size == spec.hidden


def test_head_size_must_tile_the_hidden_width() -> None:
    with pytest.raises(ValueError, match="heads \\* head_size"):
        AttentionSpec(seq=4, hidden=7, head_size=3, heads=2)


def test_generated_linalg_round_trips_to_the_same_spec() -> None:
    assert parse_attention_mlir(generate_attention_mlir(SMALL)) == SMALL


def test_real_tinybert_shape_round_trips() -> None:
    spec = AttentionSpec()
    assert parse_attention_mlir(generate_attention_mlir(spec)) == spec


def test_mac_counts_follow_the_shapes() -> None:
    spec = AttentionSpec()
    counts = spec.macs()
    assert counts["q_proj"] == 128 * 312 * 26 * 12
    assert counts["scores"] == 128 * 26 * 128 * 12
    assert counts["q_proj"] == counts["k_proj"] == counts["v_proj"]


def test_lowering_stays_inside_the_verified_seam() -> None:
    """No area or timing claim is admissible from ops outside the round-trip set."""
    hardware = lower_attention_to_hw(generate_attention_mlir(SMALL))
    assert _ops(hardware) <= VERIFIED_OPS


def test_lowering_shares_one_dot_module_per_contraction_length() -> None:
    """Projections and scores contract over different lengths, so two dots."""
    hardware = lower_attention_to_hw(generate_attention_mlir(SMALL))
    modules = re.findall(r"hw\.module @(\w+)", hardware)
    assert sorted(modules) == sorted(
        [SMALL.proj_spec.dot_name, SMALL.scores_spec.dot_name, SMALL.top_name]
    )


def test_requantization_is_a_bit_field_not_a_shifter() -> None:
    """``trunci(shrsi(x, s))`` to ``act_bits`` is exactly ``extract [s, s+act)``.

    If this ever regresses into an emitted shift, the area comparison silently
    starts charging the arithmetic side for something it should not pay.
    """
    hardware = lower_attention_to_hw(generate_attention_mlir(SMALL))
    assert "comb.shrs" not in hardware
    extracts = re.findall(
        rf"comb\.extract \S+ from {SMALL.requant_shift} : \(i32\) -> i{SMALL.act_bits}",
        hardware,
    )
    # one per element of Q, K and V
    assert len(extracts) == 3 * SMALL.seq * SMALL.head_size


def test_transpose_costs_no_hardware() -> None:
    """The scores dot reads two *rows*, so nothing implements the transpose."""
    hardware = lower_attention_to_hw(generate_attention_mlir(SMALL))
    scores = re.findall(r'hw\.instance "score_\d+_\d+"', hardware)
    assert len(scores) == SMALL.seq * SMALL.seq


def test_sync_reset_adds_a_reset_port() -> None:
    hardware = lower_attention_to_hw(generate_attention_mlir(SMALL), sync_reset=True)
    assert "in %rst : i1" in hardware
    assert "reset %rst" in hardware


def test_scores_matmul_must_consume_q_not_k() -> None:
    """Swap the scores operands; types still line up, dataflow does not."""
    text = generate_attention_mlir(SMALL)
    broken = text.replace(
        "%qq, %kt, %zero, %zero", "%vq, %kt, %zero, %zero"
    )
    with pytest.raises(AttentionFrontError, match="requantized Q"):
        parse_attention_mlir(broken)


def test_transpose_must_consume_k() -> None:
    text = generate_attention_mlir(SMALL)
    broken = text.replace("linalg.transpose ins(%kq", "linalg.transpose ins(%vq")
    with pytest.raises(AttentionFrontError, match="requantized K"):
        parse_attention_mlir(broken)


def test_a_missing_projection_is_rejected() -> None:
    text = generate_attention_mlir(SMALL)
    broken = text.replace("%wv, %zero, %zero", "%wq, %zero, %zero")
    with pytest.raises(AttentionFrontError, match="weight argument"):
        parse_attention_mlir(broken)


def test_nonzero_zero_point_is_rejected() -> None:
    """Only symmetric quantization is lowered; asymmetric needs extra terms."""
    text = generate_attention_mlir(SMALL).replace(
        "%zero = arith.constant 0 : i32", "%zero = arith.constant 3 : i32"
    )
    with pytest.raises(AttentionFrontError):
        parse_attention_mlir(text)


def test_returns_must_be_scores_then_v() -> None:
    text = generate_attention_mlir(SMALL)
    broken = text.replace("func.return %scores, %vq", "func.return %scores, %qq")
    with pytest.raises(AttentionFrontError, match="requantized V"):
        parse_attention_mlir(broken)
