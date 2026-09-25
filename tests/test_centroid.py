"""Semantic gates for finite-domain centroid specialization."""

import numpy as np
import pytest

from lutc.centroid import (
    EncoderSpec,
    assignment_table,
    compile_dag,
    compile_multi_dag,
    emit_sv,
    reference,
    select_dag,
    select_multi_dag,
)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_assignment_matches_independent_scalar_oracle(bits):
    low = -(1 << (bits - 1))
    spec = EncoderSpec(((low, low), (-1, 1), (0, 0), (-low - 1, -low - 1), (0, 0)), bits)
    table = assignment_table(spec)
    for a, got in enumerate(table):
        x, y = a & ((1 << bits) - 1), a >> bits
        x = x + 2 * low if x >= -low else x
        y = y + 2 * low if y >= -low else y
        assert got == reference(spec, x, y)


def test_duplicate_centroids_and_equidistant_ties():
    spec = EncoderSpec(((-1, 0), (1, 0), (-1, 0)), 3)
    assert reference(spec, 0, 0) == 0
    assert reference(spec, -1, 0) == 0
    assert 2 not in assignment_table(spec)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_all_dag_orders_exact_including_fused_labels(bits):
    rng = np.random.default_rng(44)
    cb = tuple(
        tuple(map(int, p)) for p in rng.integers(-(1 << (bits - 1)), 1 << (bits - 1), (7, 2))
    )
    table = assignment_table(EncoderSpec(cb, bits))
    # Merge two centroid labels, and exercise values wider than uint64.
    labels = [0, 3, 3, 1 << 90, (1 << 120) - 1, 2, 5]
    values = [labels[i] for i in table]
    dag, _ = select_dag(values, bits)
    assert [dag.evaluate(a) for a in range(len(values))] == values


def test_constant_function_eliminates_all_decisions():
    dag = compile_dag([9] * 16, (3, 2, 1, 0))
    assert not dag.nodes
    assert dag.evaluate(15) == 9


def test_multi_dag_is_exact_and_shares_nodes_between_books():
    first = [0, 0, 1, 1]
    second = [0, 0, 1, 1]
    shared, orders = select_multi_dag([first, second], bits=1)
    separate = compile_multi_dag([first, second], shared.order, share=False)
    assert [shared.evaluate(0, address) for address in range(len(first))] == first
    assert [shared.evaluate(1, address) for address in range(len(second))] == second
    assert len(shared.nodes) < len(separate.nodes)
    assert {row["order"] for row in orders} == {"interleaved", "x_first", "y_first"}


@pytest.mark.parametrize("cb", [(), ((128, 0),), ((0.5, 0),), ((0,),)])
def test_invalid_codebooks_rejected(cb):
    with pytest.raises(ValueError):
        EncoderSpec(cb)


def test_invalid_order_and_terminal_rejected():
    with pytest.raises(ValueError):
        compile_dag([0] * 4, (1, 1))
    with pytest.raises(ValueError):
        compile_dag([0, -1], (0,))
    with pytest.raises(ValueError):
        compile_multi_dag([], (0,))
    with pytest.raises(ValueError):
        compile_multi_dag([[0, 1], [0]], (0,))


def test_bad_emission_requests_rejected():
    spec = EncoderSpec(((0, 0),))
    with pytest.raises(ValueError):
        emit_sv(spec, "dag")
    with pytest.raises(ValueError):
        emit_sv(spec, "search", labels=(256,), width=8)


@pytest.mark.needs_verilator
@pytest.mark.parametrize("variant", ["search", "rom", "dag"])
def test_rtl_ties_extremes_and_wide_fusion(variant, build_root):
    from scripts.centroid_specialization import verify_rtl

    spec = EncoderSpec(((-4, -4), (3, 3), (-1, 0), (1, 0), (-1, 0)), 3)
    labels = (0, (1 << 127) + 5, 7, 7, 91)
    table = assignment_table(spec)
    expected = [labels[i] for i in table]
    dag, _ = select_dag(expected, spec.bits)
    sv = emit_sv(spec, variant, labels=labels, width=128, dag=dag)
    assert "PASS exhaustive" in verify_rtl(build_root / "centroid" / variant, sv, expected, 128)
