"""The comparison framework: arithmetic vs the lutnn dialect, same function.

The claim under test is an equivalence first and a cost comparison second. If the
two realizations of a layer are not bit-identical, any area difference between
them is meaningless, so the equivalence checks come first here too.
"""

from __future__ import annotations

import pytest
from lutc_phase2.arith import acc_width_for, generate_matvec_mlir
from lutc_phase2.bench import (
    LayerSpec,
    build_variant,
    check_dialect_golden,
    golden_outputs,
    run_comparison,
)
from lutc_phase2.neuron import NeuronSpec, neuron_table

from lutc.verilog import circt_parse_check, emit_verilog

# Small enough to synthesize in a couple of seconds, wide enough that the
# arithmetic version needs a real adder tree.
SPEC = LayerSpec(num_neurons=4, fan_in=3, in_bits=2, out_width=4)


def test_acc_width_cannot_overflow() -> None:
    """The accumulator must hold the worst case, and leave room for the clamp."""
    for weights in [(1, 1, 1), (-1, -1, -1), (0, 0, 0), (3, -3)]:
        spec = NeuronSpec(weights=weights, in_bits=2, out_width=4)
        w = acc_width_for(spec)
        bound = sum(abs(x) for x in weights) * 3
        assert -(1 << (w - 1)) <= -bound and bound <= (1 << (w - 1)) - 1
        assert w > spec.out_width  # the clamp needs a non-empty high slice


def test_variants_share_one_interface() -> None:
    """Both variants must expose the same ports, or they are not comparable."""
    arith = build_variant(SPEC, "arith")
    lutnn = build_variant(SPEC, "lutnn")
    assert arith.addr_bits == lutnn.addr_bits == SPEC.addr_bits
    assert arith.out_bits == lutnn.out_bits == SPEC.out_bits


def test_variants_emit_valid_hardware() -> None:
    for name in ("arith", "lutnn"):
        text = build_variant(SPEC, name).text
        circt_parse_check(text)
        assert "module layer" in emit_verilog(text)


def test_arith_rejects_mixed_layer() -> None:
    a = NeuronSpec(weights=(1, 1), in_bits=2, out_width=4)
    b = NeuronSpec(weights=(1, 1, 1), in_bits=2, out_width=4)
    with pytest.raises(ValueError, match="share addr_bits"):
        generate_matvec_mlir([a, b])


def test_golden_agrees_with_the_dialect() -> None:
    """The independent golden and the lutnn IR interpreter must agree.

    They are built from opposite ends -- one packs neuron tables directly, the
    other walks the verified IR -- so agreement checks the dialect path without
    needing any tool installed.
    """
    assert check_dialect_golden(SPEC)


def test_golden_matches_the_neuron_model() -> None:
    ref = golden_outputs(SPEC)
    tables = [neuron_table(n) for n in SPEC.neurons()]
    assert len(ref) == 1 << SPEC.addr_bits
    # neuron 0 occupies the least-significant output field
    assert [r & ((1 << SPEC.out_width) - 1) for r in ref] == list(tables[0])


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_both_variants_are_bit_exact(build_root, tools) -> None:
    """The heart of it: arithmetic and LUT hardware agree on every input."""
    c = run_comparison(SPEC, build_root / "bench", synthesize=False, tools=tools)
    assert c.measurements["arith"].correct is True
    assert c.measurements["lutnn"].correct is True


@pytest.mark.slow
@pytest.mark.needs_yosys
def test_lutnn_beats_arithmetic_at_low_fan_in(build_root, tools) -> None:
    """The proof-of-concept result, as a regression test.

    At a small address width a neuron's whole table collapses into a couple of
    LUT6s, while the arithmetic version still pays for multipliers, an adder tree
    and a clamp. This asserts the *direction* only -- exact counts are a Yosys
    version detail, and the crossover itself is measured by
    ``scripts/crossover_experiment.py``.
    """
    c = run_comparison(SPEC, build_root / "bench", simulate=False, tools=tools)
    arith, lutnn = c.luts("arith"), c.luts("lutnn")
    assert arith and lutnn
    assert lutnn < arith, f"expected the LUT layer to be smaller, got {lutnn} vs {arith}"
