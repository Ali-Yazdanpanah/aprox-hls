"""The lutnn dialect end to end: a verified network lowers to hardware that
simulates bit-identically to the software golden."""

from __future__ import annotations

import pytest
from lutc_phase2.dialect import LutOp
from lutc_phase2.lower import evaluate, lower
from lutc_phase2.lutsim import simulate_combinational
from lutc_phase2.network import NeuronDef, build_network, neuron_def
from xdsl.dialects.builtin import IntegerType
from xdsl.ir import Block

from lutc.verilog import circt_parse_check, emit_verilog


def _net():
    """The spec's example: 3 inputs -> 2 hidden (fan-in 2) -> 1 output."""
    neurons = [
        neuron_def((1, -1), [("in", 0), ("in", 1)], in_bits=2, out_width=4),
        neuron_def((1, 1), [("in", 1), ("in", 2)], in_bits=2, out_width=4),
        neuron_def((1, -1), [("lut", 0), ("lut", 1)], in_bits=4, out_width=4),
    ]
    return build_network([2, 2, 2], neurons, [("lut", 2)], name="net")


def test_lutop_verifies() -> None:
    blk = Block(arg_types=[IntegerType(2), IntegerType(2)])
    a, b = blk.args
    op = LutOp([a, b], list(range(16)), 4)
    blk.add_op(op)
    op.verify()
    assert op.addr_bits == 4 and op.out_width == 4


def test_lutop_rejects_bad_table() -> None:
    blk = Block(arg_types=[IntegerType(2)])
    (a,) = blk.args
    op = LutOp([a], [0, 1, 2], 2)  # needs 4 entries
    blk.add_op(op)
    with pytest.raises(Exception, match="table"):
        op.verify()


def test_build_rejects_non_topo_order() -> None:
    with pytest.raises(ValueError, match="topo"):
        build_network([2], [NeuronDef([("lut", 0)], list(range(4)), 2)], [("lut", 0)])


def test_network_lowers_and_emits() -> None:
    lo = lower(_net())
    circt_parse_check(lo.text)
    assert "module net" in emit_verilog(lo.text)
    assert lo.in_bits == 6 and lo.out_bits == 4 and lo.num_luts == 3


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_network_matches_golden(build_root, tools) -> None:
    mod = _net()
    lo = lower(mod)
    out = simulate_combinational(
        lo.text, lo.top, lo.in_bits, lo.out_bits, build_root / "lutnn_net", tools=tools
    )
    ref = [evaluate(mod, a) for a in range(1 << lo.in_bits)]
    assert out == ref
