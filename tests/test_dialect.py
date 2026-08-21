"""The lutnn dialect end to end: a verified network lowers to hardware that
simulates bit-identically to the software golden."""

from __future__ import annotations

import re

import pytest
from xdsl.dialects.builtin import IntegerType
from xdsl.ir import Block

from lutc import synthesize_sv
from lutc.dialect import LutOp
from lutc.importer import load_network
from lutc.lower import evaluate, lower
from lutc.network import NeuronDef, build_network, neuron_def
from lutc.sim import simulate_combinational
from lutc.verilog import VERIFIED_OPS, circt_parse_check, emit_verilog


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


def test_lowering_only_emits_verified_ops() -> None:
    """The lowering must stay inside the op set the back end has evidence for.

    The matmul generator has always been held to this; the dialect lowering is the
    other producer feeding the same seam, so it is held to it too.
    """
    mlir = lower(_net(), registered=True).text
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", mlir))
    assert used, "no dialect ops found; the regex is wrong"
    assert used <= VERIFIED_OPS, f"unverified ops emitted: {sorted(used - VERIFIED_OPS)}"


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


# --- broadened importer / lowering ------------------------------------------

_SPEC = {
    "name": "net",
    "inputs": [2, 2, 2],
    "neurons": [
        {"inputs": [["in", 0], ["in", 1]], "out_width": 4, "weights": [1, -1], "in_bits": 2},
        {"inputs": [["in", 1], ["in", 2]], "out_width": 4, "weights": [1, 1], "in_bits": 2},
        {"inputs": [["lut", 0], ["lut", 1]], "out_width": 4, "weights": [1, -1], "in_bits": 4},
    ],
    "outputs": [["lut", 2]],
}


def test_importer_matches_hand_built() -> None:
    """A loaded network lowers to identical hardware as the hand-built one."""
    assert lower(load_network(_SPEC)).text == lower(_net()).text


def test_multi_output_network() -> None:
    """Two outputs pack into one port; lowering and golden agree on the width."""
    neurons = [
        neuron_def((1, -1), [("in", 0), ("in", 1)], in_bits=2, out_width=4),
        neuron_def((1, 1), [("in", 1), ("in", 2)], in_bits=2, out_width=4),
        neuron_def((1, -1), [("lut", 0), ("lut", 1)], in_bits=4, out_width=4),
    ]
    mod = build_network([2, 2, 2], neurons, [("lut", 0), ("lut", 2)], name="multi")
    lo = lower(mod)
    assert lo.out_bits == 8  # two 4-bit outputs packed
    circt_parse_check(lo.text)


def test_registered_variant_emits_sequential() -> None:
    lo = lower(_net(), registered=True)
    circt_parse_check(lo.text)
    assert "always_ff" in emit_verilog(lo.text)  # the output register lowered to a flop


@pytest.mark.slow
@pytest.mark.needs_yosys
def test_registered_variant_synthesizes(build_root, tools) -> None:
    lo = lower(_net(), registered=True)
    r = synthesize_sv(emit_verilog(lo.text), lo.top, build_root / "lutnn_reg", tools=tools)
    assert r.flip_flops >= lo.out_bits  # the output register is there
