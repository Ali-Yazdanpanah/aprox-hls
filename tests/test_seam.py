"""Round-trip evidence for transformer arithmetic added to the MLIR seam."""

from lutc.verilog import VERIFIED_OPS, emit_verilog


def _binary_module(op: str) -> str:
    return (
        "hw.module @probe(in %a : i8, in %b : i8, out y : i8) { "
        f"%x = {op} %a, %b : i8 "
        "hw.output %x : i8 }"
    )


def test_transformer_integer_ops_round_trip() -> None:
    expected = {
        "comb.sub": "a - b",
        "comb.shru": "a >> b",
        "comb.shrs": ">>> b",
    }
    for op, verilog_fragment in expected.items():
        assert op in VERIFIED_OPS
        assert verilog_fragment in emit_verilog(_binary_module(op))


def test_bitwise_ops_round_trip() -> None:
    """Evidence for the ops a 3:2 compressor needs.

    Carry-save reduction is built from XOR, AND and OR. None had been through
    the seam before, and parsing alone is not the gate -- the export has to
    produce the operator too, which is what the fragment check confirms.
    """
    expected = {
        "comb.xor": "a ^ b",
        "comb.and": "a & b",
        "comb.or": "a | b",
    }
    for op, verilog_fragment in expected.items():
        assert op in VERIFIED_OPS
        assert verilog_fragment in emit_verilog(_binary_module(op))
