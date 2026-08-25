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
