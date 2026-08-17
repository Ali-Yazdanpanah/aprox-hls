"""The Phase 1 gate probe.

One question: *does CIRCT parse, without modification, the MLIR text that xDSL
prints for the* ``hw``/``comb``/``seq`` *dialects?*

Each :class:`Case` is a self-contained MLIR module exercising one op. It is run
through five stages:

1. ``circt_parses_source``      -- control. Proves the hand-written source is
   valid CIRCT to begin with, so a later failure cannot be blamed on the fixture.
2. ``xdsl_parses``              -- xDSL accepts the source.
3. ``xdsl_prints``              -- xDSL prints it back out.
4. ``circt_parses_xdsl_output`` -- **the gate.** CIRCT accepts what xDSL printed.
5. ``verilog_exports``          -- the xDSL-printed text survives all the way to
   SystemVerilog. Not part of the gate question, but a failure here would make a
   stage-4 pass hollow.
6. ``verilog_matches_source``   -- the SystemVerilog produced from the xDSL-printed
   text is byte-identical to the SystemVerilog produced from the original source.
   Stage 4 only says CIRCT *accepts* the text; this says the trip through xDSL
   changed nothing that reaches the hardware. Cosmetic whitespace differences in
   the MLIR are expected and irrelevant, so equivalence is judged on the emitted
   Verilog rather than on the MLIR text.

Stages run in order and stop at the first failure; later stages are recorded as
skipped. A case "passes the gate" when stage 4 passes.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import get_all_dialects
from xdsl.parser import Parser
from xdsl.printer import Printer

from lutc.backend.verilog import CirctError, circt_parse_check, emit_verilog

__all__ = ["CASES", "STAGES", "Case", "Result", "run_all", "run_case"]

STAGES = (
    "circt_parses_source",
    "xdsl_parses",
    "xdsl_prints",
    "circt_parses_xdsl_output",
    "verilog_exports",
    "verilog_matches_source",
)

#: The stage that answers the gate question.
GATE_STAGE = "circt_parses_xdsl_output"


@dataclass(frozen=True)
class Case:
    """One op under test, as a complete MLIR module."""

    op: str
    mlir: str
    note: str = ""


@dataclass
class Result:
    case: Case
    stages: dict[str, bool | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    printed: str | None = None
    verilog: str | None = None
    reference_verilog: str | None = None

    @property
    def gate_passed(self) -> bool:
        return self.stages.get(GATE_STAGE) is True

    @property
    def printed_matches_source(self) -> bool:
        """Whether xDSL reproduced the source text verbatim.

        Informational only. It is normally false -- xDSL adds an explicit
        ``builtin.module`` wrapper and spaces port declarations differently --
        and that says nothing about correctness.
        """
        return self.printed is not None and self.printed.strip() == self.case.mlir.strip()

    @property
    def first_failure(self) -> str | None:
        for stage in STAGES:
            if self.stages.get(stage) is False:
                return stage
        return None


def _xdsl_context() -> Context:
    ctx = Context()
    for _name, factory in get_all_dialects().items():
        ctx.register_dialect(_name, factory)
    return ctx


def run_case(case: Case) -> Result:
    """Run one case through all five stages, stopping at the first failure."""
    result = Result(case=case, stages=dict.fromkeys(STAGES))

    def fail(stage: str, err: str) -> Result:
        result.stages[stage] = False
        result.errors[stage] = err.strip()
        return result

    # 1. control: is the fixture itself valid CIRCT?
    try:
        circt_parse_check(case.mlir)
        result.stages["circt_parses_source"] = True
    except CirctError as exc:
        return fail("circt_parses_source", str(exc))

    # 2. xDSL parse
    try:
        module = Parser(_xdsl_context(), case.mlir, name=case.op).parse_module()
        result.stages["xdsl_parses"] = True
    except Exception as exc:  # noqa: BLE001 - xDSL raises many parse error types
        return fail("xdsl_parses", f"{type(exc).__name__}: {exc}")

    # 3. xDSL print
    try:
        buf = io.StringIO()
        Printer(stream=buf).print_op(module)
        result.printed = buf.getvalue()
        result.stages["xdsl_prints"] = True
    except Exception as exc:  # noqa: BLE001
        return fail("xdsl_prints", f"{type(exc).__name__}: {exc}")

    # 4. THE GATE: does CIRCT accept what xDSL printed?
    try:
        circt_parse_check(result.printed)
        result.stages[GATE_STAGE] = True
    except CirctError as exc:
        return fail(GATE_STAGE, str(exc))

    # 5. all the way to Verilog
    try:
        result.verilog = emit_verilog(result.printed)
        result.stages["verilog_exports"] = True
    except CirctError as exc:
        return fail("verilog_exports", str(exc))

    # 6. did the trip through xDSL change anything that reaches the hardware?
    try:
        result.reference_verilog = emit_verilog(case.mlir)
    except CirctError as exc:
        return fail("verilog_matches_source", f"reference export failed: {exc}")

    if result.verilog != result.reference_verilog:
        return fail(
            "verilog_matches_source",
            "Verilog emitted via xDSL differs from Verilog emitted from the "
            "original source:\n" + _unified_diff(result.reference_verilog, result.verilog),
        )
    result.stages["verilog_matches_source"] = True

    return result


def _unified_diff(reference: str, actual: str) -> str:
    import difflib

    return "\n".join(
        difflib.unified_diff(
            reference.splitlines(),
            actual.splitlines(),
            fromfile="from-source.sv",
            tofile="via-xdsl.sv",
            lineterm="",
        )
    )


def run_all(cases: Sequence[Case] = ()) -> list[Result]:
    return [run_case(c) for c in (cases or CASES)]


# --------------------------------------------------------------------------
# The corpus. Every module is standalone and valid CIRCT input (stage 1 checks
# that claim rather than assuming it).
# --------------------------------------------------------------------------

CASES: tuple[Case, ...] = (
    Case(
        op="hw.module",
        mlir="""\
hw.module @passthrough(in %a : i8, out o : i8) {
  hw.output %a : i8
}
""",
        note="Bare module with one in port and one out port.",
    ),
    Case(
        op="hw.output",
        mlir="""\
hw.module @two_results(in %a : i8, in %b : i1, out x : i8, out y : i1) {
  hw.output %a, %b : i8, i1
}
""",
        note="Multi-operand terminator, to exercise the type list.",
    ),
    Case(
        op="hw.constant",
        mlir="""\
hw.module @constant(out o : i8) {
  %0 = hw.constant 42 : i8
  hw.output %0 : i8
}
""",
    ),
    Case(
        op="hw.instance",
        mlir="""\
hw.module @leaf(in %a : i8, out o : i8) {
  hw.output %a : i8
}
hw.module @parent(in %a : i8, out o : i8) {
  %0 = hw.instance "i0" @leaf(a: %a: i8) -> (o: i8)
  hw.output %0 : i8
}
""",
        note="Structural hierarchy: named ports on both sides of the instance.",
    ),
    Case(
        op="comb.add",
        mlir="""\
hw.module @add(in %a : i8, in %b : i8, out o : i8) {
  %0 = comb.add %a, %b : i8
  hw.output %0 : i8
}
""",
        note="Variadic op printed with two operands.",
    ),
    Case(
        op="comb.mul",
        mlir="""\
hw.module @mul(in %a : i8, in %b : i8, out o : i8) {
  %0 = comb.mul %a, %b : i8
  hw.output %0 : i8
}
""",
    ),
    Case(
        op="comb.concat",
        mlir="""\
hw.module @concat(in %a : i8, in %b : i8, out o : i16) {
  %0 = comb.concat %a, %b : i8, i8
  hw.output %0 : i16
}
""",
        note="Operand type list differs from result type; a likely divergence point.",
    ),
    Case(
        op="comb.extract",
        mlir="""\
hw.module @extract(in %a : i8, out o : i4) {
  %0 = comb.extract %a from 2 : (i8) -> i4
  hw.output %0 : i4
}
""",
        note="Functional type syntax plus a `from` literal.",
    ),
    Case(
        op="comb.replicate",
        mlir="""\
hw.module @replicate(in %a : i1, out o : i8) {
  %0 = comb.replicate %a : (i1) -> i8
  hw.output %0 : i8
}
""",
        note="Not required by the brief. Probed because sign extension in the matmul "
        "generator uses it, and nothing unprobed should reach the generated design.",
    ),
    Case(
        op="comb.icmp",
        mlir="""\
hw.module @icmp(in %a : i8, in %b : i8, out o : i1) {
  %0 = comb.icmp eq %a, %b : i8
  hw.output %0 : i1
}
""",
        note="Enum-keyword predicate.",
    ),
    Case(
        op="comb.mux",
        mlir="""\
hw.module @mux(in %s : i1, in %a : i8, in %b : i8, out o : i8) {
  %0 = comb.mux %s, %a, %b : i8
  hw.output %0 : i8
}
""",
    ),
    Case(
        op="seq.compreg",
        mlir="""\
hw.module @compreg(in %clk : !seq.clock, in %d : i8, out q : i8) {
  %0 = seq.compreg %d, %clk : i8
  hw.output %0 : i8
}
""",
        note="No reset. Requires the !seq.clock type on the port.",
    ),
    Case(
        op="seq.compreg (sync reset)",
        mlir="""\
hw.module @compreg_reset(in %clk : !seq.clock, in %rst : i1, in %d : i8, out q : i8) {
  %c0_i8 = hw.constant 0 : i8
  %0 = seq.compreg %d, %clk reset %rst, %c0_i8 : i8
  hw.output %0 : i8
}
""",
        note="Optional reset/reset-value operand group.",
    ),
    Case(
        op="seq.firreg",
        mlir="""\
hw.module @firreg(in %clk : !seq.clock, in %d : i8, out q : i8) {
  %0 = seq.firreg %d clock %clk : i8
  hw.output %0 : i8
}
""",
        note="FIRRTL-flavoured register.",
    ),
)
