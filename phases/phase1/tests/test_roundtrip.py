"""The Phase 1 gate, as a test.

``seq.firreg`` is a known, characterised failure: xDSL 0.69.0 does not define the
op at all. It is xfail rather than deleted so that a future xDSL upgrade that adds
it shows up as an unexpected pass instead of silently going unnoticed.
"""

from __future__ import annotations

import pytest
from lutc_phase1.roundtrip import CASES, GATE_STAGE, Case, run_case

#: Ops xDSL 0.69.0 does not implement. See docs/roundtrip-matrix.md.
KNOWN_UNSUPPORTED = {"seq.firreg"}


def _ids(cases: tuple[Case, ...]) -> list[str]:
    return [c.op for c in cases]


@pytest.fixture(scope="module")
def results() -> dict[str, object]:
    return {c.op: run_case(c) for c in CASES}


@pytest.mark.parametrize("case", CASES, ids=_ids(CASES))
def test_fixture_is_valid_circt(case: Case, results) -> None:
    """Control: the hand-written MLIR must be valid CIRCT before anything else.

    Without this, a failure further down could just mean the fixture was wrong.
    """
    r = results[case.op]
    assert r.stages["circt_parses_source"], r.errors.get("circt_parses_source")


@pytest.mark.parametrize("case", CASES, ids=_ids(CASES))
def test_gate_circt_parses_xdsl_output(case: Case, results) -> None:
    """THE GATE: CIRCT parses, unmodified, what xDSL printed."""
    if case.op in KNOWN_UNSUPPORTED:
        pytest.xfail(f"xDSL 0.69.0 does not define {case.op}")
    r = results[case.op]
    assert r.gate_passed, f"failed at {r.first_failure}: {r.errors.get(r.first_failure)}"


@pytest.mark.parametrize("case", CASES, ids=_ids(CASES))
def test_roundtrip_is_lossless(case: Case, results) -> None:
    """The trip through xDSL changes nothing that reaches the hardware."""
    if case.op in KNOWN_UNSUPPORTED:
        pytest.xfail(f"xDSL 0.69.0 does not define {case.op}")
    r = results[case.op]
    assert r.stages["verilog_matches_source"], r.errors.get("verilog_matches_source")


def test_gate_stage_is_named_consistently() -> None:
    """Guard against renaming the gate stage without updating the docs."""
    assert GATE_STAGE == "circt_parses_xdsl_output"


def test_every_required_op_is_covered() -> None:
    """The brief names twelve ops; none may quietly drop out of the corpus."""
    required = {
        "comb.add",
        "comb.mul",
        "comb.concat",
        "comb.extract",
        "comb.icmp",
        "comb.mux",
        "hw.module",
        "hw.instance",
        "hw.output",
        "hw.constant",
        "seq.compreg",
        "seq.firreg",
    }
    covered = {c.op.split(" ")[0] for c in CASES}
    assert required <= covered, f"missing: {sorted(required - covered)}"
