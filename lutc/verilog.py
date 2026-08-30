"""MLIR text -> CIRCT -> synthesizable SystemVerilog.

This module is the only place in the code base that touches CIRCT. Everything
upstream of it deals in MLIR *text*; that is the seam a future ``lutnn`` dialect
and pass pipeline plugs into without disturbing anything here.

CIRCT is reached through the bindings bundled inside the ``pycde`` wheel
(``from pycde import circt``), not through a top-level ``circt`` package -- there
is no separately installable one.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from pycde import circt
from pycde.circt import ir, passmanager

if TYPE_CHECKING:
    from xdsl.dialects.builtin import ModuleOp

__all__ = [
    "LOWER_TO_SV_PIPELINE",
    "VERIFIED_OPS",
    "CirctError",
    "circt_parse_check",
    "emit_verilog",
    "to_verilog",
    "xdsl_to_text",
]

#: The ops this back end has evidence for: each was written as a standalone module,
#: printed by xDSL, re-parsed by CIRCT, and exported to SystemVerilog byte-identical
#: to the same module compiled without the xDSL detour. Per-op results are recorded
#: in ``docs/roundtrip-matrix.md``.
#:
#: Generators are expected to stay inside this set, and the tests assert it. That is
#: the whole basis for trusting emitted RTL without re-verifying every design:
#: ``seq.firreg`` is deliberately absent (xDSL 0.69.0 has no definition for it), so
#: an emitter reaching for it would be flagged rather than silently failing later.
VERIFIED_OPS = frozenset(
    {
        "hw.module",
        "hw.output",
        "hw.constant",
        "hw.instance",
        "comb.add",
        "comb.sub",
        "comb.mul",
        "comb.shru",
        "comb.shrs",
        "comb.concat",
        "comb.extract",
        "comb.replicate",
        "comb.icmp",
        "comb.xor",
        "comb.and",
        "comb.or",
        "comb.mux",
        "seq.compreg",
    }
)

#: Passes that must run before ExportVerilog.
#:
#: ``seq.compreg`` / ``seq.firreg`` are not directly exportable; ``lower-seq-to-sv``
#: turns them into ``sv.reg`` + ``sv.alwaysff``, which is what becomes ``always_ff``
#: in the output. Combinational ``comb`` ops and structural ``hw`` ops export as-is.
LOWER_TO_SV_PIPELINE = "builtin.module(lower-seq-to-sv)"

#: Attribute CIRCT reads to configure ExportVerilog.
LOWERING_OPTIONS_ATTR = "circt.loweringOptions"

#: Suppress the ``// -:12:5`` trailing comments ExportVerilog otherwise attaches to
#: every emitted line. Those encode *MLIR* line/column numbers, which are noise in
#: RTL: they mean nothing to Verilator or Yosys, and they make the output depend on
#: incidental formatting of the input. Turning them off also makes byte-comparison
#: of two emissions a meaningful equivalence check.
NO_LOCATION_COMMENTS = "locationInfoStyle=none"


class CirctError(RuntimeError):
    """CIRCT rejected the input, or failed while lowering or exporting it."""


def circt_parse_check(module_text: str) -> None:
    """Parse ``module_text`` with CIRCT and discard the result.

    Raises :class:`CirctError` if CIRCT will not accept the text. Used by the
    round-trip probe, where parsing *is* the measurement.
    """
    with ir.Context() as ctx, ir.Location.unknown():
        circt.register_dialects(ctx)
        try:
            ir.Module.parse(module_text)
        except Exception as exc:  # noqa: BLE001 - MLIRError is not a stable public type
            raise CirctError(str(exc)) from exc


def emit_verilog(module_text: str, *, split: bool = False, location_comments: bool = False) -> str:
    """Compile MLIR text in the ``hw``/``comb``/``seq`` dialects to SystemVerilog.

    Args:
        module_text: A complete MLIR module. Implicit top-level modules are fine.
        split: When false, return CIRCT's single-blob export. When true, run
            CIRCT's *split* export, which emits one file per hardware module,
            and return those files concatenated in a deterministic order, each
            preceded by a ``// ----- <filename>`` banner. The return type stays
            ``str`` either way; the banners are what make the file boundaries
            recoverable by the caller.
        location_comments: Keep ExportVerilog's trailing MLIR source-location
            comments. Off by default; see :data:`NO_LOCATION_COMMENTS`. Only set
            this when debugging the lowering itself.

    Raises:
        CirctError: if parsing, lowering, or export fails.
    """
    with ir.Context() as ctx, ir.Location.unknown():
        circt.register_dialects(ctx)

        try:
            module = ir.Module.parse(module_text)
        except Exception as exc:  # noqa: BLE001
            raise CirctError(f"CIRCT failed to parse the input MLIR:\n{exc}") from exc

        if not location_comments:
            module.operation.attributes[LOWERING_OPTIONS_ATTR] = ir.StringAttr.get(
                NO_LOCATION_COMMENTS
            )

        try:
            passmanager.PassManager.parse(LOWER_TO_SV_PIPELINE).run(module.operation)
        except Exception as exc:  # noqa: BLE001
            raise CirctError(f"CIRCT failed to run {LOWER_TO_SV_PIPELINE!r}:\n{exc}") from exc

        if not split:
            buf = io.StringIO()
            try:
                circt.export_verilog(module, buf)
            except Exception as exc:  # noqa: BLE001
                raise CirctError(f"CIRCT failed to export Verilog:\n{exc}") from exc
            return buf.getvalue()

        with tempfile.TemporaryDirectory(prefix="lutc-split-") as tmp:
            try:
                circt.export_split_verilog(module, tmp)
            except Exception as exc:  # noqa: BLE001
                raise CirctError(f"CIRCT failed to export split Verilog:\n{exc}") from exc
            parts = []
            for path in sorted(Path(tmp).iterdir()):
                if path.suffix not in (".sv", ".v"):
                    continue
                parts.append(f"// ----- {path.name}\n{path.read_text()}")
            return "\n".join(parts)


def xdsl_to_text(xdsl_module: ModuleOp) -> str:
    """Print an xDSL ``ModuleOp`` to MLIR text.

    Kept separate from :func:`to_verilog` so the round-trip probe can inspect the
    exact text xDSL produces without also compiling it.
    """
    from xdsl.printer import Printer

    buf = io.StringIO()
    Printer(stream=buf).print_op(xdsl_module)
    return buf.getvalue()


def to_verilog(
    xdsl_module: ModuleOp, *, split: bool = False, location_comments: bool = False
) -> str:
    """Compile an xDSL ``ModuleOp`` to SystemVerilog by printing it and handing
    the text to CIRCT.

    This is the xDSL-facing entry point. It exists to make the hand-off explicit:
    the only thing that crosses from xDSL to CIRCT is MLIR text.
    """
    return emit_verilog(xdsl_to_text(xdsl_module), split=split, location_comments=location_comments)
