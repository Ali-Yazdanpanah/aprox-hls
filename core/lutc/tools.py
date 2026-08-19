"""Locating and invoking the external EDA tools.

Verilator and Yosys are ordinary executables, but this project has to run in two
shapes: natively on Linux (including CI), and from a Windows checkout driving
Linux binaries through WSL. Both are handled by the same three environment
variables rather than by branching on ``sys.platform``:

``LUTC_VERILATOR`` / ``LUTC_YOSYS``
    Path to the binary *as the tool environment sees it*. When a wrapper is in
    use that is a WSL path, not a Windows one.
``LUTC_TOOL_WRAPPER``
    An argv prefix, e.g. ``wsl -d Ubuntu -e``. Empty on Linux and in CI.

When the wrapper starts with ``wsl``, Windows paths handed to the tools are
rewritten to ``/mnt/<drive>/...``. Commands are otherwise run with ``cwd`` set to
the build directory and relative filenames, which avoids most translation.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path

__all__ = ["Toolchain", "ToolError", "toolchain"]


class ToolError(RuntimeError):
    """An external tool failed. Carries the tool's own output."""

    def __init__(self, tool: str, argv: list[str], proc: subprocess.CompletedProcess[str]):
        self.tool = tool
        self.argv = argv
        self.proc = proc
        tail = (proc.stdout or "") + (proc.stderr or "")
        super().__init__(
            f"{tool} exited {proc.returncode}\n"
            f"  command: {' '.join(argv)}\n"
            f"--- output ---\n{tail.strip()}"
        )


@dataclass(frozen=True)
class Toolchain:
    verilator: str
    yosys: str
    wrapper: tuple[str, ...]

    @classmethod
    def from_env(cls) -> Toolchain:
        wrapper = tuple(shlex.split(os.environ.get("LUTC_TOOL_WRAPPER", "")))
        return cls(
            verilator=os.environ.get("LUTC_VERILATOR") or "verilator",
            yosys=os.environ.get("LUTC_YOSYS") or "yosys",
            wrapper=wrapper,
        )

    @property
    def translates_paths(self) -> bool:
        return bool(self.wrapper) and Path(self.wrapper[0]).stem.lower() == "wsl"

    def guest_path(self, path: Path | str) -> str:
        """Render ``path`` the way the tool environment will see it."""
        path = Path(path)
        if not self.translates_paths:
            return str(path)
        resolved = path.resolve()
        drive = resolved.drive.rstrip(":")
        if not drive:
            return resolved.as_posix()
        rest = resolved.as_posix()[len(resolved.drive) :].lstrip("/")
        return f"/mnt/{drive.lower()}/{rest}"

    def argv(self, tool: str, *args: str) -> list[str]:
        return [*self.wrapper, tool, *args]

    def run(
        self, tool: str, *args: str, cwd: Path | None = None, timeout: int = 1800
    ) -> subprocess.CompletedProcess[str]:
        """Run a tool, raising :class:`ToolError` on a non-zero exit."""
        argv = self.argv(tool, *args)
        proc = subprocess.run(  # noqa: S603 - argv is constructed, never shell-parsed
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise ToolError(tool, argv, proc)
        return proc

    def available(self, tool: str) -> bool:
        """Whether ``tool`` can actually be executed, probed once per process."""
        return _probe(self.wrapper, tool)

    @property
    def has_verilator(self) -> bool:
        return self.available(self.verilator)

    @property
    def has_yosys(self) -> bool:
        return self.available(self.yosys)


@cache
def _probe(wrapper: tuple[str, ...], tool: str) -> bool:
    if not wrapper and shutil.which(tool) is None and not Path(tool).exists():
        return False
    try:
        proc = subprocess.run(  # noqa: S603
            [*wrapper, tool, "--version"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


@cache
def toolchain() -> Toolchain:
    """The process-wide toolchain, read from the environment once."""
    return Toolchain.from_env()
