from __future__ import annotations

from pathlib import Path

import pytest

from lutc.tools import toolchain

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def build_root() -> Path:
    """Generated Verilog and Verilator objects for the test suite (gitignored)."""
    path = REPO_ROOT / "build-sim"
    path.mkdir(exist_ok=True)
    return path


@pytest.fixture(scope="session")
def tools():
    return toolchain()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip, rather than fail, when an external tool is not installed."""
    tc = toolchain()
    if item.get_closest_marker("needs_verilator") and not tc.has_verilator:
        pytest.skip("verilator not available (set LUTC_VERILATOR / LUTC_TOOL_WRAPPER)")
    if item.get_closest_marker("needs_yosys") and not tc.has_yosys:
        pytest.skip("yosys not available (set LUTC_YOSYS / LUTC_TOOL_WRAPPER)")
