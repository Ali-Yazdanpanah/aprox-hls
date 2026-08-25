"""Research utilities for mapping GEMMs onto registered matmul tiles.

The generated hardware is deliberately only a *registered tile kernel*: all
operands are presented as flat ports and one tile result is registered after a
combinational multiply/reduce network.  It is not a complete accelerator and
does not contain DDR interfaces, address generators, edge masking, an
accumulator across K tiles, or a scheduling FSM.  :func:`estimate_schedule`
models that missing system-level machinery analytically.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.matmul import MatmulSpec, generate_matmul_mlir

__all__ = [
    "FPGATarget",
    "GemmWorkload",
    "ResourceEstimate",
    "TINYBERT_GEMMS",
    "TINYBERT_WORKLOADS",
    "TrafficEstimate",
    "Target",
    "ZCU102",
    "ZCU102_TARGET",
    "ScheduleEstimate",
    "TileShape",
    "TinyBERTGemm",
    "TinyBertGemm",
    "enumerate_design_space",
    "estimate_resources",
    "estimate_schedule",
    "estimate_traffic",
    "generate_tile_hardware_mlir",
    "generate_tile_mlir",
    "generate_tiled_mlir",
    "tiled_gemm",
]

_BRAM36_BITS = 36 * 1024


def _positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class Target:
    """FPGA resource envelope used by design-space exploration.

    Defaults describe the AMD/Xilinx ZCU102's XCZU9EG device.
    """

    name: str = "ZCU102"
    part: str = "xczu9eg-ffvb1156-2-e"
    luts: int = 274_080
    dsps: int = 2_520
    bram36: int = 912

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if not self.part.strip():
            raise ValueError("part must not be empty")
        for field in ("luts", "dsps", "bram36"):
            _positive(field, getattr(self, field))

    @property
    def lut_count(self) -> int:
        return self.luts

    @property
    def dsp_count(self) -> int:
        return self.dsps

    @property
    def bram36_count(self) -> int:
        return self.bram36


ZCU102 = Target()
FPGATarget = Target
ZCU102_TARGET = ZCU102


@dataclass(frozen=True)
class TileShape:
    """Shape and arithmetic widths of one registered hardware tile."""

    m: int
    k: int
    n: int
    a_width: int = 8
    b_width: int = 8
    acc_width: int = 32

    def __post_init__(self) -> None:
        for name in ("m", "k", "n"):
            _positive(name, getattr(self, name))
        if self.a_width not in (4, 8):
            raise ValueError(f"a_width must be 4 or 8, got {self.a_width}")
        if self.b_width not in (4, 8):
            raise ValueError(f"b_width must be 4 or 8, got {self.b_width}")
        if self.acc_width < self.a_width + self.b_width:
            raise ValueError("acc_width must hold one exact signed product")

    @property
    def tile_m(self) -> int:
        return self.m

    @property
    def tile_k(self) -> int:
        return self.k

    @property
    def tile_n(self) -> int:
        return self.n

    @property
    def multipliers(self) -> int:
        """Number of parallel multipliers emitted by the registered kernel."""
        return self.m * self.k * self.n

    @property
    def dsp_count(self) -> int:
        """Conservative DSP estimate (one DSP per multiplier)."""
        return self.multipliers

    @property
    def buffer_bits(self) -> int:
        """Bits for one A tile, one B tile, and one output/partial-sum tile."""
        return (
            self.m * self.k * self.a_width
            + self.k * self.n * self.b_width
            + self.m * self.n * self.acc_width
        )

    @property
    def bram36_count(self) -> int:
        """Lower-bound BRAM36 estimate for single-buffered tile storage."""
        return ceil(self.buffer_bits / _BRAM36_BITS)

    @property
    def matmul_spec(self) -> MatmulSpec:
        return MatmulSpec(
            self.m,
            self.k,
            self.n,
            a_width=self.a_width,
            b_width=self.b_width,
            acc_width=self.acc_width,
        )


@dataclass(frozen=True)
class GemmWorkload:
    """One row-major integer GEMM to be tiled."""

    name: str
    m: int
    k: int
    n: int
    activation_bits: int = 8
    weight_bits: int = 8
    accumulator_bits: int = 32

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must not be empty")
        for field in ("m", "k", "n"):
            _positive(field, getattr(self, field))
        if self.activation_bits not in (4, 8):
            raise ValueError(f"activation_bits must be 4 or 8, got {self.activation_bits}")
        if self.weight_bits not in (4, 8):
            raise ValueError(f"weight_bits must be 4 or 8, got {self.weight_bits}")
        if self.accumulator_bits < self.activation_bits + self.weight_bits:
            raise ValueError("accumulator_bits must hold one exact signed product")

    @property
    def macs(self) -> int:
        return self.m * self.k * self.n


# Common TinyBERT-4L/312 hidden-size projections for sequence length 128.  Q,
# K, and V are fused along N in the first workload.
TINYBERT_WORKLOADS = (
    GemmWorkload("attention_qkv", 128, 312, 936),
    GemmWorkload("attention_output", 128, 312, 312),
    GemmWorkload("ffn_expand", 128, 312, 1200),
    GemmWorkload("ffn_project", 128, 1200, 312),
)

# Compatibility spellings for the workload-specific name.
TINYBERT_GEMMS = TINYBERT_WORKLOADS
TinyBERTGemm = GemmWorkload
TinyBertGemm = GemmWorkload


def _packed_bytes(elements: int, width: int) -> int:
    return ceil(elements * width / 8)


@dataclass(frozen=True)
class ResourceEstimate:
    """Conservative resources for a tile datapath plus tile-sized storage."""

    luts: int
    dsps: int
    bram36: int
    buffer_bits: int

    def fits(self, target: Target = ZCU102) -> bool:
        return (
            self.luts <= target.luts and self.dsps <= target.dsps and self.bram36 <= target.bram36
        )

    @property
    def lut_count(self) -> int:
        return self.luts

    @property
    def dsp_count(self) -> int:
        return self.dsps

    @property
    def bram36_count(self) -> int:
        return self.bram36


@dataclass(frozen=True)
class TrafficEstimate:
    """Useful off-chip bytes for the analytical tiled schedule."""

    a_bytes: int
    b_bytes: int
    c_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.a_bytes + self.b_bytes + self.c_bytes

    @property
    def ddr_bytes(self) -> int:
        return self.total_bytes


@dataclass(frozen=True)
class ScheduleEstimate:
    """Analytical loop-tiling estimate; not a generated DDR/FSM implementation."""

    workload: GemmWorkload
    tile: TileShape
    m_tiles: int
    k_tiles: int
    n_tiles: int
    cycles: int
    macs: int
    padded_macs: int
    traffic: TrafficEstimate
    resources: ResourceEstimate

    @property
    def tile_invocations(self) -> int:
        return self.m_tiles * self.k_tiles * self.n_tiles

    @property
    def mac_utilization(self) -> float:
        return self.macs / self.padded_macs

    @property
    def arithmetic_intensity(self) -> float:
        return self.macs / self.ddr_bytes

    @property
    def ddr_bytes(self) -> int:
        return self.traffic.total_bytes

    @property
    def lut_count(self) -> int:
        return self.resources.luts

    @property
    def dsp_count(self) -> int:
        return self.resources.dsps

    @property
    def bram36_count(self) -> int:
        return self.resources.bram36


def _check_widths(workload: GemmWorkload, tile: TileShape) -> None:
    if workload.activation_bits != tile.a_width:
        raise ValueError(
            f"workload uses A{workload.activation_bits}, but tile uses A{tile.a_width}"
        )
    if workload.weight_bits != tile.b_width:
        raise ValueError(f"workload uses W{workload.weight_bits}, but tile uses W{tile.b_width}")
    if workload.accumulator_bits > tile.acc_width:
        raise ValueError(
            f"workload needs accumulator width {workload.accumulator_bits}, "
            f"but tile only has {tile.acc_width}"
        )


def estimate_resources(tile: TileShape) -> ResourceEstimate:
    """Estimate one fully parallel registered tile.

    Each generated ``comb.mul`` is conservatively charged as one DSP.  LUTs
    count the explicit accumulator-width adder tree only; routing and control
    are device/tool dependent.  BRAM36 is a lower bound for a packed A tile,
    B tile, and output/partial-sum tile.  The generated MLIR itself has ports
    and registers, not inferred BRAMs.
    """
    return ResourceEstimate(
        luts=tile.m * tile.n * (tile.k - 1) * tile.acc_width,
        dsps=tile.multipliers,
        bram36=tile.bram36_count,
        buffer_bits=tile.buffer_bits,
    )


def estimate_traffic(workload: GemmWorkload, tile: TileShape) -> TrafficEstimate:
    """Estimate useful DDR traffic, including dense packing of each edge tile."""
    _check_widths(workload, tile)
    mt = ceil(workload.m / tile.m)
    nt = ceil(workload.n / tile.n)

    a_once = sum(
        _packed_bytes(min(tile.m, workload.m - m0) * min(tile.k, workload.k - k0), tile.a_width)
        for m0 in range(0, workload.m, tile.m)
        for k0 in range(0, workload.k, tile.k)
    )
    b_once = sum(
        _packed_bytes(min(tile.k, workload.k - k0) * min(tile.n, workload.n - n0), tile.b_width)
        for k0 in range(0, workload.k, tile.k)
        for n0 in range(0, workload.n, tile.n)
    )
    c_bytes = sum(
        _packed_bytes(
            min(tile.m, workload.m - m0) * min(tile.n, workload.n - n0),
            tile.acc_width,
        )
        for m0 in range(0, workload.m, tile.m)
        for n0 in range(0, workload.n, tile.n)
    )
    return TrafficEstimate(a_bytes=nt * a_once, b_bytes=mt * b_once, c_bytes=c_bytes)


def estimate_schedule(workload: GemmWorkload, tile: TileShape) -> ScheduleEstimate:
    """Estimate an M/K/N tiled schedule around the registered tile kernel.

    One tile invocation per idealized cycle is assumed.  A is reloaded for each
    N tile and B for each M tile; partial sums remain on-chip across K, and C is
    written once.  DDR values count useful edge data (W4 is densely packed), not
    padded port bits.  Controller, memory latency, and bandwidth stalls are
    intentionally outside this estimate.
    """
    _check_widths(workload, tile)

    mt = ceil(workload.m / tile.m)
    kt = ceil(workload.k / tile.k)
    nt = ceil(workload.n / tile.n)
    invocations = mt * kt * nt
    padded_macs = invocations * tile.m * tile.k * tile.n

    return ScheduleEstimate(
        workload=workload,
        tile=tile,
        m_tiles=mt,
        k_tiles=kt,
        n_tiles=nt,
        cycles=invocations,
        macs=workload.macs,
        padded_macs=padded_macs,
        traffic=estimate_traffic(workload, tile),
        resources=estimate_resources(tile),
    )


def tiled_gemm(
    a: ArrayLike,
    b: ArrayLike,
    tile: TileShape,
) -> NDArray[np.int64]:
    """Compute ``A @ B`` by M/K/N tiles with NumPy ``int64`` accumulation.

    Inputs are checked as signed W8 activations and signed W4/W8 weights.
    Edge tiles are naturally smaller; unlike the hardware ports, they need no
    padding.  Casting before each matmul guarantees NumPy's int64 accumulation
    semantics instead of the narrow input dtype's accumulation semantics.
    """
    lhs = np.asarray(a)
    rhs = np.asarray(b)
    if lhs.ndim != 2 or rhs.ndim != 2:
        raise ValueError("a and b must both be rank-2 arrays")
    if lhs.shape[1] != rhs.shape[0]:
        raise ValueError(f"incompatible GEMM shapes {lhs.shape} and {rhs.shape}")
    if not np.issubdtype(lhs.dtype, np.integer) or not np.issubdtype(rhs.dtype, np.integer):
        raise TypeError("a and b must contain integers")

    a_min, a_max = -(1 << (tile.a_width - 1)), (1 << (tile.a_width - 1)) - 1
    b_min, b_max = -(1 << (tile.b_width - 1)), (1 << (tile.b_width - 1)) - 1
    if lhs.size and (int(lhs.min()) < a_min or int(lhs.max()) > a_max):
        raise ValueError(f"a values must fit signed W{tile.a_width}")
    if rhs.size and (int(rhs.min()) < b_min or int(rhs.max()) > b_max):
        raise ValueError(f"b values must fit signed W{tile.b_width}")

    m, k = lhs.shape
    n = rhs.shape[1]
    out = np.zeros((m, n), dtype=np.int64)
    for m0 in range(0, m, tile.m):
        for n0 in range(0, n, tile.n):
            block = out[m0 : m0 + tile.m, n0 : n0 + tile.n]
            for k0 in range(0, k, tile.k):
                a_block = lhs[m0 : m0 + tile.m, k0 : k0 + tile.k].astype(np.int64, copy=False)
                b_block = rhs[k0 : k0 + tile.k, n0 : n0 + tile.n].astype(np.int64, copy=False)
                block += a_block @ b_block
    return out


def generate_tile_hardware_mlir(tile: TileShape) -> str:
    """Generate the registered tile kernel through the verified matmul path.

    The result has flat A/B/C ports and one output register.  It is not a full
    tiled DDR/FSM engine; software or separate control hardware must schedule
    tiles, mask edges, and accumulate across K.
    """
    return generate_matmul_mlir(tile.matmul_spec)


generate_tile_mlir = generate_tile_hardware_mlir
generate_tiled_mlir = generate_tile_hardware_mlir


def enumerate_design_space(
    workload: GemmWorkload,
    *,
    m_tiles: Iterable[int] = (1, 2, 4, 8),
    k_tiles: Iterable[int] = (1, 2, 4, 8, 16),
    n_tiles: Iterable[int] = (1, 2, 4, 8),
    target: Target = ZCU102,
    lut_budget: int | None = None,
    dsp_budget: int | None = None,
    bram36_budget: int | None = None,
    acc_width: int | None = None,
) -> list[ScheduleEstimate]:
    """Enumerate and rank registered tile kernels fitting ``target``.

    Explicit budgets may tighten or override the corresponding target limit.
    """
    lut_limit = target.luts if lut_budget is None else lut_budget
    dsp_limit = target.dsps if dsp_budget is None else dsp_budget
    bram36_limit = target.bram36 if bram36_budget is None else bram36_budget
    for name, value in (
        ("lut_budget", lut_limit),
        ("dsp_budget", dsp_limit),
        ("bram36_budget", bram36_limit),
    ):
        _positive(name, value)
    accumulator_width = workload.accumulator_bits if acc_width is None else acc_width
    candidates: list[ScheduleEstimate] = []
    for tm, tk, tn in product(m_tiles, k_tiles, n_tiles):
        tile = TileShape(
            tm,
            tk,
            tn,
            a_width=workload.activation_bits,
            b_width=workload.weight_bits,
            acc_width=accumulator_width,
        )
        resources = estimate_resources(tile)
        if (
            resources.luts <= lut_limit
            and resources.dsps <= dsp_limit
            and resources.bram36 <= bram36_limit
        ):
            candidates.append(estimate_schedule(workload, tile))
    return sorted(
        candidates,
        key=lambda item: (
            item.cycles,
            item.ddr_bytes,
            item.dsp_count,
            item.bram36_count,
            item.tile.m,
            item.tile.k,
            item.tile.n,
        ),
    )
