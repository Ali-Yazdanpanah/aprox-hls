"""Compiler-level operation, schedule, and FPGA target descriptions.

Semantic objects describe the function that must be preserved. Schedule objects
describe one legal hardware realization of that function. Keeping these apart
lets later search passes change chunking, memory residency, implementation, and
pipeline cuts without rebuilding or mutating the model description.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from math import ceil
from typing import Any

__all__ = [
    "ARTIX7_200T",
    "ZCU102_TARGET_DESCRIPTION",
    "ComputeStyle",
    "FfnOp",
    "FfnSchedule",
    "MemoryPlan",
    "MemoryResidency",
    "ProjectionOp",
    "ProjectionSchedule",
    "QkvOp",
    "QkvSchedule",
    "ResourceBudget",
    "TargetDescription",
]


def _positive(name: str, value: int | float) -> None:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")


class ComputeStyle(str, Enum):
    ARITHMETIC = "arithmetic"
    SHARED_TABLE = "shared_table"


class MemoryResidency(str, Enum):
    BRAM = "bram"
    LUT_ROM = "lut_rom"
    EXTERNAL = "external"


@dataclass(frozen=True)
class ResourceBudget:
    """Physical limits in the units reported by FPGA tools."""

    luts: int
    flip_flops: int
    dsps: int
    bram_tiles: float
    uram: int = 0

    def __post_init__(self) -> None:
        for name in ("luts", "flip_flops", "dsps", "bram_tiles"):
            _positive(name, getattr(self, name))
        if self.uram < 0:
            raise ValueError("uram cannot be negative")


@dataclass(frozen=True)
class TargetDescription:
    """Device resources plus clock and measurement constraints."""

    name: str
    part: str
    resources: ResourceBudget
    target_clock_ns: float
    max_tool_seconds: int = 7200

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.part.strip():
            raise ValueError("target name and part must not be empty")
        _positive("target_clock_ns", self.target_clock_ns)
        _positive("max_tool_seconds", self.max_tool_seconds)


ARTIX7_200T = TargetDescription(
    "Artix-7 XC7A200T",
    "xc7a200tfbg676-2",
    ResourceBudget(134_600, 269_200, 740, 365.0),
    4.0,
)
ZCU102_TARGET_DESCRIPTION = TargetDescription(
    "ZCU102 XCZU9EG",
    "xczu9eg-ffvb1156-2-e",
    ResourceBudget(274_080, 548_160, 2_520, 912.0),
    4.0,
)


@dataclass(frozen=True)
class ProjectionOp:
    """Semantic signed fixed-point projection ``y = W x``."""

    name: str
    inputs: int
    outputs: int
    activation_bits: int = 8
    weight_bits: int = 4
    accumulator_bits: int = 32

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("projection name must not be empty")
        for name in ("inputs", "outputs", "activation_bits", "weight_bits"):
            _positive(name, getattr(self, name))
        if self.accumulator_bits < self.activation_bits + self.weight_bits:
            raise ValueError("accumulator_bits must hold one signed product")

    @property
    def weight_bits_total(self) -> int:
        return self.inputs * self.outputs * self.weight_bits


@dataclass(frozen=True)
class FfnOp:
    """Semantic two-projection FFN shape."""

    name: str
    model_width: int
    hidden_width: int
    output_width: int | None = None
    activation: str = "gelu"
    activation_bits: int = 8
    weight_bits: int = 4
    accumulator_bits: int = 32

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.activation.strip():
            raise ValueError("FFN name and activation must not be empty")
        _positive("model_width", self.model_width)
        _positive("hidden_width", self.hidden_width)
        if self.output_width is not None:
            _positive("output_width", self.output_width)

    @property
    def up(self) -> ProjectionOp:
        return ProjectionOp(
            f"{self.name}.up",
            self.model_width,
            self.hidden_width,
            self.activation_bits,
            self.weight_bits,
            self.accumulator_bits,
        )

    @property
    def down(self) -> ProjectionOp:
        width = self.model_width if self.output_width is None else self.output_width
        return ProjectionOp(
            f"{self.name}.down",
            self.hidden_width,
            width,
            self.activation_bits,
            self.weight_bits,
            self.accumulator_bits,
        )


@dataclass(frozen=True)
class QkvOp:
    """Three fixed-weight projections consuming the same activation vector."""

    name: str
    inputs: int
    outputs: int
    activation_bits: int = 8
    weight_bits: int = 4
    accumulator_bits: int = 32

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("QKV name must not be empty")
        # Reuse ProjectionOp's width validation as the semantic contract.
        _ = self.q

    def projection(self, component: str) -> ProjectionOp:
        if component not in ("q", "k", "v"):
            raise ValueError(f"unknown QKV component {component!r}")
        return ProjectionOp(
            f"{self.name}.{component}",
            self.inputs,
            self.outputs,
            self.activation_bits,
            self.weight_bits,
            self.accumulator_bits,
        )

    @property
    def q(self) -> ProjectionOp:
        return self.projection("q")

    @property
    def k(self) -> ProjectionOp:
        return self.projection("k")

    @property
    def v(self) -> ProjectionOp:
        return self.projection("v")


@dataclass(frozen=True)
class MemoryPlan:
    """One projection's weight storage and read interface."""

    residency: MemoryResidency
    banks: int = 1
    read_ports_per_bank: int = 1
    double_buffered: bool = False

    def __post_init__(self) -> None:
        _positive("banks", self.banks)
        _positive("read_ports_per_bank", self.read_ports_per_bank)
        if self.residency is not MemoryResidency.EXTERNAL and self.double_buffered:
            raise ValueError("double buffering is only meaningful for external weights")


@dataclass(frozen=True)
class ProjectionSchedule:
    """One implementation choice bound by name to a semantic projection."""

    operation: str
    chunk_inputs: int
    style: ComputeStyle
    memory: MemoryPlan
    table_group: int = 1
    pipeline_stages: int = 0

    def __post_init__(self) -> None:
        if not self.operation.strip():
            raise ValueError("scheduled operation name must not be empty")
        _positive("chunk_inputs", self.chunk_inputs)
        _positive("table_group", self.table_group)
        if not 0 <= self.pipeline_stages <= 3:
            raise ValueError("pipeline_stages must be between zero and three")
        if self.style is ComputeStyle.ARITHMETIC and self.table_group != 1:
            raise ValueError("table_group only applies to shared-table schedules")
        if self.table_group > self.chunk_inputs:
            raise ValueError("table_group cannot exceed chunk_inputs")

    def validate(self, op: ProjectionOp) -> None:
        if self.operation != op.name:
            raise ValueError(f"schedule names {self.operation!r}, but operation is {op.name!r}")
        if op.inputs % self.chunk_inputs:
            raise ValueError(
                f"{op.name}: {op.inputs} inputs are not divisible by chunk {self.chunk_inputs}"
            )
        if self.style is ComputeStyle.SHARED_TABLE and self.chunk_inputs % self.table_group:
            raise ValueError("table_group must divide chunk_inputs")

    def cycles(self, op: ProjectionOp) -> int:
        self.validate(op)
        return op.inputs // self.chunk_inputs + self.pipeline_stages

    def weight_word_bits(self, op: ProjectionOp) -> int:
        self.validate(op)
        return op.outputs * self.chunk_inputs * op.weight_bits

    def memory_depth(self, op: ProjectionOp) -> int:
        self.validate(op)
        return op.inputs // self.chunk_inputs

    def bits_per_bank(self, op: ProjectionOp) -> int:
        self.validate(op)
        return ceil(op.weight_bits_total / self.memory.banks)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["style"] = self.style.value
        value["memory"]["residency"] = self.memory.residency.value
        return value


@dataclass(frozen=True)
class FfnSchedule:
    """Schedule choices for both projections of one semantic FFN."""

    operation: str
    up: ProjectionSchedule
    down: ProjectionSchedule
    overlap_projections: bool = False

    def validate(self, op: FfnOp) -> None:
        if self.operation != op.name:
            raise ValueError(f"schedule names {self.operation!r}, but FFN is {op.name!r}")
        self.up.validate(op.up)
        self.down.validate(op.down)

    def cycles(self, op: FfnOp) -> int:
        self.validate(op)
        up_cycles, down_cycles = self.up.cycles(op.up), self.down.cycles(op.down)
        return max(up_cycles, down_cycles) if self.overlap_projections else up_cycles + down_cycles

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "up": self.up.to_dict(),
            "down": self.down.to_dict(),
            "overlap_projections": self.overlap_projections,
        }


@dataclass(frozen=True)
class QkvSchedule:
    """Aligned schedules for a fused Q/K/V projection block."""

    operation: str
    q: ProjectionSchedule
    k: ProjectionSchedule
    v: ProjectionSchedule

    def validate(self, op: QkvOp) -> None:
        if self.operation != op.name:
            raise ValueError(f"schedule names {self.operation!r}, but QKV is {op.name!r}")
        for component, schedule in (("q", self.q), ("k", self.k), ("v", self.v)):
            schedule.validate(op.projection(component))
        latencies = {self.q.pipeline_stages, self.k.pipeline_stages, self.v.pipeline_stages}
        if len(latencies) != 1:
            raise ValueError("fused QKV outputs must have equal pipeline stages")

    def cycles(self, op: QkvOp) -> int:
        self.validate(op)
        return max(self.q.cycles(op.q), self.k.cycles(op.k), self.v.cycles(op.v))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "q": self.q.to_dict(),
            "k": self.k.to_dict(),
            "v": self.v.to_dict(),
        }
