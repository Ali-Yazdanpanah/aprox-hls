"""Analytical resource, traffic, and scheduling models for streamed BERT.

The models are deterministic planning tools, not post-route predictions.  Bytes
are packed bytes, operations count a multiply and add separately, and all DDR
bandwidth values are deliberately configurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

BITS_PER_BYTE = 8
BRAM36_BITS = 36 * 1024
MIB = 1024**2
GIB = 1024**3


def _positive(name: str, value: int | float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class FPGAResources:
    """Programmable-logic resources available on a device."""

    name: str
    luts: int
    flip_flops: int
    bram36: int
    uram: int
    dsps: int

    def __post_init__(self) -> None:
        for name in ("luts", "flip_flops", "bram36", "dsps"):
            _positive(name, getattr(self, name))
        if self.uram < 0:
            raise ValueError("uram cannot be negative")


# XCZU9EG resources fitted to the ZCU102 board. Unlike several neighbouring
# UltraScale+ devices, the ZU9EG has no UltraRAM; its 32.1 Mbit of on-chip
# memory is entirely BRAM.
ZCU102 = FPGAResources("XCZU9EG (ZCU102)", 274_080, 548_160, 912, 0, 2_520)


@dataclass(frozen=True)
class ResourceUsage:
    """Estimated implementation use; zero is valid for an unused resource."""

    luts: int = 0
    flip_flops: int = 0
    bram36: int = 0
    uram: int = 0
    dsps: int = 0

    def __post_init__(self) -> None:
        for name in ("luts", "flip_flops", "bram36", "uram", "dsps"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class ResourceEnvelope:
    device: FPGAResources
    usage: ResourceUsage
    fits: bool
    violations: tuple[str, ...]

    def utilization(self, resource: str) -> float:
        if resource not in ("luts", "flip_flops", "bram36", "uram", "dsps"):
            raise ValueError(f"unknown resource {resource!r}")
        return getattr(self.usage, resource) / getattr(self.device, resource)


def check_resource_envelope(
    usage: ResourceUsage, device: FPGAResources = ZCU102
) -> ResourceEnvelope:
    """Compare an estimate against physical device counts."""

    names = ("luts", "flip_flops", "bram36", "uram", "dsps")
    violations = tuple(name for name in names if getattr(usage, name) > getattr(device, name))
    return ResourceEnvelope(device, usage, not violations, violations)


@dataclass(frozen=True)
class DDRMemory:
    """One external DDR pool and its conservative sustained bandwidth."""

    name: str
    capacity_bytes: int
    peak_bandwidth_bytes_per_s: float
    efficiency: float = 0.5
    request_latency_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name cannot be empty")
        _positive("capacity_bytes", self.capacity_bytes)
        _positive("peak_bandwidth_bytes_per_s", self.peak_bandwidth_bytes_per_s)
        if not 0 < self.efficiency <= 1:
            raise ValueError("efficiency must be in (0, 1]")
        if self.request_latency_s < 0:
            raise ValueError("request_latency_s cannot be negative")

    @property
    def effective_bandwidth_bytes_per_s(self) -> float:
        return self.peak_bandwidth_bytes_per_s * self.efficiency

    def can_fit(self, byte_count: int) -> bool:
        if byte_count < 0:
            raise ValueError("byte_count cannot be negative")
        return byte_count <= self.capacity_bytes

    def transfer_seconds(self, byte_count: int) -> float:
        if byte_count < 0:
            raise ValueError("byte_count cannot be negative")
        if byte_count == 0:
            return 0.0
        return self.request_latency_s + byte_count / self.effective_bandwidth_bytes_per_s


@dataclass(frozen=True)
class ZCU102Memory:
    """The board's independent PS and PL-attached DDR capacity model."""

    ps: DDRMemory
    pl: DDRMemory

    @classmethod
    def conservative(
        cls,
        *,
        ps_effective_bandwidth_bytes_per_s: float = 4.0e9,
        pl_effective_bandwidth_bytes_per_s: float = 2.0e9,
    ) -> ZCU102Memory:
        """Construct pools where the supplied values are already sustained rates."""

        return cls(
            DDRMemory("PS DDR4", 4 * GIB, ps_effective_bandwidth_bytes_per_s, 1.0),
            DDRMemory("PL DDR4", 512 * MIB, pl_effective_bandwidth_bytes_per_s, 1.0),
        )

    @property
    def total_capacity_bytes(self) -> int:
        return self.ps.capacity_bytes + self.pl.capacity_bytes


ZCU102_DDR = ZCU102Memory.conservative()


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    element_bits: int

    def __post_init__(self) -> None:
        if not self.name or not self.shape or any(size <= 0 for size in self.shape):
            raise ValueError("tensor name and dimensions must be non-empty and positive")
        _positive("element_bits", self.element_bits)

    @property
    def elements(self) -> int:
        result = 1
        for size in self.shape:
            result *= size
        return result

    @property
    def bytes(self) -> int:
        return ceil(self.elements * self.element_bits / BITS_PER_BYTE)


@dataclass(frozen=True)
class BankedPingPongBuffer:
    """Equal banks alternating DMA producer and compute consumer ownership."""

    bank_bytes: int
    banks: int = 2

    def __post_init__(self) -> None:
        _positive("bank_bytes", self.bank_bytes)
        if self.banks < 2:
            raise ValueError("ping-pong buffering requires at least two banks")

    @property
    def total_bytes(self) -> int:
        return self.bank_bytes * self.banks

    @property
    def bram36_capacity_blocks(self) -> int:
        return ceil(self.total_bytes * BITS_PER_BYTE / BRAM36_BITS)

    def can_fit(self, value: Tensor | int) -> bool:
        byte_count = value.bytes if isinstance(value, Tensor) else value
        if byte_count < 0:
            raise ValueError("byte_count cannot be negative")
        return byte_count <= self.bank_bytes

    def bank_for(self, ordinal: int) -> int:
        if ordinal < 0:
            raise ValueError("ordinal cannot be negative")
        return ordinal % self.banks


@dataclass(frozen=True)
class StreamRequest:
    """Request-channel payload independent of a ready/valid transport."""

    tag: int
    address: int
    length_bytes: int
    write: bool = False
    end_of_stream: bool = False

    def __post_init__(self) -> None:
        if self.tag < 0 or self.address < 0:
            raise ValueError("tag and address cannot be negative")
        _positive("length_bytes", self.length_bytes)


@dataclass(frozen=True)
class StreamResponse:
    """Response beat correlated to a request by ``tag``."""

    tag: int
    accepted_bytes: int
    data: bytes = b""
    last: bool = True
    error: str | None = None

    def __post_init__(self) -> None:
        if self.tag < 0 or self.accepted_bytes < 0:
            raise ValueError("tag and accepted_bytes cannot be negative")
        if self.error is not None and not self.error:
            raise ValueError("error must be non-empty when present")


@dataclass(frozen=True)
class Traffic:
    weight_bytes: int
    activation_read_bytes: int
    activation_write_bytes: int
    scratch_bytes: int = 0

    @property
    def activation_bytes(self) -> int:
        return self.activation_read_bytes + self.activation_write_bytes

    @property
    def total_bytes(self) -> int:
        return self.weight_bytes + self.activation_bytes + self.scratch_bytes


@dataclass(frozen=True)
class TinyBERTLayer:
    """Packed encoder-layer model (TinyBERT-4 defaults)."""

    sequence: int = 128
    hidden: int = 312
    intermediate: int = 1_200
    heads: int = 12
    activation_bits: int = 8
    weight_bits: int = 8
    accumulator_bits: int = 32

    def __post_init__(self) -> None:
        for name in (
            "sequence",
            "hidden",
            "intermediate",
            "heads",
            "activation_bits",
            "weight_bits",
            "accumulator_bits",
        ):
            _positive(name, getattr(self, name))
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")

    @property
    def activation_bytes(self) -> int:
        return ceil(self.sequence * self.hidden * self.activation_bits / BITS_PER_BYTE)

    @property
    def linear_weight_parameters(self) -> int:
        return 4 * self.hidden**2 + 2 * self.hidden * self.intermediate

    @property
    def auxiliary_parameters(self) -> int:
        # Six linear biases plus gamma/beta for two layer-normalizations.
        return 9 * self.hidden + self.intermediate

    @property
    def weight_parameters(self) -> int:
        return self.linear_weight_parameters + self.auxiliary_parameters

    @property
    def weight_bytes(self) -> int:
        return ceil(self.weight_parameters * self.weight_bits / BITS_PER_BYTE)

    @property
    def operations(self) -> int:
        linear = 2 * self.sequence * self.linear_weight_parameters
        attention = 4 * self.sequence**2 * self.hidden
        return linear + attention

    def traffic(self, *, materialize_intermediates: bool = False) -> Traffic:
        scratch = 0
        if materialize_intermediates:
            elements = 3 * self.sequence * self.hidden + self.sequence * self.intermediate
            scratch = 2 * ceil(elements * self.activation_bits / BITS_PER_BYTE)
        return Traffic(self.weight_bytes, self.activation_bytes, self.activation_bytes, scratch)


@dataclass(frozen=True)
class AttentionStorage:
    full_score_bytes: int
    online_bytes: int

    @property
    def savings_bytes(self) -> int:
        return self.full_score_bytes - self.online_bytes

    @property
    def savings_ratio(self) -> float:
        return self.full_score_bytes / self.online_bytes


def attention_storage(layer: TinyBERTLayer) -> AttentionStorage:
    """Full score matrix versus linear online-softmax state and output accumulators."""

    scalar_state = layer.sequence * layer.heads * 2
    output_state = layer.sequence * layer.hidden
    online = ceil((scalar_state + output_state) * layer.accumulator_bits / BITS_PER_BYTE)
    full = ceil(
        layer.heads * layer.sequence**2 * layer.accumulator_bits / BITS_PER_BYTE
    )
    return AttentionStorage(full, online)


@dataclass(frozen=True)
class ModelEstimate:
    name: str
    layer: TinyBERTLayer
    layers: int

    def __post_init__(self) -> None:
        _positive("layers", self.layers)

    @property
    def weight_bytes(self) -> int:
        return self.layers * self.layer.weight_bytes

    @property
    def operations(self) -> int:
        return self.layers * self.layer.operations

    @property
    def traffic_bytes(self) -> int:
        return self.layers * self.layer.traffic().total_bytes

    def fits(self, memory: DDRMemory) -> bool:
        return memory.can_fit(self.weight_bytes + self.layer.activation_bytes)


def tinybert_estimate(sequence: int = 128) -> ModelEstimate:
    return ModelEstimate("TinyBERT-4", TinyBERTLayer(sequence=sequence), 4)


def extrapolate_bert_base(sequence: int = 128) -> ModelEstimate:
    """Extrapolate the same accounting assumptions to BERT-base dimensions."""

    return ModelEstimate(
        "BERT-base",
        TinyBERTLayer(sequence=sequence, hidden=768, intermediate=3_072, heads=12),
        12,
    )


@dataclass(frozen=True)
class RooflineEstimate:
    operations: int
    traffic_bytes: int
    compute_seconds: float
    bandwidth_seconds: float
    latency_seconds: float
    bottleneck: str

    @property
    def arithmetic_intensity(self) -> float:
        return self.operations / self.traffic_bytes


def estimate_roofline(
    operations: int,
    traffic_bytes: int,
    *,
    clock_hz: float,
    operations_per_cycle: float,
    memory: DDRMemory,
) -> RooflineEstimate:
    """Perfect-overlap roofline using sustained, not peak, DDR bandwidth."""

    for name, value in (
        ("operations", operations),
        ("traffic_bytes", traffic_bytes),
        ("clock_hz", clock_hz),
        ("operations_per_cycle", operations_per_cycle),
    ):
        _positive(name, value)
    compute = operations / (clock_hz * operations_per_cycle)
    bandwidth = memory.transfer_seconds(traffic_bytes)
    bottleneck = "compute" if compute >= bandwidth else "bandwidth"
    return RooflineEstimate(
        operations, traffic_bytes, compute, bandwidth, max(compute, bandwidth), bottleneck
    )


@dataclass(frozen=True)
class ScheduleEvent:
    name: str
    kind: str
    layer: int
    start_s: float
    end_s: float
    depends_on: tuple[str, ...] = ()
    bank: int | None = None
    byte_count: int = 0

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class EncoderSchedule:
    events: tuple[ScheduleEvent, ...]
    serial_seconds: float
    makespan_seconds: float

    @property
    def overlap_seconds(self) -> float:
        return self.serial_seconds - self.makespan_seconds

    @property
    def overlap_fraction(self) -> float:
        return self.overlap_seconds / self.serial_seconds

    def event(self, name: str) -> ScheduleEvent:
        for event in self.events:
            if event.name == name:
                return event
        raise KeyError(name)

    def dependencies_satisfied(self) -> bool:
        by_name = {event.name: event for event in self.events}
        return all(
            dependency in by_name and event.start_s >= by_name[dependency].end_s
            for event in self.events
            for dependency in event.depends_on
        )


def build_encoder_schedule(
    layer: TinyBERTLayer,
    *,
    layers: int = 4,
    clock_hz: float = 200e6,
    operations_per_cycle: float = 256.0,
    memory: DDRMemory = ZCU102_DDR.pl,
    weight_buffer: BankedPingPongBuffer | None = None,
) -> EncoderSchedule:
    """Schedule input/load, banked weight prefetch, compute, and output stores."""

    _positive("layers", layers)
    _positive("clock_hz", clock_hz)
    _positive("operations_per_cycle", operations_per_cycle)
    buffer = weight_buffer or BankedPingPongBuffer(layer.weight_bytes)
    if not buffer.can_fit(layer.weight_bytes):
        raise ValueError("one layer's weights do not fit in a ping-pong bank")

    activation_time = memory.transfer_seconds(layer.activation_bytes)
    weight_time = memory.transfer_seconds(layer.weight_bytes)
    compute_time = layer.operations / (clock_hz * operations_per_cycle)
    events = [
        ScheduleEvent(
            "load.input", "load", -1, 0.0, activation_time, byte_count=layer.activation_bytes
        )
    ]
    compute_starts: list[float] = []
    compute_ends: list[float] = []
    bank_free = [0.0] * buffer.banks
    read_free = activation_time
    write_free = 0.0

    for index in range(layers):
        bank = buffer.bank_for(index)
        load_dependencies = ["load.input" if index == 0 else f"layer.{index - 1}.load_weights"]
        if index >= buffer.banks:
            load_dependencies.append(f"layer.{index - buffer.banks}.compute")
        prefetch_ready = activation_time if index == 0 else compute_starts[index - 1]
        load_start = max(prefetch_ready, read_free, bank_free[bank])
        load_end = load_start + weight_time
        load_name = f"layer.{index}.load_weights"
        events.append(
            ScheduleEvent(
                load_name,
                "load",
                index,
                load_start,
                load_end,
                tuple(load_dependencies),
                bank,
                layer.weight_bytes,
            )
        )
        read_free = load_end

        activation_dependency = "load.input" if index == 0 else f"layer.{index - 1}.compute"
        prior_compute_end = activation_time if index == 0 else compute_ends[-1]
        compute_start = max(load_end, prior_compute_end)
        compute_end = compute_start + compute_time
        compute_name = f"layer.{index}.compute"
        events.append(
            ScheduleEvent(
                compute_name,
                "compute",
                index,
                compute_start,
                compute_end,
                (load_name, activation_dependency),
                bank,
            )
        )
        compute_starts.append(compute_start)
        compute_ends.append(compute_end)
        bank_free[bank] = compute_end

        store_start = max(compute_end, write_free)
        store_end = store_start + activation_time
        events.append(
            ScheduleEvent(
                f"layer.{index}.store",
                "store",
                index,
                store_start,
                store_end,
                (compute_name,),
                byte_count=layer.activation_bytes,
            )
        )
        write_free = store_end

    serial = activation_time + layers * (weight_time + compute_time + activation_time)
    return EncoderSchedule(tuple(events), serial, max(event.end_s for event in events))


__all__ = [
    "GIB",
    "MIB",
    "ZCU102",
    "ZCU102_DDR",
    "AttentionStorage",
    "BankedPingPongBuffer",
    "DDRMemory",
    "EncoderSchedule",
    "FPGAResources",
    "ModelEstimate",
    "ResourceEnvelope",
    "ResourceUsage",
    "RooflineEstimate",
    "ScheduleEvent",
    "StreamRequest",
    "StreamResponse",
    "Tensor",
    "TinyBERTLayer",
    "Traffic",
    "ZCU102Memory",
    "attention_storage",
    "build_encoder_schedule",
    "check_resource_envelope",
    "estimate_roofline",
    "extrapolate_bert_base",
    "tinybert_estimate",
]
