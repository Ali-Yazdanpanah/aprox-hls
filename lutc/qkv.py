"""Fused runtime Q/K/V projections with a shared activation stream.

Each projection retains an independent weight interface, because sharing weight
banks would impose a false physical assumption. The fusion is the activation
read, control, and scheduling boundary: one chunk and one start/enable pair fan
out to three independently selectable projection implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.matmul import _Body
from lutc.schedule import ComputeStyle, QkvOp, QkvSchedule
from lutc.sequential import SequentialSpec, sequential_matvec_mlir
from lutc.tmac import TmacSpec

__all__ = ["QkvWeights", "fused_qkv_mlir"]


@dataclass(frozen=True)
class QkvWeights:
    q: TmacSpec
    k: TmacSpec
    v: TmacSpec

    def __post_init__(self) -> None:
        shapes = {(item.k, item.n, item.act_bits, item.w_bits) for item in (self.q, self.k, self.v)}
        if len(shapes) != 1:
            raise ValueError("Q, K, and V weights must have identical shapes and widths")
        labels = {self.q.label, self.k.label, self.v.label}
        if len(labels) != 3:
            raise ValueError("Q, K, and V labels must be distinct module identifiers")

    @property
    def operation(self) -> QkvOp:
        return QkvOp("qkv", self.q.k, self.q.n, self.q.act_bits, self.q.w_bits, self.q.acc_bits)


def _style(style: ComputeStyle) -> str:
    return "arith" if style is ComputeStyle.ARITHMETIC else "table"


def fused_qkv_mlir(weights: QkvWeights, schedule: QkvSchedule, *, name: str = "qkv_fused") -> str:
    """Emit three sequential projections behind one activation/control port."""
    op = QkvOp(
        schedule.operation,
        weights.q.k,
        weights.q.n,
        weights.q.act_bits,
        weights.q.w_bits,
        weights.q.acc_bits,
    )
    schedule.validate(op)
    schedules = (schedule.q, schedule.k, schedule.v)
    chunks = {item.chunk_inputs for item in schedules}
    if len(chunks) != 1:
        raise ValueError("fused QKV projections must consume the same activation chunk")
    if any(item.pipeline_stages for item in schedules):
        raise ValueError("sequential QKV fusion does not yet compose pipelined inner tables")

    chunk = schedule.q.chunk_inputs
    specs = tuple(
        SequentialSpec(full, chunk, _style(item.style))
        for full, item in zip((weights.q, weights.k, weights.v), schedules, strict=True)
    )
    body = _Body()
    outputs: list[str] = []
    for component, spec in zip(("q", "k", "v"), specs, strict=True):
        result = body.fresh()
        body.emit(
            f'{result} = hw.instance "{component}" @{spec.name}'
            f"(clk: %clk: !seq.clock, addr: %addr: i{spec.in_bits}, "
            f"wsel: %w{component}: i{spec.weight_bits}, start: %start: i1, "
            f"enable: %enable: i1) -> (y: i{spec.out_bits})"
        )
        outputs.append(result)
    body.emit(
        "hw.output " + ", ".join(outputs) + " : " + ", ".join(f"i{spec.out_bits}" for spec in specs)
    )
    ports = [
        "in %clk : !seq.clock",
        f"in %addr : i{specs[0].in_bits}",
        f"in %wq : i{specs[0].weight_bits}",
        f"in %wk : i{specs[1].weight_bits}",
        f"in %wv : i{specs[2].weight_bits}",
        "in %start : i1",
        "in %enable : i1",
        f"out q : i{specs[0].out_bits}",
        f"out k : i{specs[1].out_bits}",
        f"out v : i{specs[2].out_bits}",
    ]
    top = f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"
    return "\n".join([*(sequential_matvec_mlir(spec) for spec in specs), top])
