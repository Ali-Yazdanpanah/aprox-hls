"""Deterministic low-bit weight studies for the integer TinyBERT reference.

The transformed model trees contain integer *codes*.  Per-tensor scales in the
report describe reconstruction for error measurement; the integer transformer
itself deliberately remains scale-free.  Consequently classifier results from
this module are agreement studies, not measurements of task accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.transformer import (
    EncoderBlockWeights,
    ModelManifest,
    MultiHeadAttentionWeights,
    TinyBertClassifier,
    TinyBertConfig,
    TinyBertModel,
    TinyBertWeights,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "AgreementResult",
    "LUTCost",
    "PrecisionAssignment",
    "QuantizationReport",
    "classifier_agreement_study",
    "lut_cost",
    "mixed_w2_w4",
    "symmetric_w4",
    "ternary_weights",
    "w8_clipping",
]

Mode = Literal["w8", "symmetric", "ternary", "preserved"]


@dataclass(frozen=True)
class LUTCost:
    """Eligibility and storage cost for one fixed-weight LUT group."""

    group_size: int
    weight_bits: int
    input_bits: int
    address_bits: int
    table_entries: int
    output_bits: int
    packed_bytes: int
    eligible: bool


def lut_cost(
    *,
    group_size: int,
    weight_bits: int,
    input_bits: int = 1,
    output_bits: int = 16,
    max_address_bits: int = 12,
) -> LUTCost:
    """Return complete-table metadata for a fixed-weight input group.

    Each input contributes ``input_bits`` address bits.  Weight precision affects
    parameter storage but not the number of addresses in the fixed-weight table.
    """

    values = {
        "group_size": group_size,
        "weight_bits": weight_bits,
        "input_bits": input_bits,
        "output_bits": output_bits,
        "max_address_bits": max_address_bits,
    }
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values.values()):
        raise TypeError("LUT dimensions and bit widths must be integers")
    if group_size <= 0 or weight_bits <= 0 or input_bits <= 0 or output_bits <= 0:
        raise ValueError("LUT dimensions and bit widths must be positive")
    if max_address_bits < 0:
        raise ValueError("max_address_bits must be non-negative")
    address_bits = group_size * input_bits
    entries = 1 << address_bits
    return LUTCost(
        group_size=group_size,
        weight_bits=weight_bits,
        input_bits=input_bits,
        address_bits=address_bits,
        table_entries=entries,
        output_bits=output_bits,
        packed_bytes=ceil(entries * output_bits / 8),
        eligible=address_bits <= max_address_bits,
    )


@dataclass(frozen=True)
class PrecisionAssignment:
    """Immutable precision and error record for one parameter tensor."""

    name: str
    bits: int
    count: int
    packed_bytes: int
    scale: float
    mse: float
    max_error: float
    mode: Mode
    lut: LUTCost | None = None


@dataclass(frozen=True)
class QuantizationReport:
    """Immutable ordered report for a complete model-tree transformation."""

    scheme: str
    assignments: tuple[PrecisionAssignment, ...]
    packed_bytes: int
    parameter_count: int
    bit_counts: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if self.packed_bytes != sum(item.packed_bytes for item in self.assignments):
            raise ValueError("packed_bytes does not match assignments")
        if self.parameter_count != sum(item.count for item in self.assignments):
            raise ValueError("parameter_count does not match assignments")

    @property
    def by_name(self) -> Mapping[str, PrecisionAssignment]:
        """Read-only assignment lookup."""

        return MappingProxyType({item.name: item for item in self.assignments})

    @property
    def counts(self) -> Mapping[int, int]:
        """Read-only mapping from precision to scalar count."""

        return MappingProxyType(dict(self.bit_counts))


@dataclass(frozen=True)
class AgreementResult:
    """Deterministic synthetic prediction agreement; this is not task accuracy."""

    name: str
    sample_count: int
    seed: int
    variants: tuple[tuple[str, float], ...]
    baseline_predictions: tuple[int, ...]
    variant_predictions: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def agreement(self) -> Mapping[str, float]:
        """Read-only variant agreement fractions."""

        return MappingProxyType(dict(self.variants))


def _flatten(weights: TinyBertWeights) -> tuple[tuple[str, NDArray[np.int64]], ...]:
    result: list[tuple[str, NDArray[np.int64]]] = []

    def add(name: str, value: ArrayLike) -> None:
        result.append((name, np.asarray(value, dtype=np.int64)))

    for name in (
        "word_embeddings",
        "position_embeddings",
        "token_type_embeddings",
        "embedding_norm_weight",
        "embedding_norm_bias",
    ):
        add(name, getattr(weights, name))
    for index, block in enumerate(weights.encoder_blocks):
        prefix = f"encoder.{index}."
        for name in (
            "query_weight",
            "query_bias",
            "key_weight",
            "key_bias",
            "value_weight",
            "value_bias",
            "output_weight",
            "output_bias",
        ):
            source = name
            if name == "output_weight":
                source = "output_weight"
            add(prefix + "attention_" + name, getattr(block.attention, source))
        for name in (
            "attention_norm_weight",
            "attention_norm_bias",
            "intermediate_weight",
            "intermediate_bias",
            "output_weight",
            "output_bias",
            "output_norm_weight",
            "output_norm_bias",
        ):
            add(prefix + name, getattr(block, name))
    return tuple(result)


def _rebuild(
    template: TinyBertWeights, values: Mapping[str, NDArray[np.int64]]
) -> TinyBertWeights:
    def get(name: str) -> NDArray[np.int64]:
        array = np.array(values[name], dtype=np.int64, copy=True)
        array.flags.writeable = False
        return array

    blocks = []
    for index, _ in enumerate(template.encoder_blocks):
        prefix = f"encoder.{index}."
        attention = MultiHeadAttentionWeights(
            get(prefix + "attention_query_weight"),
            get(prefix + "attention_query_bias"),
            get(prefix + "attention_key_weight"),
            get(prefix + "attention_key_bias"),
            get(prefix + "attention_value_weight"),
            get(prefix + "attention_value_bias"),
            get(prefix + "attention_output_weight"),
            get(prefix + "attention_output_bias"),
        )
        blocks.append(
            EncoderBlockWeights(
                attention,
                get(prefix + "attention_norm_weight"),
                get(prefix + "attention_norm_bias"),
                get(prefix + "intermediate_weight"),
                get(prefix + "intermediate_bias"),
                get(prefix + "output_weight"),
                get(prefix + "output_bias"),
                get(prefix + "output_norm_weight"),
                get(prefix + "output_norm_bias"),
            )
        )
    return TinyBertWeights(
        get("word_embeddings"),
        get("position_embeddings"),
        get("token_type_embeddings"),
        get("embedding_norm_weight"),
        get("embedding_norm_bias"),
        tuple(blocks),
    )


def _is_norm(name: str) -> bool:
    return "_norm_weight" in name or "_norm_bias" in name


def _is_bias(name: str) -> bool:
    return name.endswith("_bias")


def _round_away(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.copysign(np.floor(np.abs(values) + 0.5), values)


def _quantize(
    source: NDArray[np.int64], bits: int, mode: Mode
) -> tuple[NDArray[np.int64], float, float, float]:
    real = source.astype(np.float64)
    if mode == "preserved":
        codes = np.clip(source, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        scale = 1.0
    elif mode == "w8":
        codes = np.clip(source, -128, 127)
        scale = 1.0
    elif mode == "ternary":
        codes = np.sign(source).astype(np.int64)
        scale = 1.0
    else:
        maximum = float(np.max(np.abs(real))) if real.size else 0.0
        level = (1 << (bits - 1)) - 1
        scale = maximum / level if maximum else 1.0
        codes = np.clip(_round_away(real / scale), -level, level).astype(np.int64)
    reconstructed = codes.astype(np.float64) * scale
    errors = reconstructed - real
    mse = float(np.mean(errors * errors)) if errors.size else 0.0
    max_error = float(np.max(np.abs(errors))) if errors.size else 0.0
    return codes.astype(np.int64), scale, mse, max_error


def _assignment(
    name: str,
    source: NDArray[np.int64],
    bits: int,
    mode: Mode,
    *,
    lut_group_size: int,
) -> tuple[NDArray[np.int64], PrecisionAssignment]:
    codes, scale, mse, maximum = _quantize(source, bits, mode)
    count = int(source.size)
    metadata = None
    if not _is_bias(name) and source.ndim >= 2:
        metadata = lut_cost(group_size=lut_group_size, weight_bits=bits)
    return codes, PrecisionAssignment(
        name=name,
        bits=bits,
        count=count,
        packed_bytes=ceil(count * bits / 8),
        scale=scale,
        mse=mse,
        max_error=maximum,
        mode=mode,
        lut=metadata,
    )


def _report(scheme: str, assignments: Sequence[PrecisionAssignment]) -> QuantizationReport:
    frozen = tuple(assignments)
    counts: dict[int, int] = {}
    for item in frozen:
        counts[item.bits] = counts.get(item.bits, 0) + item.count
    return QuantizationReport(
        scheme=scheme,
        assignments=frozen,
        packed_bytes=sum(item.packed_bytes for item in frozen),
        parameter_count=sum(item.count for item in frozen),
        bit_counts=tuple(sorted(counts.items())),
    )


def _fixed_precision(
    weights: TinyBertWeights,
    *,
    scheme: str,
    weight_bits: int,
    mode: Mode,
    lut_group_size: int,
) -> tuple[TinyBertWeights, QuantizationReport]:
    if not isinstance(weights, TinyBertWeights):
        raise TypeError("weights must be TinyBertWeights")
    values: dict[str, NDArray[np.int64]] = {}
    assignments = []
    for name, source in _flatten(weights):
        if _is_norm(name):
            bits, tensor_mode = 8, "preserved"
        elif _is_bias(name):
            bits, tensor_mode = 32, "preserved"
        else:
            bits, tensor_mode = weight_bits, mode
        values[name], assignment = _assignment(
            name, source, bits, tensor_mode, lut_group_size=lut_group_size
        )
        assignments.append(assignment)
    return _rebuild(weights, values), _report(scheme, assignments)


def w8_clipping(
    weights: TinyBertWeights, *, lut_group_size: int = 4
) -> tuple[TinyBertWeights, QuantizationReport]:
    """Clip weight tensors to signed W8 while preserving protected parameters."""

    return _fixed_precision(
        weights, scheme="W8 clipping", weight_bits=8, mode="w8", lut_group_size=lut_group_size
    )


def symmetric_w4(
    weights: TinyBertWeights, *, lut_group_size: int = 4
) -> tuple[TinyBertWeights, QuantizationReport]:
    """Apply deterministic per-tensor symmetric W4 quantization."""

    return _fixed_precision(
        weights,
        scheme="symmetric W4",
        weight_bits=4,
        mode="symmetric",
        lut_group_size=lut_group_size,
    )


def ternary_weights(
    weights: TinyBertWeights, *, lut_group_size: int = 4
) -> tuple[TinyBertWeights, QuantizationReport]:
    """Replace eligible weights by scale-free integer codes in ``{-1, 0, 1}``."""

    return _fixed_precision(
        weights,
        scheme="ternary scale-free codes",
        weight_bits=2,
        mode="ternary",
        lut_group_size=lut_group_size,
    )


def mixed_w2_w4(
    weights: TinyBertWeights,
    *,
    budget_bytes: int,
    lut_group_size: int = 4,
) -> tuple[TinyBertWeights, QuantizationReport]:
    """Choose W2/W4 per weight tensor by error reduction under a byte budget.

    Protected 8/32-bit tensors are charged first.  All eligible tensors start at
    symmetric W2, then deterministic best error-reduction-per-byte upgrades are
    selected while they fit.
    """

    if not isinstance(weights, TinyBertWeights):
        raise TypeError("weights must be TinyBertWeights")
    if not isinstance(budget_bytes, int) or isinstance(budget_bytes, bool):
        raise TypeError("budget_bytes must be an integer")
    if budget_bytes < 0:
        raise ValueError("budget_bytes must be non-negative")

    flattened = _flatten(weights)
    candidates: dict[str, tuple[PrecisionAssignment, PrecisionAssignment]] = {}
    candidate_codes: dict[tuple[str, int], NDArray[np.int64]] = {}
    fixed_bytes = 0
    base_bytes = 0
    for name, source in flattened:
        if _is_norm(name) or _is_bias(name):
            bits = 8 if _is_norm(name) else 32
            _, item = _assignment(
                name, source, bits, "preserved", lut_group_size=lut_group_size
            )
            fixed_bytes += item.packed_bytes
            continue
        code2, item2 = _assignment(
            name, source, 2, "symmetric", lut_group_size=lut_group_size
        )
        code4, item4 = _assignment(
            name, source, 4, "symmetric", lut_group_size=lut_group_size
        )
        candidates[name] = (item2, item4)
        candidate_codes[(name, 2)] = code2
        candidate_codes[(name, 4)] = code4
        base_bytes += item2.packed_bytes
    minimum = fixed_bytes + base_bytes
    if budget_bytes < minimum:
        raise ValueError(f"budget_bytes is below the minimum mixed-W2/W4 size of {minimum}")

    remaining = budget_bytes - minimum
    upgrades: set[str] = set()
    ranked = []
    for name, (item2, item4) in candidates.items():
        cost = item4.packed_bytes - item2.packed_bytes
        reduction = (item2.mse - item4.mse) * item2.count
        ranked.append((-(reduction / cost if cost else float("inf")), name, cost))
    for _, name, cost in sorted(ranked):
        if cost <= remaining:
            upgrades.add(name)
            remaining -= cost

    values: dict[str, NDArray[np.int64]] = {}
    assignments = []
    for name, source in flattened:
        if name in candidates:
            bits = 4 if name in upgrades else 2
            values[name] = candidate_codes[(name, bits)]
            assignments.append(candidates[name][1 if bits == 4 else 0])
        else:
            bits = 8 if _is_norm(name) else 32
            values[name], item = _assignment(
                name, source, bits, "preserved", lut_group_size=lut_group_size
            )
            assignments.append(item)
    return _rebuild(weights, values), _report("mixed W2/W4", assignments)


def _replace_classifier(
    baseline: TinyBertClassifier, weights: TinyBertWeights, head_bits: int, mode: Mode
) -> TinyBertClassifier:
    head, _, _, _ = _quantize(np.asarray(baseline.weight), head_bits, mode)
    model = TinyBertModel(baseline.model.manifest, weights)
    return TinyBertClassifier(
        model,
        head,
        baseline.bias,
        requant_multiplier=baseline.requant_multiplier,
        requant_shift=baseline.requant_shift,
    )


def classifier_agreement_study(
    *,
    seed: int = 0,
    sample_count: int = 16,
    sequence_length: int = 4,
) -> AgreementResult:
    """Compare baseline and low-bit predictions on deterministic synthetic inputs.

    This intentionally does not train a model or use labeled task data.
    """

    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in (seed, sample_count, sequence_length)
    ):
        raise TypeError("seed, sample_count, and sequence_length must be integers")
    if sample_count <= 0 or sequence_length <= 0:
        raise ValueError("sample_count and sequence_length must be positive")
    config = TinyBertConfig(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=max(8, sequence_length),
        type_vocab_size=2,
        requant_shift=3,
    )
    weights = TinyBertWeights.random(config, seed=seed, parameter_bound=12)
    manifest = ModelManifest(config=config, name="synthetic-lowbit-agreement")
    rng = np.random.default_rng(seed + 1)
    head = rng.integers(-12, 13, (3, config.hidden_size), dtype=np.int64)
    bias = rng.integers(-3, 4, 3, dtype=np.int64)
    inputs = rng.integers(
        0, config.vocab_size, (sample_count, sequence_length), dtype=np.int64
    )
    baseline = TinyBertClassifier(TinyBertModel(manifest, weights), head, bias)
    baseline_predictions = baseline.predict(inputs)

    w8, _ = w8_clipping(weights)
    w4, _ = symmetric_w4(weights)
    ternary, _ = ternary_weights(weights)
    _, w2_report = mixed_w2_w4(weights, budget_bytes=10**9)
    mixed_budget = sum(
        item.packed_bytes
        if item.bits != 4
        else ceil(item.count * 3 / 8)
        for item in w2_report.assignments
    )
    mixed, _ = mixed_w2_w4(weights, budget_bytes=mixed_budget)
    variants = (
        ("W8 clipping", _replace_classifier(baseline, w8, 8, "w8")),
        ("symmetric W4", _replace_classifier(baseline, w4, 4, "symmetric")),
        ("mixed W2/W4", _replace_classifier(baseline, mixed, 4, "symmetric")),
        ("ternary", _replace_classifier(baseline, ternary, 2, "ternary")),
    )
    scores = []
    predictions = []
    for name, classifier in variants:
        predicted = classifier.predict(inputs)
        scores.append((name, float(np.mean(predicted == baseline_predictions))))
        predictions.append((name, tuple(int(value) for value in predicted)))
    return AgreementResult(
        name="synthetic classifier agreement study (not task accuracy)",
        sample_count=sample_count,
        seed=seed,
        variants=tuple(scores),
        baseline_predictions=tuple(int(value) for value in baseline_predictions),
        variant_predictions=tuple(predictions),
    )
