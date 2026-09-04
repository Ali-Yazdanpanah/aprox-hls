"""Reproducible trained-model accuracy benchmarks for compiler candidates.

This module deliberately keeps PyTorch and Hugging Face out of LUTC's core
dependency set.  It evaluates projection quantization on a named checkpoint;
it does not claim that floating-point LayerNorm/Softmax are hardware results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb, sqrt
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class BenchmarkSpec:
    model_id: str = "Vishnou/TinyBERT_SST2"
    model_revision: str = "5aa94d561e626f70a4380e2a51c786e64f3acad7"
    dataset_id: str = "glue"
    dataset_config: str = "sst2"
    dataset_revision: str = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
    dataset_split: str = "validation"
    max_length: int = 64
    calibration_examples: int = 128
    batch_size: int = 32


@dataclass(frozen=True)
class QuantizationCandidate:
    name: str
    weight_bits: int | None
    activation_bits: int | None


@dataclass(frozen=True)
class AccuracyResult:
    candidate: str
    correct: int
    examples: int
    accuracy: float
    elapsed_seconds: float
    weight_bits: int | None
    activation_bits: int | None
    projection_weight_bytes: int
    confidence_low: float
    confidence_high: float


DEFAULT_CANDIDATES = (
    QuantizationCandidate("fp32", None, None),
    QuantizationCandidate("w8", 8, None),
    QuantizationCandidate("w4", 4, None),
    QuantizationCandidate("w8a8", 8, 8),
    QuantizationCandidate("w4a8", 4, 8),
)


def _wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    proportion = correct / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = z * sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
    radius /= denominator
    return center - radius, center + radius


def _mcnemar_exact(gained: int, lost: int) -> float:
    disagreements = gained + lost
    if disagreements == 0:
        return 1.0
    tail = sum(comb(disagreements, index) for index in range(min(gained, lost) + 1))
    return min(1.0, 2.0 * tail / (1 << disagreements))


def _frameworks() -> tuple[Any, Any, Any, Any]:
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised without benchmark extra
        raise RuntimeError("install the pinned 'benchmark' optional dependency set") from exc
    return torch, load_dataset, AutoModelForSequenceClassification, AutoTokenizer


def _linear_modules(model: Any) -> dict[str, Any]:
    torch, _, _, _ = _frameworks()
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }


def _quantize_dequantize(tensor: Any, bits: int, *, channel_axis: int | None) -> Any:
    torch, _, _, _ = _frameworks()
    qmax = (1 << (bits - 1)) - 1
    if channel_axis is None:
        maximum = tensor.detach().abs().amax()
    else:
        dimensions = tuple(index for index in range(tensor.ndim) if index != channel_axis)
        maximum = tensor.detach().abs().amax(dim=dimensions, keepdim=True)
    scale = torch.where(maximum == 0, torch.ones_like(maximum), maximum / qmax)
    codes = torch.clamp(torch.round(tensor / scale), -qmax - 1, qmax)
    return codes * scale


def quantize_projection_weights(model: Any, bits: int) -> int:
    """Apply symmetric per-output-channel fake quantization to every Linear weight."""
    if bits not in (4, 8):
        raise ValueError("projection weight precision must be 4 or 8 bits")
    elements = 0
    for module in _linear_modules(model).values():
        elements += module.weight.numel()
        module.weight.data.copy_(_quantize_dequantize(module.weight.data, bits, channel_axis=0))
    return (elements * bits + 7) // 8


def calibrate_linear_inputs(model: Any, batches: list[dict[str, Any]]) -> dict[str, float]:
    """Collect static maximum-absolute scales at projection input boundaries."""
    torch, _, _, _ = _frameworks()
    maxima = {name: 0.0 for name in _linear_modules(model)}
    handles = []
    for name, module in _linear_modules(model).items():

        def observe(_module: Any, arguments: tuple[Any, ...], *, key: str = name) -> None:
            maxima[key] = max(maxima[key], float(arguments[0].detach().abs().amax()))

        handles.append(module.register_forward_pre_hook(observe))
    model.eval()
    with torch.inference_mode():
        for batch in batches:
            model(**batch)
    for handle in handles:
        handle.remove()
    return maxima


def install_activation_fake_quant(model: Any, bits: int, maxima: dict[str, float]) -> list[Any]:
    """Quantize projection inputs with fixed calibration scales during inference."""
    if bits != 8:
        raise ValueError("only A8 is currently a legal hardware candidate")
    torch, _, _, _ = _frameworks()
    qmax = (1 << (bits - 1)) - 1
    handles = []
    for name, module in _linear_modules(model).items():
        scale = maxima[name] / qmax if maxima[name] else 1.0

        def quantize_input(
            _module: Any, arguments: tuple[Any, ...], *, fixed_scale: float = scale
        ) -> tuple[Any, ...]:
            value, *rest = arguments
            codes = torch.clamp(torch.round(value / fixed_scale), -qmax - 1, qmax)
            return (codes * fixed_scale, *rest)

        handles.append(module.register_forward_pre_hook(quantize_input))
    return handles


def _tokenized_batches(dataset: Any, tokenizer: Any, spec: BenchmarkSpec) -> list[dict[str, Any]]:
    torch, _, _, _ = _frameworks()
    batches = []
    for start in range(0, len(dataset), spec.batch_size):
        rows = dataset[start : start + spec.batch_size]
        encoded = tokenizer(
            rows["sentence"],
            padding=True,
            truncation=True,
            max_length=spec.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(rows["label"], dtype=torch.long)
        batches.append(encoded)
    return batches


def run_accuracy_benchmark(
    spec: BenchmarkSpec | None = None,
    candidates: tuple[QuantizationCandidate, ...] = DEFAULT_CANDIDATES,
) -> dict[str, Any]:
    """Evaluate FP32 and projection-PTQ candidates on the exact same SST-2 split."""
    import copy

    if spec is None:
        spec = BenchmarkSpec()
    torch, load_dataset, model_class, tokenizer_class = _frameworks()
    tokenizer = tokenizer_class.from_pretrained(spec.model_id, revision=spec.model_revision)
    base = model_class.from_pretrained(
        spec.model_id, revision=spec.model_revision, use_safetensors=True
    )
    dataset = load_dataset(
        spec.dataset_id,
        spec.dataset_config,
        split=spec.dataset_split,
        revision=spec.dataset_revision,
    )
    batches = _tokenized_batches(dataset, tokenizer, spec)
    calibration = [
        {key: value for key, value in batch.items() if key != "labels"} for batch in batches
    ]
    calibration_batches = max(
        1, (spec.calibration_examples + spec.batch_size - 1) // spec.batch_size
    )
    calibration = calibration[:calibration_batches]
    activation_maxima = calibrate_linear_inputs(base, calibration)
    projection_elements = sum(module.weight.numel() for module in _linear_modules(base).values())

    results = []
    predictions: dict[str, list[int]] = {}
    for candidate in candidates:
        model = copy.deepcopy(base).eval()
        packed_bytes = projection_elements * 4
        if candidate.weight_bits is not None:
            packed_bytes = quantize_projection_weights(model, candidate.weight_bits)
        handles = []
        if candidate.activation_bits is not None:
            handles = install_activation_fake_quant(
                model, candidate.activation_bits, activation_maxima
            )
        correct = 0
        candidate_predictions = []
        started = perf_counter()
        with torch.inference_mode():
            for batch in batches:
                labels = batch["labels"]
                inputs = {key: value for key, value in batch.items() if key != "labels"}
                predicted = model(**inputs).logits.argmax(dim=-1)
                candidate_predictions.extend(int(value) for value in predicted)
                correct += int((predicted == labels).sum())
        elapsed = perf_counter() - started
        for handle in handles:
            handle.remove()
        confidence_low, confidence_high = _wilson_interval(correct, len(dataset))
        result = AccuracyResult(
            candidate.name,
            correct,
            len(dataset),
            correct / len(dataset),
            elapsed,
            candidate.weight_bits,
            candidate.activation_bits,
            packed_bytes,
            confidence_low,
            confidence_high,
        )
        results.append(asdict(result))
        predictions[candidate.name] = candidate_predictions
    fp32_predictions = predictions.get("fp32")
    paired = []
    if fp32_predictions is not None:
        labels = [int(value) for value in dataset["label"]]
        for candidate in candidates:
            if candidate.name == "fp32":
                continue
            quantized_predictions = predictions[candidate.name]
            gained = sum(
                quantized == label and baseline != label
                for baseline, quantized, label in zip(
                    fp32_predictions, quantized_predictions, labels, strict=True
                )
            )
            lost = sum(
                quantized != label and baseline == label
                for baseline, quantized, label in zip(
                    fp32_predictions, quantized_predictions, labels, strict=True
                )
            )
            paired.append(
                {
                    "candidate": candidate.name,
                    "gained_vs_fp32": gained,
                    "lost_vs_fp32": lost,
                    "mcnemar_exact_p": _mcnemar_exact(gained, lost),
                }
            )
    return {
        "schema_version": 1,
        "benchmark": asdict(spec),
        "quantization_scope": (
            "symmetric per-output-channel fake-quantized Linear weights; calibrated static "
            "fake-quantized Linear inputs; biases, embeddings, LayerNorm and Softmax remain FP32"
        ),
        "results": results,
        "paired_vs_fp32": paired,
    }
