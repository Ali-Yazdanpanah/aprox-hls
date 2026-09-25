"""Whole-model centroid accuracy: how far does the assignment error compound?

``scripts/centroid_tinybert_accuracy.py`` centroidizes exactly one module -- the
first-layer Q projection -- and leaves every other operation in FP32. It reports
88.53% against an 88.76% FP32 baseline, a 0.23pp loss. That number is honest but
it is also nearly the best case: 1 of 26 encoder Linear modules is quantized.

The open question is whether that 0.23pp is representative or whether the error
compounds once every module is centroidized. This script answers it by sweeping
the *set* of centroidized modules rather than a hardware parameter:

    fp32            nothing centroidized (baseline)
    q0              first-layer Q only (reproduces the existing result)
    layer0          every Linear in encoder layer 0
    all             every Linear in every encoder layer

Each stage keeps the same codebook construction as the existing fixtures: one
position-specific INT8 codebook per activation pair, ``ca`` centroids fitted by
L-infinity k-means on calibration activations, and the same nearest-centroid
replacement the hardware performs.

The accuracy reported here is what a whole-model deployment would actually see,
and is the number that belongs beside LUT-LLM's whole-model column. The
single-module number is not comparable to it.

Usage::

    uv run python -m scripts.centroid_wholemodel_accuracy --limit 200
    uv run python -m scripts.centroid_wholemodel_accuracy
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/measurements/centroid-wholemodel-accuracy--tinybert.json"
MODEL = "Vishnou/TinyBERT_SST2"
MODEL_REVISION = "5aa94d561e626f70a4380e2a51c786e64f3acad7"


def fit_codebooks(points: Any, centroid_count: int, fit_cap: int) -> dict[str, Any]:
    """One position-specific codebook per activation pair.

    ``points`` is ``(samples, dim)``. Each adjacent coordinate pair gets its own
    codebook, matching the fixtures the hardware experiments consume and the
    per-position structure LUT-LLM's grouped codebooks have.
    """
    import torch

    from scripts.coquant_codebook import kmeans_codebook, subsample

    pair_count = points.shape[-1] // 2
    pairs = points.reshape(-1, pair_count, 2)
    scales, centroids = [], []
    for position in range(pair_count):
        column = pairs[:, position, :].contiguous()
        scale = max(float(column.abs().max()) / 127, 1e-12)
        book = kmeans_codebook(subsample(column, fit_cap), centroid_count)
        scales.append(scale)
        centroids.append(torch.round(book / scale).clamp(-128, 127).to(torch.int32))
    return {
        "scales": torch.tensor(scales, dtype=points.dtype),
        "centroids": torch.stack(centroids),
    }


def centroidize(value: Any, book: dict[str, Any], chunk: int = 256) -> Any:
    """Replace every coordinate pair by its nearest decoded INT8 centroid.

    Identical semantics to ``centroid_tinybert_accuracy.quantize_q_input``:
    encode to INT8, L-infinity nearest centroid, decode back.
    """
    import torch

    pair_count = value.shape[-1] // 2
    scales = book["scales"].to(value.device, value.dtype)
    centroids = book["centroids"].to(value.device)
    flat = value.reshape(-1, pair_count, 2)
    output = torch.empty_like(flat)
    index = torch.arange(pair_count, device=value.device)[None, :]
    for start in range(0, flat.shape[0], chunk):
        block = flat[start : start + chunk]
        codes = torch.round(block / scales[None, :, None]).clamp(-128, 127).to(torch.int32)
        distance = (codes[:, :, None, :] - centroids[None, :, :, :]).abs().amax(dim=-1)
        chosen = centroids[index, distance.argmin(dim=-1)]
        output[start : start + chunk] = chosen.to(value.dtype) * scales[None, :, None]
    return output.reshape_as(value)


def main() -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="evaluate N examples; 0 means all")
    parser.add_argument("--centroids", type=int, default=64, help="ca, centroids per codebook")
    parser.add_argument("--calibration", type=int, default=64, help="calibration sentences")
    parser.add_argument("--fit-cap", type=int, default=8192, help="points per k-means fit")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION)
    model.eval()

    data = load_dataset("glue", "sst2", split="validation")
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    sentences = list(data["sentence"])
    labels = list(data["label"])

    modules = dict(model.named_modules())
    linears = [
        name
        for name, module in modules.items()
        if isinstance(module, torch.nn.Linear) and name.startswith("bert.encoder.")
    ]
    print(f"encoder Linear modules: {len(linears)}")

    # Calibration pass: capture the real input to every module at once.
    calib = tokenizer(
        sentences[: args.calibration],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    captured: dict[str, Any] = {}

    def make_hook(name: str):
        def save(_module, inputs):
            captured[name] = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).clone()

        return save

    handles = [modules[name].register_forward_pre_hook(make_hook(name)) for name in linears]
    with torch.no_grad():
        model(**calib)
    for handle in handles:
        handle.remove()

    print("fitting codebooks (one per activation pair, per module)")
    books: dict[str, dict[str, Any]] = {}
    for position, name in enumerate(linears, 1):
        started = time.time()
        books[name] = fit_codebooks(captured[name], args.centroids, args.fit_cap)
        pairs = books[name]["centroids"].shape[0]
        print(f"  [{position}/{len(linears)}] {name}  pairs={pairs}  {time.time()-started:.1f}s",
              flush=True)

    def evaluate(active: list[str]) -> tuple[int, float]:
        handles = []
        for name in active:
            book = books[name]

            def hook(_module, inputs, _book=book):
                return (centroidize(inputs[0], _book),) + inputs[1:]

            handles.append(modules[name].register_forward_pre_hook(hook))
        correct = 0
        started = time.time()
        with torch.no_grad():
            for start in range(0, len(sentences), 32):
                batch = tokenizer(
                    sentences[start : start + 32],
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                )
                predicted = model(**batch).logits.argmax(dim=-1).tolist()
                correct += sum(
                    int(p == label)
                    for p, label in zip(predicted, labels[start : start + 32])
                )
        for handle in handles:
            handle.remove()
        return correct, time.time() - started

    layer0 = [n for n in linears if n.startswith("bert.encoder.layer.0.")]
    stages = [
        ("fp32", []),
        ("q0 (1 module)", ["bert.encoder.layer.0.attention.self.query"]),
        (f"layer0 ({len(layer0)} modules)", layer0),
        (f"all ({len(linears)} modules)", linears),
    ]

    print()
    print(f"{'stage':<26}{'modules':>9}{'correct':>10}{'accuracy':>11}{'vs fp32':>10}")
    print("-" * 66)
    results = []
    baseline = None
    for label, active in stages:
        correct, elapsed = evaluate(active)
        accuracy = correct / len(sentences)
        if baseline is None:
            baseline = accuracy
        delta = (accuracy - baseline) * 100
        print(f"{label:<26}{len(active):>9}{correct:>10}{accuracy:>10.4f}{delta:>+9.2f}pp")
        results.append(
            {
                "stage": label,
                "modules": len(active),
                "correct": correct,
                "examples": len(sentences),
                "accuracy": accuracy,
                "delta_pp_vs_fp32": delta,
                "seconds": elapsed,
            }
        )

    payload = {
        "schema": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "dataset": "glue/sst2 validation",
        "examples": len(sentences),
        "scope": (
            "end-to-end TinyBERT classification with a growing set of encoder Linear "
            "modules centroidized; one position-specific INT8 codebook per activation "
            "pair, L-infinity nearest centroid, all other operations FP32"
        ),
        "centroids_per_codebook": args.centroids,
        "calibration_sentences": args.calibration,
        "encoder_linear_modules": len(linears),
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
