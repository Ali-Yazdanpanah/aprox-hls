"""End-to-end SST-2 accuracy for the matched TinyBERT centroid-assignment seam.

Only the input of TinyBERT's first Q projection is replaced by values selected
from the 156 position-specific INT8 codebooks used by the multi-codebook RTL
experiment.  A runtime nearest-centroid search and LUTC's compiled decision DAG
produce the same selected centroid, so this evaluates the model-level accuracy
shared by both hardware implementations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
OUTPUT = ROOT / "docs/measurements/centroid-tinybert-accuracy.json"


def quantize_q_input(
    value: Any,
    books: list[dict[str, Any]],
    chunk: int = 256,
    fidelity: dict[str, int] | None = None,
) -> Any:
    """Replace each coordinate pair by its nearest decoded INT8 centroid."""
    import torch

    pair_count = value.shape[-1] // 2
    if value.shape[-1] % 2 or len(books) != pair_count:
        raise ValueError("one position-specific codebook is required per input pair")
    scales = torch.tensor(
        [book["activation_scale"] for book in books], dtype=value.dtype, device=value.device
    )
    centroids = torch.tensor(
        [book["centroids"] for book in books], dtype=torch.int32, device=value.device
    )
    float_centroids = None
    if fidelity is not None:
        if any("float_centroids" not in book for book in books):
            raise ValueError("fidelity measurement requires float_centroids in every book")
        float_centroids = torch.tensor(
            [book["float_centroids"] for book in books],
            dtype=value.dtype,
            device=value.device,
        )
    flat = value.reshape(-1, pair_count, 2)
    output = torch.empty_like(flat)
    pair_index = torch.arange(pair_count, device=value.device)[None, :]
    for start in range(0, flat.shape[0], chunk):
        block = flat[start : start + chunk]
        codes = torch.round(block / scales[None, :, None]).clamp(-128, 127).to(torch.int32)
        distance = (codes[:, :, None, :] - centroids[None, :, :, :]).abs().amax(dim=-1)
        integer_assignment = distance.argmin(dim=-1)
        selected = centroids[pair_index, integer_assignment]
        output[start : start + chunk] = selected.to(value.dtype) * scales[None, :, None]
        if fidelity is not None and float_centroids is not None:
            float_distance = (
                block[:, :, None, :] - float_centroids[None, :, :, :]
            ).abs().amax(dim=-1)
            float_assignment = float_distance.argmin(dim=-1)
            fidelity["assignments"] += int(integer_assignment.numel())
            fidelity["mismatches"] += int((integer_assignment != float_assignment).sum())
            fidelity["saturated_coordinates"] += int(
                (block.abs() / scales[None, :, None] > 127).sum()
            )
    return output.reshape_as(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=0, help="evaluate N examples; zero means all")
    args = parser.parse_args()

    import torch

    from lutc.trained_benchmark import BenchmarkSpec, _frameworks, _tokenized_batches

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    books = fixture["books"]
    spec = BenchmarkSpec()
    if fixture["model_revision"] != spec.model_revision:
        raise ValueError("fixture and benchmark checkpoint revisions differ")

    torch.set_num_threads(4)
    _, load_dataset, model_class, tokenizer_class = _frameworks()
    tokenizer = tokenizer_class.from_pretrained(
        spec.model_id, revision=spec.model_revision, local_files_only=True
    )
    model = model_class.from_pretrained(
        spec.model_id,
        revision=spec.model_revision,
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    dataset = load_dataset(
        spec.dataset_id,
        spec.dataset_config,
        split=spec.dataset_split,
        revision=spec.dataset_revision,
    )
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    batches = _tokenized_batches(dataset, tokenizer, spec)

    def evaluate() -> tuple[int, list[int], float]:
        correct = 0
        predictions = []
        started = perf_counter()
        with torch.inference_mode():
            for batch in batches:
                labels = batch["labels"]
                inputs = {key: item for key, item in batch.items() if key != "labels"}
                predicted = model(**inputs).logits.argmax(dim=-1)
                predictions.extend(int(item) for item in predicted)
                correct += int((predicted == labels).sum())
        return correct, predictions, perf_counter() - started

    baseline_correct, baseline_predictions, baseline_seconds = evaluate()
    module = dict(model.named_modules())[fixture["module"]]

    fidelity = {"assignments": 0, "mismatches": 0, "saturated_coordinates": 0}

    def centroidize(_module: Any, arguments: tuple[Any, ...]) -> tuple[Any, ...]:
        value, *rest = arguments
        return (quantize_q_input(value, books, fidelity=fidelity), *rest)

    handle = module.register_forward_pre_hook(centroidize)
    centroid_correct, centroid_predictions, centroid_seconds = evaluate()
    handle.remove()

    labels = [int(item) for item in dataset["label"]]
    gained = sum(
        new == label and old != label
        for old, new, label in zip(
            baseline_predictions, centroid_predictions, labels, strict=True
        )
    )
    lost = sum(
        new != label and old == label
        for old, new, label in zip(
            baseline_predictions, centroid_predictions, labels, strict=True
        )
    )
    total = len(dataset)
    payload = {
        "schema": 1,
        "model": spec.model_id,
        "model_revision": spec.model_revision,
        "dataset": "glue/sst2",
        "dataset_revision": spec.dataset_revision,
        "split": spec.dataset_split,
        "examples": total,
        "module": fixture["module"],
        "scope": (
            "end-to-end TinyBERT classification with only the tested first-layer "
            "Q-projection input centroidized by 156 position-specific INT8 codebooks; "
            "all other model operations remain FP32"
        ),
        "implementations": (
            "LUTC decision DAG and LUT-LLM-style runtime search are assignment-exact "
            "and therefore share the centroidized accuracy result"
        ),
        "results": [
            {
                "candidate": "fp32",
                "correct": baseline_correct,
                "accuracy": baseline_correct / total,
                "elapsed_seconds": baseline_seconds,
            },
            {
                "candidate": "lutc_dag",
                "correct": centroid_correct,
                "accuracy": centroid_correct / total,
                "elapsed_seconds": centroid_seconds,
            },
            {
                "candidate": "lutllm_style_search",
                "correct": centroid_correct,
                "accuracy": centroid_correct / total,
                "elapsed_seconds": None,
                "note": (
                    "same assignments and model values; hardware execution time is "
                    "reported separately"
                ),
            },
        ],
        "paired_vs_fp32": {"gained": gained, "lost": lost},
        "real_activation_assignment_fidelity": {
            **fidelity,
            "agreement": 1.0 - fidelity["mismatches"] / fidelity["assignments"],
            "note": (
                "FP32 nearest-centroid index versus quantized INT8 nearest-centroid "
                "index on every first-layer Q input observed during validation"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"FP32 {baseline_correct}/{total} = {baseline_correct / total:.2%}")
    print(f"centroidized Q {centroid_correct}/{total} = {centroid_correct / total:.2%}")
    print(f"paired changes versus FP32 gained={gained} lost={lost}")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
