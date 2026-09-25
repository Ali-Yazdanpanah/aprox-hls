"""Measure SST-2 accuracy for clustered and partially resident codebooks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
CLUSTERS = ROOT / "docs/measurements/centroid-codebook-clustering--tinybert-q.json"
OUTPUT = ROOT / "docs/measurements/centroid-codebook-cluster-accuracy--tinybert-q.json"


def clustered_q_input(
    value: Any,
    books: list[dict[str, Any]],
    row: dict[str, Any],
    *,
    maximum_book_error: float | None = None,
    chunk: int = 256,
) -> Any:
    """Apply representative partitions, target label maps, and target scales."""
    import torch

    pair_count = value.shape[-1] // 2
    if value.shape[-1] % 2 or len(books) != pair_count:
        raise ValueError("one position-specific codebook is required per input pair")
    target_centroids = torch.tensor(
        [book["centroids"] for book in books], dtype=torch.int32, device=value.device
    )
    representative_for = list(row["representative_for_book"])
    label_maps = [list(mapping) for mapping in row["label_maps"]]
    fallback = 0
    if maximum_book_error is not None:
        for book, error in enumerate(row["per_book_assignment_error"]):
            if error > maximum_book_error:
                representative_for[book] = book
                label_maps[book] = list(range(target_centroids.shape[1]))
                fallback += 1
    representatives = torch.tensor(representative_for, dtype=torch.long, device=value.device)
    representative_centroids = target_centroids[representatives]
    maps = torch.tensor(label_maps, dtype=torch.long, device=value.device)
    scales = torch.tensor(
        [book["activation_scale"] for book in books], dtype=value.dtype, device=value.device
    )
    flat = value.reshape(-1, pair_count, 2)
    output = torch.empty_like(flat)
    pair_index = torch.arange(pair_count, device=value.device)[None, :]
    for start in range(0, flat.shape[0], chunk):
        block = flat[start : start + chunk]
        codes = torch.round(block / scales[None, :, None]).clamp(-128, 127).to(torch.int32)
        distance = (
            codes[:, :, None, :] - representative_centroids[None, :, :, :]
        ).abs().amax(dim=-1)
        representative_label = distance.argmin(dim=-1)
        target_label = maps[pair_index, representative_label]
        selected = target_centroids[pair_index, target_label]
        output[start : start + chunk] = selected.to(value.dtype) * scales[None, :, None]
    return output.reshape_as(value), fallback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--clusters", type=Path, default=CLUSTERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--counts", type=int, nargs="+", default=(64, 96, 128))
    parser.add_argument("--maximum-book-error", type=float, nargs="*", default=(0.1,))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch

    from lutc.trained_benchmark import BenchmarkSpec, _frameworks, _tokenized_batches

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    cluster_data = json.loads(args.clusters.read_text(encoding="utf-8"))
    rows = {row["clusters"]: row for row in cluster_data["rows"]}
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
        spec.model_id, revision=spec.model_revision, local_files_only=True, use_safetensors=True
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
    labels = [int(item) for item in dataset["label"]]
    module = dict(model.named_modules())[fixture["module"]]
    results = [
        {
            "candidate": "fp32",
            "correct": baseline_correct,
            "accuracy": baseline_correct / len(dataset),
            "elapsed_seconds": baseline_seconds,
        }
    ]
    candidates = [(count, None) for count in args.counts]
    candidates += [
        (count, threshold) for count in args.counts for threshold in args.maximum_book_error
    ]
    for count, threshold in candidates:
        row = rows[count]
        fallback = 0

        def centroidize(
            _module: Any,
            arguments: tuple[Any, ...],
            selected_row: dict[str, Any] = row,
            selected_threshold: float | None = threshold,
        ) -> tuple[Any, ...]:
            nonlocal fallback
            value, *rest = arguments
            transformed, fallback = clustered_q_input(
                value,
                books,
                selected_row,
                maximum_book_error=selected_threshold,
            )
            return (transformed, *rest)

        handle = module.register_forward_pre_hook(centroidize)
        correct, predictions, seconds = evaluate()
        handle.remove()
        gained = sum(
            new == label and old != label
            for old, new, label in zip(baseline_predictions, predictions, labels, strict=True)
        )
        lost = sum(
            new != label and old == label
            for old, new, label in zip(baseline_predictions, predictions, labels, strict=True)
        )
        resident_books = len(books) - fallback
        result = {
            "candidate": "clustered" if threshold is None else "partial_residency",
            "clusters": count,
            "maximum_book_error": threshold,
            "resident_books": resident_books,
            "runtime_fallback_books": fallback,
            "correct": correct,
            "accuracy": correct / len(dataset),
            "gained_vs_fp32": gained,
            "lost_vs_fp32": lost,
            "elapsed_seconds": seconds,
        }
        results.append(result)
        print(
            f"clusters={count:3d} threshold={threshold} resident={resident_books:3d} "
            f"accuracy={result['accuracy']:.2%}",
            flush=True,
        )
    payload = {
        "schema": 1,
        "model": spec.model_id,
        "model_revision": spec.model_revision,
        "dataset": "glue/sst2",
        "examples": len(dataset),
        "module": fixture["module"],
        "scope": "first Q-projection input only; remaining model operations are FP32",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
