"""Fit position-specific codebooks for ANY encoder Linear module, not just
layer.0.attention.self.query.

``docs/measurements/centroid-codebooks--tinybert-q-all.json`` -- the fixture
every clustering/interpreter/multicodebook script consumes -- only covers
that one module's 156 positions. Testing whether clustering compresses as
well ACROSS the real 24-module, 5,520-codebook encoder needs codebooks for
other modules too, in the exact same schema, so the existing clustering
scripts can consume them unchanged.

Usage::

    uv run python -m scripts.centroid_codebooks_module \\
        --module bert.encoder.layer.3.attention.self.query \\
        --output docs/measurements/centroid-codebooks--tinybert-layer3-query.json

    uv run python -m scripts.centroid_codebooks_module \\
        --module bert.encoder.layer.0.output.dense \\
        --output docs/measurements/centroid-codebooks--tinybert-layer0-ffn-out.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Vishnou/TinyBERT_SST2"
MODEL_REVISION = "5aa94d561e626f70a4380e2a51c786e64f3acad7"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"


def fit_module_codebooks(
    module_name: str,
    centroid_count: int,
    calibration_sentences: int,
    fit_cap: int,
    seed: int = 0,
) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.coquant_codebook import kmeans_codebook, subsample

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION)
    model.eval()
    modules = dict(model.named_modules())
    if module_name not in modules:
        raise ValueError(f"no such module: {module_name}")

    data = load_dataset("glue", "sst2", split="validation", revision=DATASET_REVISION)
    sentences = list(data["sentence"])[:calibration_sentences]

    captured: dict[str, Any] = {}

    def hook(_module: Any, inputs: Any) -> None:
        captured["x"] = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).clone()

    handle = modules[module_name].register_forward_pre_hook(hook)
    with torch.no_grad():
        batch = tokenizer(sentences, padding=True, truncation=True, max_length=64,
                           return_tensors="pt")
        model(**batch)
    handle.remove()

    points = captured["x"]
    pair_count = points.shape[-1] // 2
    pairs = points.reshape(-1, pair_count, 2)
    books = []
    for position in range(pair_count):
        column = pairs[:, position, :].contiguous()
        scale = max(float(column.abs().max()) / 127, 1e-12)
        centroids = kmeans_codebook(subsample(column, fit_cap, seed=seed), centroid_count)
        encoded = torch.round(centroids / scale).clamp(-128, 127).to(torch.int32)
        books.append({
            "pair_position": position,
            "bits": 8,
            "samples": int(column.shape[0]),
            "activation_scale": scale,
            "centroids": encoded.tolist(),
        })
    return {
        "schema": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "dataset": "glue/sst2",
        "dataset_revision": DATASET_REVISION,
        "split": "validation",
        "sentences": len(sentences),
        "module": module_name,
        "scope": f"per-position INT8 codebooks for {module_name}, ca={centroid_count}",
        "books": books,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True)
    parser.add_argument("--centroids", type=int, default=64)
    parser.add_argument("--calibration", type=int, default=64)
    parser.add_argument("--fit-cap", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    print(f"fitting codebooks for {args.module}", flush=True)
    payload = fit_module_codebooks(
        args.module, args.centroids, args.calibration, args.fit_cap, args.seed
    )
    print(f"  {len(payload['books'])} position-specific codebooks")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
