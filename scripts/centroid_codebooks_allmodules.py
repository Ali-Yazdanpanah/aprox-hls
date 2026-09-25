"""Fit position-specific codebooks for all 24 encoder Linear modules in ONE
model load and ONE calibration pass, instead of 24 separate ones.

Writes one fixture file per module, in the exact schema
``centroid_cluster.py``/``centroid_cluster_accuracy.py`` already consume, so
the existing, already-validated clustering pipeline runs unchanged on every
module -- this only removes the per-module model-reload cost.

Usage::

    uv run python -m scripts.centroid_codebooks_allmodules
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs/measurements"
MODEL = "Vishnou/TinyBERT_SST2"
MODEL_REVISION = "5aa94d561e626f70a4380e2a51c786e64f3acad7"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"


def slug(module_name: str) -> str:
    return module_name.replace("bert.encoder.layer.", "layer").replace(".", "-")


def main() -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.coquant_codebook import kmeans_codebook, subsample

    centroid_count = 64
    calibration_sentences = 64
    fit_cap = 8192
    seed = 0

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION)
    model.eval()

    modules = dict(model.named_modules())
    linears = [
        name for name, m in modules.items()
        if isinstance(m, torch.nn.Linear) and name.startswith("bert.encoder.")
    ]
    print(f"encoder Linear modules: {len(linears)}")

    data = load_dataset("glue", "sst2", split="validation", revision=DATASET_REVISION)
    sentences = list(data["sentence"])[:calibration_sentences]

    captured: dict[str, Any] = {}

    def make_hook(name: str):
        def hook(_module: Any, inputs: Any) -> None:
            captured[name] = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).clone()
        return hook

    handles = [modules[name].register_forward_pre_hook(make_hook(name)) for name in linears]
    with torch.no_grad():
        batch = tokenizer(sentences, padding=True, truncation=True, max_length=64,
                           return_tensors="pt")
        model(**batch)
    for h in handles:
        h.remove()

    for idx, name in enumerate(linears, 1):
        out_path = OUT_DIR / f"centroid-codebooks--{slug(name)}.json"
        if out_path.exists():
            print(f"[{idx}/{len(linears)}] {name}: already fitted, skipping")
            continue
        points = captured[name]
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
        payload = {
            "schema": 1,
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "dataset": "glue/sst2",
            "dataset_revision": DATASET_REVISION,
            "split": "validation",
            "sentences": len(sentences),
            "module": name,
            "scope": f"per-position INT8 codebooks for {name}, ca={centroid_count}",
            "books": books,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[{idx}/{len(linears)}] {name}: {pair_count} codebooks -> {out_path.name}",
              flush=True)


if __name__ == "__main__":
    main()
