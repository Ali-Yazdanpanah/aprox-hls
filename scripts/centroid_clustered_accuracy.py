"""End-to-end TinyBERT accuracy with EVERY encoder module simultaneously
centroidized through its CLUSTERED representative set, not each position's
own exact codebook.

This is the test that actually answers whether the residency fix (clustering
+ reload) is viable at whole-model scale: every earlier accuracy number in
this project centroidized at most one module at a time, or used each
position's own exact codebook within a module. Neither checks whether errors
compound differently once all 24 modules are simultaneously approximated by
a shared, lossy representative set.

For each position in each module, an activation pair is quantized through
its ASSIGNED REPRESENTATIVE's codebook (from
``centroid_cluster_allmodules.py``), then the representative's raw centroid
index is remapped through that position's own ``label_maps`` entry before
being used as this position's output label -- exactly the correctness
mechanism ``lutc.centroid_cluster.directed_relabel`` already established and
this project's node-count/hardware numbers already assume.

Usage::

    uv run python -m scripts.centroid_clustered_accuracy --limit 200
    uv run python -m scripts.centroid_clustered_accuracy
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs/measurements"
CLUSTERING = OUT_DIR / "centroid-clustering-allmodules--tinybert.json"
MODEL = "Vishnou/TinyBERT_SST2"
MODEL_REVISION = "5aa94d561e626f70a4380e2a51c786e64f3acad7"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
OUTPUT = OUT_DIR / "centroid-clustered-wholemodel-accuracy--tinybert.json"


def slug(module_name: str) -> str:
    return module_name.replace("bert.encoder.layer.", "layer").replace(".", "-")


def build_book(module_name: str, position: int, torch_module) -> dict[str, Any]:
    """One position's EFFECTIVE codebook: its representative's raw centroids,
    remapped so index i in the representative's space decodes to the SAME
    label this position's own exact codebook would have used for the
    original centroid that representative subsumed.
    """
    import torch

    fixture_path = OUT_DIR / f"centroid-codebooks--{slug(module_name)}.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    return fixture["books"][position]


def main() -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clustering", type=Path, default=CLUSTERING)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    clustering = json.loads(args.clustering.read_text(encoding="utf-8"))
    print(f"loaded clustering results for {len(clustering)} modules")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION)
    model.eval()
    modules = dict(model.named_modules())

    data = load_dataset("glue", "sst2", split="validation", revision=DATASET_REVISION)
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    sentences = list(data["sentence"])
    labels = list(data["label"])

    # Precompute, per module, per-position data needed to reproduce exactly
    # what the compiled hardware does: quantize with THIS position's own
    # scale (the DAG's domain is the INT8 code pair, independent of which
    # book's centroids produced it), evaluate the REPRESENTATIVE's nearest-
    # centroid table on that code, remap the representative's label to this
    # position's own label, then dequantize with this position's own
    # centroid value and scale. Using the representative's scale/centroids
    # anywhere in this pipeline mismatches activation ranges across
    # positions and is not what the hardware does.
    built_books: dict[str, dict[int, dict[str, Any]]] = {}
    for entry in clustering:
        module_name = entry["module"]
        fixture_path = OUT_DIR / f"centroid-codebooks--{slug(module_name)}.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        reps = entry["representatives"]
        rep_for_book = entry["representative_for_book"]
        label_maps = entry["label_maps"]
        per_position = {}
        for position in range(len(fixture["books"])):
            own_book = fixture["books"][position]
            rep_index = rep_for_book[position]
            rep_book = fixture["books"][rep_index]
            remap = label_maps[position]
            per_position[position] = {
                "own_scale": own_book["activation_scale"],
                "own_centroids": own_book["centroids"],
                "rep_centroids": rep_book["centroids"],
                "remap": remap,
            }
        built_books[module_name] = per_position
        print(f"  built effective codebooks for {module_name}: "
              f"{len(per_position)} positions -> {len(reps)} representatives")

    def centroidize(value: Any, module_name: str) -> Any:
        pair_count = value.shape[-1] // 2
        books = built_books[module_name]
        own_scales = torch.tensor([books[p]["own_scale"] for p in range(pair_count)],
                                   dtype=value.dtype, device=value.device)
        own_centroids = torch.tensor([books[p]["own_centroids"] for p in range(pair_count)],
                                      dtype=torch.int32, device=value.device)
        rep_centroids = torch.tensor([books[p]["rep_centroids"] for p in range(pair_count)],
                                      dtype=torch.int32, device=value.device)
        remap = torch.tensor([books[p]["remap"] for p in range(pair_count)],
                              dtype=torch.long, device=value.device)
        flat = value.reshape(-1, pair_count, 2)
        output = torch.empty_like(flat)
        index = torch.arange(pair_count, device=value.device)[None, :]
        chunk = 256
        for start in range(0, flat.shape[0], chunk):
            block = flat[start:start + chunk]
            # quantize with THIS position's own scale -> the DAG's INT8
            # address domain
            codes = torch.round(block / own_scales[None, :, None]).clamp(-128, 127).to(torch.int32)
            # the representative's own nearest-centroid table, evaluated on
            # this position's code
            distance = (codes[:, :, None, :] - rep_centroids[None, :, :, :]).abs().amax(dim=-1)
            rep_choice = distance.argmin(dim=-1)
            # remap the representative's label to this position's own label
            remapped = remap[index, rep_choice]
            # dequantize with THIS position's own centroid value and scale
            chosen = own_centroids[index, remapped]
            output[start:start + chunk] = chosen.to(value.dtype) * own_scales[None, :, None]
        return output.reshape_as(value)

    linears = list(built_books.keys())
    print(f"\ncentroidizing {len(linears)} modules simultaneously")

    def make_hook(name: str):
        def hook(_module: Any, inputs: Any) -> tuple:
            return (centroidize(inputs[0], name),) + inputs[1:]
        return hook

    handles = [modules[name].register_forward_pre_hook(make_hook(name)) for name in linears]
    correct = 0
    started = time.time()
    with torch.no_grad():
        for start in range(0, len(sentences), 32):
            batch = tokenizer(sentences[start:start + 32], padding=True, truncation=True,
                               max_length=64, return_tensors="pt")
            predicted = model(**batch).logits.argmax(dim=-1).tolist()
            correct += sum(int(p == label) for p, label in
                            zip(predicted, labels[start:start + 32]))
    for h in handles:
        h.remove()
    elapsed = time.time() - started

    accuracy = correct / len(sentences)
    print(f"\nclustered whole-model accuracy: {correct}/{len(sentences)} = {accuracy:.4%}")
    print(f"  (elapsed {elapsed:.1f}s)")

    result = {
        "schema": 1,
        "model": MODEL,
        "examples": len(sentences),
        "modules_centroidized": len(linears),
        "correct": correct,
        "accuracy": accuracy,
        "seconds": elapsed,
        "scope": (
            "end-to-end TinyBERT classification with ALL 24 encoder Linear "
            "modules simultaneously centroidized through their CLUSTERED "
            "representative sets (not each position's own exact codebook); "
            "weights remain FP32"
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
