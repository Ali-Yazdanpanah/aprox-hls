"""Whole-model accuracy with activations AND weights quantized -- closing the
gap flagged in this session: every prior whole-model accuracy number
(centroid_clustered_accuracy.py's 87.84%, centroid_tinybert_accuracy.py's
88.53%) quantizes only the activation reaching each Linear module and leaves
that module's real weight tensor in FP32. Every actual hardware measurement
in this project, by contrast, already quantizes weights too (a small
per-module weight codebook is what makes the product-row table finite at
all -- see scripts/prepare_output_dense_book.py's ``wcb = kmeans_codebook(...,
16)``) -- so the hardware numbers and the accuracy numbers have been
describing two slightly different models. This script fits that same 16-
centroid weight codebook for every one of the 24 real encoder Linear
modules, quantizes and dequantizes each module's real trained weight
in-place for the duration of evaluation (restored afterward, never written
back to disk), and reports accuracy with:

    fp32                        nothing quantized (real baseline)
    activations clustered       reproduces the existing 87.84% for this run
    both quantized               activations clustered AND weights quantized

on the same real, whole 872-example SST-2 validation split, all 24 modules
simultaneously, exactly matching the methodology already established for the
activation-only numbers.

Usage::

    uv run python -m scripts.centroid_clustered_weightquant_accuracy --limit 200
    uv run python -m scripts.centroid_clustered_weightquant_accuracy
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs/measurements"
CLUSTERING = OUT_DIR / "centroid-clustering-allmodules--tinybert.json"
MODEL = "Vishnou/TinyBERT_SST2"
MODEL_REVISION = "5aa94d561e626f70a4380e2a51c786e64f3acad7"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
OUTPUT = OUT_DIR / "centroid-clustered-weightquant-accuracy--tinybert.json"


def slug(module_name: str) -> str:
    return module_name.replace("bert.encoder.layer.", "layer").replace(".", "-")


def main() -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.coquant_codebook import kmeans_codebook

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--weight-centroids", type=int, default=16,
                         help="matches the 16-entry weight codebook used in every hardware measurement")
    parser.add_argument("--clustering", type=Path, default=CLUSTERING)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    clustering = json.loads(args.clustering.read_text(encoding="utf-8"))
    print(f"loaded clustering results for {len(clustering)} modules")

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION)
    model.eval()
    modules = dict(model.named_modules())

    data = load_dataset("glue", "sst2", split="validation", revision=DATASET_REVISION)
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    sentences = list(data["sentence"])
    labels = list(data["label"])

    # ---- activation side: identical to centroid_clustered_accuracy.py ----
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
        print(f"  built effective activation codebooks for {module_name}: "
              f"{len(per_position)} positions -> {len(reps)} representatives", flush=True)

    def centroidize_activation(value: Any, module_name: str) -> Any:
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
            codes = torch.round(block / own_scales[None, :, None]).clamp(-128, 127).to(torch.int32)
            distance = (codes[:, :, None, :] - rep_centroids[None, :, :, :]).abs().amax(dim=-1)
            rep_choice = distance.argmin(dim=-1)
            remapped = remap[index, rep_choice]
            chosen = own_centroids[index, remapped]
            output[start:start + chunk] = chosen.to(value.dtype) * own_scales[None, :, None]
        return output.reshape_as(value)

    linears = list(built_books.keys())
    print(f"\n{len(linears)} modules total")

    # ---- weight side: fit a real 16-centroid codebook per module, matching
    # the exact convention scripts/prepare_output_dense_book.py already uses
    # to build every hardware product-row table in this project ----
    print(f"\nfitting {args.weight_centroids}-centroid weight codebooks (matches every hardware measurement)")
    quantized_weight: dict[str, Any] = {}
    for name in linears:
        w = modules[name].weight.detach()
        flat = w.reshape(-1, 2)
        wcb = kmeans_codebook(flat, args.weight_centroids)
        wscale = max(float(wcb.abs().max()) / 127, 1e-12)
        wi = torch.round(wcb / wscale).clamp(-128, 127).to(torch.int32)
        qflat = torch.round(flat / wscale).clamp(-128, 127).to(torch.int32)
        dist = (qflat[:, None, :] - wi[None, :, :]).abs().amax(dim=-1)
        choice = dist.argmin(dim=-1)
        dequant = (wi[choice].to(w.dtype) * wscale).reshape(w.shape)
        quantized_weight[name] = dequant
        print(f"  {name}: fit + quantized ({flat.shape[0]} weight pairs)", flush=True)

    @contextmanager
    def weights_quantized(active: list[str]):
        original = {}
        for name in active:
            original[name] = modules[name].weight.data.clone()
            modules[name].weight.data.copy_(quantized_weight[name])
        try:
            yield
        finally:
            for name in active:
                modules[name].weight.data.copy_(original[name])

    def evaluate(active_activation: list[str], active_weight: list[str]) -> tuple[int, float]:
        handles = []
        for name in active_activation:
            def hook(_module: Any, inputs: Any, _name=name) -> tuple:
                return (centroidize_activation(inputs[0], _name),) + inputs[1:]
            handles.append(modules[name].register_forward_pre_hook(hook))
        correct = 0
        started = time.time()
        with weights_quantized(active_weight):
            with torch.no_grad():
                for start in range(0, len(sentences), 32):
                    batch = tokenizer(sentences[start:start + 32], padding=True, truncation=True,
                                       max_length=64, return_tensors="pt")
                    predicted = model(**batch).logits.argmax(dim=-1).tolist()
                    correct += sum(int(p == label) for p, label in
                                    zip(predicted, labels[start:start + 32]))
        for h in handles:
            h.remove()
        return correct, time.time() - started

    stages = [
        ("fp32", [], []),
        ("activations clustered", linears, []),
        ("both quantized (activations clustered + weights)", linears, linears),
    ]

    print()
    print(f"{'stage':<52}{'correct':>10}{'accuracy':>11}{'vs fp32':>10}")
    print("-" * 83)
    results = []
    baseline = None
    for label, active_act, active_w in stages:
        correct, elapsed = evaluate(active_act, active_w)
        accuracy = correct / len(sentences)
        if baseline is None:
            baseline = accuracy
        delta = (accuracy - baseline) * 100
        print(f"{label:<52}{correct:>10}{accuracy:>10.4f}{delta:>+9.2f}pp   ({elapsed:.1f}s)")
        results.append({
            "stage": label,
            "activation_modules": len(active_act),
            "weight_modules": len(active_w),
            "correct": correct,
            "examples": len(sentences),
            "accuracy": accuracy,
            "delta_pp_vs_fp32": delta,
            "seconds": elapsed,
        })

    payload = {
        "schema": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "examples": len(sentences),
        "encoder_linear_modules": len(linears),
        "weight_centroids": args.weight_centroids,
        "scope": (
            "end-to-end TinyBERT classification, all 24 encoder Linear modules; "
            "activation stage uses the CLUSTERED representative codebooks "
            "(centroid_clustered_accuracy.py's methodology); weight stage quantizes "
            "each module's real trained weight through a 16-centroid codebook fit "
            "the same way scripts/prepare_output_dense_book.py builds every hardware "
            "product-row table in this project -- this is the first whole-model "
            "accuracy check with both activations and weights quantized together"
        ),
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
