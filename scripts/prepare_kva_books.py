"""Add K-projection, V-projection, and attention-output.dense as three more
books to the same fixture centroid_qprojection.py/centroid_intermediate_dense.py
already use -- closing the gap flagged on the "full model, part by part" slide,
where these three modules were never independently synthesized.

Mirrors scripts.prepare_output_dense_book's exact fitting methodology (same
model, same cached SST-2 sentences, same seed, same kmeans/assign_linf calls),
generalized to loop over the three module names instead of hardcoding one.

Usage::

    uv run python -m scripts.prepare_kva_books
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert.json"

MODULES = [
    "bert.encoder.layer.0.attention.self.key",
    "bert.encoder.layer.0.attention.self.value",
    "bert.encoder.layer.0.attention.output.dense",
]


def main() -> None:
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from lutc.trained_benchmark import BenchmarkSpec
    from scripts.coquant_codebook import assign_linf, kmeans_codebook

    torch.set_num_threads(4)
    torch.manual_seed(0)
    spec = BenchmarkSpec()
    model = AutoModelForSequenceClassification.from_pretrained(
        spec.model_id, revision=spec.model_revision, local_files_only=True, use_safetensors=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id, revision=spec.model_revision, local_files_only=True,
    )
    dataset_revision = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
    data_path = hf_hub_download(
        "glue", "sst2/train-00000-of-00001.parquet", repo_type="dataset",
        revision=dataset_revision, local_files_only=True,
    )
    sentences = pq.read_table(data_path, columns=["sentence"]).slice(0, 64)["sentence"].to_pylist()
    batch = tokenizer(sentences, padding=True, truncation=True, max_length=64, return_tensors="pt")

    modules = dict(model.named_modules())
    captured = {}

    def make_hook(name):
        def hook(_module, inputs):
            captured[name] = inputs[0].detach().clone()
        return hook

    handles = [modules[name].register_forward_pre_hook(make_hook(name)) for name in MODULES]
    with torch.no_grad():
        model(**batch)
    for handle in handles:
        handle.remove()

    mask = batch["attention_mask"].bool()
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    existing_names = [b.get("name") for b in payload["books"]]

    for name in MODULES:
        if name in existing_names:
            print(f"{name} already present at index {existing_names.index(name)}, skipping")
            continue
        points = captured[name][mask][:, :2].contiguous()
        centroids = kmeans_codebook(points, 64)
        scale = max(float(points.abs().max()) / 127, 1e-12)
        encoded_points = torch.round(points / scale).clamp(-128, 127)
        encoded_cb = torch.round(centroids / scale).clamp(-128, 127)
        old = assign_linf(points, centroids)
        new = assign_linf(encoded_points, encoded_cb)
        wcb = kmeans_codebook(modules[name].weight.detach().reshape(-1, 2), 16)
        wscale = max(float(wcb.abs().max()) / 127, 1e-12)
        wi = torch.round(wcb / wscale).clamp(-128, 127).to(torch.int32)
        quantized_weights = (
            torch.round(modules[name].weight.detach().reshape(-1, 2) / wscale).clamp(-128, 127).to(torch.int32)
        )
        weight_indices = assign_linf(quantized_weights, wi).reshape(modules[name].weight.shape[0], -1)
        ci = encoded_cb.to(torch.int32)
        products = ci @ wi.T
        row_scale = max(float(products.abs().max()) / 127, 1e-12)
        rows = torch.round(products / row_scale).clamp(-128, 127).to(torch.int32)

        new_book = {
            "name": name,
            "pair_position": 0,
            "bits": 8,
            "provenance": "fitted from cached trained-model activations; not author codebooks",
            "fit": "12 midrange-update iterations using existing kmeans_codebook, seed 0",
            "samples": len(points),
            "activation_scale": scale,
            "centroids": ci.tolist(),
            "float_centroids": centroids.tolist(),
            "float_to_integer_assignment_disagreements": int((old != new).sum()),
            "weight_centroids": wi.tolist(),
            "weight_scale": wscale,
            "weight_indices": weight_indices.tolist(),
            "row_scale": row_scale,
            "product_rows_int8": rows.tolist(),
        }
        print(f"prepared {name}, {len(points)} samples, "
              f"N={len(weight_indices)} pairs={len(weight_indices[0])}")
        payload["books"].append(new_book)
        existing_names.append(name)
        FIXTURE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"appended as book index {len(payload['books']) - 1} -> {FIXTURE}")


if __name__ == "__main__":
    main()
