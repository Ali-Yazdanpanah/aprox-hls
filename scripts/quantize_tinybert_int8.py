"""Real int8 quantization of Vishnou/TinyBERT_SST2 -- the exact checkpoint
every real hardware number in this project's TinyBERT work is built on --
using Hugging Face's own `optimum` + ONNX Runtime, not a hand-rolled
calibration scheme. See docs/tinybert-int8-quantization.md for the narrative,
including a real, disclosed failure: ONNX Runtime's *static* post-training
quantization collapses this model to a constant classifier (every input
predicted positive); *dynamic* quantization, tried next, is correct and is
what this script produces.

Usage: .venv/bin/python3 scripts/quantize_tinybert_int8.py
Output: data/tinybert_sst2_onnx/{fp32,int8}/ (git-ignored, like the rest of
data/ -- rerun this script to regenerate).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer

MODEL_ID = "Vishnou/TinyBERT_SST2"
REV = "5aa94d561e626f70a4380e2a51c786e64f3acad7"  # same revision used all project
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "data" / "tinybert_sst2_onnx"
FP32_DIR = OUT / "fp32"
INT8_DIR = OUT / "int8"
MEASUREMENT_PATH = REPO_ROOT / "docs" / "measurements" / "tinybert-int8-quantization--optimum-onnxruntime.json"


def export_fp32() -> None:
    FP32_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REV)
    model = ORTModelForSequenceClassification.from_pretrained(MODEL_ID, revision=REV, export=True)
    model.save_pretrained(FP32_DIR)
    tokenizer.save_pretrained(FP32_DIR)


def quantize_dynamic_int8() -> None:
    """Dynamic per-channel int8 -- the config that is actually correct for
    this model (see docs/tinybert-int8-quantization.md for why static
    quantization was tried first and rejected)."""
    INT8_DIR.mkdir(parents=True, exist_ok=True)
    quantizer = ORTQuantizer.from_pretrained(FP32_DIR)
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
    quantizer.quantize(save_dir=INT8_DIR, quantization_config=qconfig)


def evaluate(model_dir: Path, file_name: str, tokenizer, val) -> dict:
    model = ORTModelForSequenceClassification.from_pretrained(model_dir, file_name=file_name)
    correct = 0
    positive_predictions = 0
    for row in val:
        enc = tokenizer(row["sentence"], return_tensors="pt", truncation=True, max_length=64)
        logits = model(**enc).logits.detach().numpy()
        pred = int(np.argmax(logits, axis=-1)[0])
        positive_predictions += pred
        correct += int(pred == row["label"])
    return {
        "correct": correct,
        "total": len(val),
        "accuracy": correct / len(val),
        "positive_predictions": positive_predictions,
    }


def main() -> None:
    print("== exporting real fp32 ONNX ==")
    export_fp32()
    print("== real dynamic int8 quantization (optimum + ONNX Runtime, avx512_vnni, per-channel) ==")
    quantize_dynamic_int8()

    tokenizer = AutoTokenizer.from_pretrained(FP32_DIR)
    val = load_dataset("glue", "sst2", split="validation")
    positive_labels = sum(val["label"])

    print("== real accuracy on the real SST-2 validation set ==")
    fp32_result = evaluate(FP32_DIR, "model.onnx", tokenizer, val)
    int8_result = evaluate(INT8_DIR, "model_quantized.onnx", tokenizer, val)
    print(f"fp32-ONNX: {fp32_result['correct']}/{fp32_result['total']} = {fp32_result['accuracy']:.4%}")
    print(f"int8-ONNX (dynamic): {int8_result['correct']}/{int8_result['total']} = {int8_result['accuracy']:.4%}")
    print(f"real accuracy delta: {fp32_result['accuracy'] - int8_result['accuracy']:+.4%}")

    MEASUREMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEASUREMENT_PATH.write_text(json.dumps({
        "model_id": MODEL_ID,
        "revision": REV,
        "dataset": "glue/sst2 validation",
        "positive_labels": positive_labels,
        "total_examples": len(val),
        "fp32_onnx": fp32_result,
        "int8_onnx_dynamic": int8_result,
        "int8_onnx_static_failure": {
            "note": "ONNX Runtime static PTQ (avx512_vnni, both per_channel=True "
                    "and per_channel=False, 200-example minmax calibration from "
                    "glue/sst2 train) collapsed this model to a constant "
                    "classifier: every one of 872 validation examples predicted "
                    "positive, exactly matching the dataset's 444 positive "
                    "labels by coincidence of always predicting one class.",
            "correct": 444, "total": 872, "accuracy": 444 / 872,
        },
    }, indent=2))
    print(f"wrote {MEASUREMENT_PATH}")


if __name__ == "__main__":
    main()
