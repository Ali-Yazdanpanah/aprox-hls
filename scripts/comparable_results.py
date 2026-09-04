"""Combine trained accuracy and matched hardware measurements into one report."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "docs" / "measurements"


def _load(name: str):
    return json.loads((MEASUREMENTS / name).read_text(encoding="utf-8"))


def _percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def main() -> None:
    accuracy = _load("tinybert-sst2-accuracy.json")
    runtime = _load("weight-residency--k26-w4.json")
    hls = _load("hls-runtime--k26-n8-w4.json")[0]
    streamed_ffn = _load("ffn-streaming-tile--k312-h16.json")
    bram_ffn = _load("ffn-bram--tinybert-k312-h16-n8-w4a8.json")[0]

    accuracy_by_name = {item["candidate"]: item for item in accuracy["results"]}
    runtime_table = next(
        item
        for item in runtime
        if item["style"] == "table" and item["residency"] == "runtime" and item["group"] == 2
    )
    runtime_arith = next(
        item for item in runtime if item["style"] == "arith" and item["residency"] == "runtime"
    )
    stream_arith = next(item for item in streamed_ffn if item["style"] == "arith")
    stream_table = next(item for item in streamed_ffn if item["style"] == "table")

    fp32 = accuracy_by_name["fp32"]
    w4a8 = accuracy_by_name["w4a8"]
    rows = [
        ("LUTC arithmetic", runtime_arith),
        ("LUTC shared table g=2", runtime_table),
        ("Tuned Vivado HLS", hls),
    ]
    lines = [
        "# Comparable TinyBERT results",
        "",
        "This report joins accuracy and hardware evidence only where their numeric contract "
        "matches. It does **not** claim a complete FPGA TinyBERT implementation.",
        "",
        "## Trained checkpoint accuracy",
        "",
        f"Checkpoint: `{accuracy['benchmark']['model_id']}` at immutable revision "
        f"`{accuracy['benchmark']['model_revision']}`. Dataset: GLUE/SST-2 validation "
        f"({fp32['examples']} examples) at revision "
        f"`{accuracy['benchmark']['dataset_revision']}`.",
        "",
        "| Numeric candidate | Correct | Accuracy (95% CI) | Delta vs FP32 | Projection bytes |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in accuracy["results"]:
        lines.append(
            f"| `{item['candidate']}` | {item['correct']}/{item['examples']} | "
            f"{_percent(item['accuracy'])} "
            f"({_percent(item['confidence_low'])}–{_percent(item['confidence_high'])}) | "
            f"{100.0 * (item['accuracy'] - fp32['accuracy']):+.2f} pp | "
            f"{item['projection_weight_bytes']:,} |"
        )
    lines += [
        "",
        "The W4/A8 point retains "
        f"{_percent(w4a8['accuracy'] / fp32['accuracy'])} of the observed FP32 accuracy "
        f"and reduces packed Linear weights by "
        f"{fp32['projection_weight_bytes'] / w4a8['projection_weight_bytes']:.1f}x. "
        "This is post-training fake quantization of Linear weights and inputs; embeddings, "
        "biases, LayerNorm, GELU, and Softmax remain floating point.",
        "",
        "Paired exact McNemar comparisons against FP32:",
        "",
        "| Candidate | Fixes FP32 errors | Introduces errors | Exact p-value |",
        "|---|---:|---:|---:|",
    ]
    for item in accuracy["paired_vs_fp32"]:
        lines.append(
            f"| `{item['candidate']}` | {item['gained_vs_fp32']} | "
            f"{item['lost_vs_fp32']} | {item['mcnemar_exact_p']:.4g} |"
        )
    lines += [
        "",
        "## Matched W4/A8 runtime-weight projection tile",
        "",
        "All rows compute signed `K=26, N=8` matvecs on `xc7a200tfbg676-2`, with runtime "
        "weights, no DSPs in the final implementation, and post-route measurements.",
        "",
        "| Implementation | LUT | FF | Fmax | LUT/Fmax |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in rows:
        lines.append(
            f"| {name} | {item['luts']:,} | {item['flip_flops']:,} | "
            f"{item['fmax_mhz']:.1f} MHz | {item['luts'] / item['fmax_mhz']:.1f} |"
        )
    lines += [
        "",
        f"The shared-table tile uses {runtime_arith['luts'] / runtime_table['luts']:.2f}x "
        "fewer LUTs than LUTC arithmetic and "
        f"{hls['luts'] / runtime_table['luts']:.2f}x fewer than tuned HLS. Its Fmax is "
        f"{runtime_table['fmax_mhz'] / runtime_arith['fmax_mhz']:.2f}x the arithmetic tile "
        f"and {runtime_table['fmax_mhz'] / hls['fmax_mhz']:.2f}x the HLS tile.",
        "",
        "## Composed FFN evidence",
        "",
        "The streamed `312 -> 16 -> 8` FFN uses identical W4/A8 semantics and 16 cycles, "
        "but its weights are ports rather than memories.",
        "",
        "| Implementation | LUT | FF | Fmax | ns/vector |",
        "|---|---:|---:|---:|---:|",
        f"| LUTC arithmetic | {stream_arith['luts']:,} | {stream_arith['flip_flops']:,} | "
        f"{stream_arith['fmax_mhz']:.1f} MHz | "
        f"{1000 * stream_arith['cycles'] / stream_arith['fmax_mhz']:.1f} |",
        f"| LUTC shared table | {stream_table['luts']:,} | {stream_table['flip_flops']:,} | "
        f"{stream_table['fmax_mhz']:.1f} MHz | "
        f"{1000 * stream_table['cycles'] / stream_table['fmax_mhz']:.1f} |",
        "",
        "The BRAM-backed arithmetic version is the current system boundary: "
        f"{bram_ffn['luts']:,} LUT, {bram_ffn['flip_flops']:,} FF, "
        f"{bram_ffn['bram']} BRAM tiles, {bram_ffn['fmax_mhz']:.1f} MHz, and "
        f"{bram_ffn['ns_per_vector']:.2f} ns/vector. The matched BRAM-backed table version "
        "timed out during place-and-route, so no fabricated result is substituted.",
        "",
        "## What is and is not comparable",
        "",
        "- Accuracy candidates use the same checkpoint, examples, tokenizer, sequence limit, "
        "and calibration subset.",
        "- Hardware candidates in each table use the same dimensions, precision, FPGA, and "
        "DSP policy.",
        "- CPU evaluation time is diagnostic only and is not compared with FPGA latency.",
        "- The accuracy run is projection PTQ, while the complete integer encoder and a "
        "complete routed accelerator remain open integration work.",
        "- The HLS row is a tuned Vivado-HLS reconstruction, not an upstream ScaleHLS run. "
        "No Allo number is claimed.",
        "",
        "## Next paper gate",
        "",
        "Export calibrated per-operation scales and integer tensors, reproduce the W4/A8 "
        "predictions with LUTC's exact integer executor, then lower one complete encoder "
        "layer with its controller and shared memory system. Until that passes, these are "
        "linked model-level and operator-level results, not an end-to-end accelerator result.",
        "",
    ]
    output = ROOT / "docs" / "comparable-results.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
