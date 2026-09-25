"""Reproducible finite-domain encoder feasibility study, not a LUT-LLM replica.

Prepare real activation-derived fixtures from the locally cached pinned model
and SST-2 train split, then prove each generated RTL variant exhaustively before
optionally routing it. See docs/centroid-specialization.md for scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from lutc.centroid import EncoderSpec, assignment_table, emit_sv, reference, select_dag
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert.json"
RESULT = ROOT / "docs/measurements/centroid-specialization-minimal.json"


def prepare(output: Path) -> None:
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
        spec.model_id,
        revision=spec.model_revision,
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=spec.model_revision,
        local_files_only=True,
    )
    dataset_revision = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
    data_path = hf_hub_download(
        "glue",
        "sst2/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=dataset_revision,
        local_files_only=True,
    )
    sentences = pq.read_table(data_path, columns=["sentence"]).slice(0, 64)["sentence"].to_pylist()
    batch = tokenizer(sentences, padding=True, truncation=True, max_length=64, return_tensors="pt")
    names = (
        "bert.encoder.layer.0.attention.self.query",
        "bert.encoder.layer.3.attention.self.query",
        "bert.encoder.layer.0.intermediate.dense",
    )
    modules = dict(model.named_modules())
    captured = {}

    def hook(name):
        def save(_module, inputs):
            captured[name] = inputs[0].detach().clone()

        return save

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    with torch.no_grad():
        model(**batch)
    for handle in handles:
        handle.remove()
    books = []
    mask = batch["attention_mask"].bool()
    for name in names:
        # One real subvector position per module, not a global pooled codebook.
        points = captured[name][mask][:, :2].contiguous()
        centroids = kmeans_codebook(points, 64)
        scale = max(float(points.abs().max()) / 127, 1e-12)
        encoded_points = torch.round(points / scale).clamp(-128, 127)
        encoded_cb = torch.round(centroids / scale).clamp(-128, 127)
        old = assign_linf(points, centroids)
        new = assign_linf(encoded_points, encoded_cb)
        # Product rows are a microkernel fixture, not the paper's GPTVQ weights.
        wcb = kmeans_codebook(modules[name].weight.detach().reshape(-1, 2), 16)
        wscale = max(float(wcb.abs().max()) / 127, 1e-12)
        wi = torch.round(wcb / wscale).clamp(-128, 127).to(torch.int32)
        quantized_weights = (
            torch.round(modules[name].weight.detach().reshape(-1, 2) / wscale)
            .clamp(-128, 127)
            .to(torch.int32)
        )
        weight_indices = assign_linf(quantized_weights, wi).reshape(
            modules[name].weight.shape[0], -1
        )
        ci = encoded_cb.to(torch.int32)
        products = ci @ wi.T
        row_scale = max(float(products.abs().max()) / 127, 1e-12)
        rows = torch.round(products / row_scale).clamp(-128, 127).to(torch.int32)
        books.append(
            {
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
        )
        print(f"prepared {name}, {len(points)} samples", flush=True)
    payload = {
        "schema": 1,
        "model": spec.model_id,
        "model_revision": spec.model_revision,
        "dataset": "glue/sst2",
        "dataset_revision": dataset_revision,
        "split": "train",
        "sentences": [0, 64],
        "max_length": 64,
        "scope": "finite INT8 kernel study; additional quantization changes the float model",
        "books": books,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def testbench(expected: list[int], width: int) -> str:
    words = (width + 31) // 32
    if width <= 32:
        access = "static_cast<uint32_t>(dut.y)"
    elif width <= 64:
        access = "static_cast<uint32_t>(dut.y >> (32*w))"
    else:
        access = "dut.y[w]"
    return f"""#include <cstdint>
#include <cstdio>
#include "Vdut.h"
#include "verilated.h"
int main() {{
    Vdut dut;
    FILE* golden = std::fopen("golden.txt", "r");
    if (!golden) return 2;
    auto tick = [&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
    dut.addr=0; tick();
    for (unsigned address=0; address < {len(expected)}; ++address) {{
        dut.addr=(address+1) % {len(expected)};
        tick(); // output corresponds to the previous input register
        for (unsigned w=0; w < {words}; ++w) {{
            unsigned want;
            if (std::fscanf(golden, "%x", &want) != 1) return 3;
            uint32_t got={access};
            if (got != want) {{
                std::printf("FAIL address=%u word=%u got=%x want=%x\\n",address,w,got,want);
                return 1;
            }}
        }}
    }}
    std::fclose(golden); dut.final();
    std::printf("PASS exhaustive addresses={len(expected)} width={width}\\n");
}}
"""


def verify_rtl(build: Path, sv: str, expected: list[int], width: int) -> str:
    tools = toolchain()
    build.mkdir(parents=True, exist_ok=True)
    (build / "design.sv").write_text(sv, encoding="utf-8")
    (build / "encoder.hex").write_text(
        "\n".join(f"{v:0{(width + 3) // 4}x}" for v in expected) + "\n",
        encoding="ascii",
    )
    (build / "golden.txt").write_text(
        "\n".join(
            " ".join(f"{(v >> (32 * w)) & 0xFFFFFFFF:08x}" for w in range((width + 31) // 32))
            for v in expected
        ),
        encoding="ascii",
    )
    (build / "tb.cpp").write_text(testbench(expected, width), encoding="utf-8")
    proc = tools.run(
        tools.verilator,
        "--cc",
        "--exe",
        "--build",
        "-j",
        "2",
        "-Wno-fatal",
        "--top-module",
        "dut",
        "--prefix",
        "Vdut",
        "design.sv",
        "tb.cpp",
        cwd=build,
        timeout=600,
    )
    (build / "verilator-build.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    run = tools.run(tools.guest_path(build / "obj_dir/Vdut"), cwd=build, timeout=120)
    if "PASS exhaustive" not in run.stdout:
        raise RuntimeError(run.stdout + run.stderr)
    (build / "verification.log").write_text(run.stdout, encoding="utf-8")
    return run.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, default=RESULT)
    parser.add_argument("--books", type=int, nargs="+", default=[0])
    parser.add_argument("--kinds", nargs="+", choices=["index", "row"], default=["index"])
    parser.add_argument(
        "--variants", nargs="+", choices=["search", "rom", "dag"], default=["search", "dag"]
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.input)
        return
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")
    source = args.input.read_bytes()
    fixture = json.loads(source)
    result = {
        "schema": 1,
        "fixture_sha256": hashlib.sha256(source).hexdigest(),
        "scope": "baked integer encoder microkernels; not a LUT-LLM accelerator comparison",
        "latency_cycles_after_input_capture": 1,
        "initiation_interval": 1,
        "residency": "baked for ALL candidates; no runtime reload support",
        "part": args.part,
        "target_ns": 4.0,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rows": [],
    }
    if args.verify:
        result["verilator"] = toolchain().run(toolchain().verilator, "--version").stdout.strip()
    if args.measure:
        from lutc.vivado import find_vivado

        result["vivado"] = subprocess.run(
            [find_vivado(), "-version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()
    for book_id in args.books:
        book = fixture["books"][book_id]
        spec = EncoderSpec(tuple(tuple(p) for p in book["centroids"]), book["bits"])
        assignment = assignment_table(spec)
        # Independent scalar oracle over EVERY point, not only calibration data.
        low, mask = 1 << (spec.bits - 1), (1 << spec.bits) - 1
        for address, index in enumerate(assignment):
            x, y = address & mask, address >> spec.bits
            x, y = x - (1 << spec.bits) if x >= low else x, y - (1 << spec.bits) if y >= low else y
            if reference(spec, x, y) != index:
                raise AssertionError(f"oracle mismatch at {address}")
        for kind in args.kinds:
            labels = (
                tuple(range(len(spec.centroids)))
                if kind == "index"
                else tuple(
                    sum((int(v) & 255) << (8 * i) for i, v in enumerate(row))
                    for row in book["product_rows_int8"]
                )
            )
            width = spec.index_bits if kind == "index" else 8 * len(book["product_rows_int8"][0])
            expected = [labels[int(i)] for i in assignment]
            dag, orders = select_dag(expected, spec.bits)
            assert all(dag.evaluate(a) == v for a, v in enumerate(expected))
            print(f"book {book_id} {kind} nodes={len(dag.nodes)} orders={orders}", flush=True)
            for variant in args.variants:
                tag = f"b{book_id}-{kind}-{variant}"
                build = ROOT / "build-synth/centroid-specialization" / tag
                sv = emit_sv(spec, variant, labels=labels, width=width, dag=dag)
                row = {
                    "book": book["name"],
                    "book_id": book_id,
                    "kind": kind,
                    "variant": variant,
                    "addresses": len(expected),
                    "output_bits": width,
                    "orders": orders,
                    "dag_nodes": len(dag.nodes),
                    "unique_output_labels": len(set(labels)),
                    "direct_rom_bits": len(expected) * width,
                    "sv_sha256": hashlib.sha256(sv.encode()).hexdigest(),
                    "software_exhaustive": "PASS",
                }
                if args.verify:
                    print(f"verifying {tag}", flush=True)
                    row["rtl"] = verify_rtl(build, sv, expected, width)
                if args.measure:
                    from lutc.vivado import implement

                    print(f"routing {tag}", flush=True)
                    measured = implement(
                        sv,
                        "dut",
                        build,
                        part=args.part,
                        target_ns=4.0,
                        clocked=True,
                        out_of_context=True,
                        max_dsp=0,
                        stages=1,
                        constrain_ports=True,
                        timeout=1200,
                    )
                    row["routed"] = {k: v for k, v in asdict(measured).items() if k != "log"}
                    row["routed"]["fmax_mhz"] = measured.fmax_mhz
                    row["routed"]["latency_ns"] = measured.latency_ns
                    print(
                        f"{tag} LUT={measured.luts} BRAM={measured.bram} "
                        f"period={measured.achieved_ns}",
                        flush=True,
                    )
                result["rows"].append(row)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
