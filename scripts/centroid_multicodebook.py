"""TinyBERT multi-codebook scaling for runtime search versus compiled DAGs.

The experiment reconstructs the centroid-assignment seam of LUT-LLM on the
pinned TinyBERT/SST-2 checkpoint. It is deliberately not labelled as an
official LUT-LLM artifact result. Runtime search loads one 64-entry codebook
into reusable registers. The LUTC candidate bakes several position-specific
codebooks into a shared multi-root decision DAG. A direct assignment ROM is the
memory-heavy reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from math import ceil, log2
from pathlib import Path

from lutc.centroid import (
    EncoderSpec,
    MultiDecisionDag,
    assignment_table,
    compile_multi_dag,
    select_multi_dag,
)
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
OUTPUT = ROOT / "docs/measurements/centroid-multicodebook--tinybert-q.json"
BUILD = ROOT / "build-synth/centroid-multicodebook"


def _choose_encode_scale(points, centroids, assign_linf, policy: str) -> tuple[float, dict]:
    """Choose one scalar encoding scale and report calibration fidelity."""
    import torch

    maximum = max(float(points.abs().max()), 1e-12)
    baseline = 127.0 / maximum
    official = assign_linf(points, centroids)
    if policy == "range":
        candidates = [baseline]
    else:
        candidates = (baseline * torch.logspace(-0.30103, 0.30103, 33)).tolist()
    best = None
    for candidate in candidates:
        encoded_points = torch.round(points * candidate).clamp(-128, 127)
        encoded_centroids = torch.round(centroids * candidate).clamp(-128, 127)
        selected = assign_linf(encoded_points, encoded_centroids)
        matches = int((selected == official).sum())
        saturation = int((points.abs() * candidate > 127).sum())
        unique = int(torch.unique(encoded_centroids, dim=0).shape[0])
        score = (matches, -saturation, unique, -abs(candidate - baseline))
        if best is None or score > best[0]:
            best = (score, float(candidate), matches, saturation, unique)
    assert best is not None
    _, scale, matches, saturation, unique = best
    return scale, {
        "policy": policy,
        "baseline_range_encode_scale": baseline,
        "calibration_samples": int(points.shape[0]),
        "assignment_mismatches": int(points.shape[0]) - matches,
        "assignment_agreement": matches / int(points.shape[0]),
        "saturated_coordinates": saturation,
        "unique_quantized_centroids": unique,
    }


def prepare(output: Path, count: int, scale_policy: str = "assignment") -> None:
    """Fit one finite INT8 codebook for each Q-input coordinate pair."""
    if not 1 <= count <= 156:
        raise ValueError("TinyBERT Q has exactly 156 two-coordinate positions")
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
    data_path = hf_hub_download(
        "glue",
        "sst2/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=spec.dataset_revision,
        local_files_only=True,
    )
    sentences = pq.read_table(data_path, columns=["sentence"]).slice(0, 64)[
        "sentence"
    ].to_pylist()
    batch = tokenizer(sentences, padding=True, truncation=True, max_length=64, return_tensors="pt")
    module_name = "bert.encoder.layer.0.attention.self.query"
    module = dict(model.named_modules())[module_name]
    captured = None

    def capture(_module, inputs):
        nonlocal captured
        captured = inputs[0].detach().clone()

    handle = module.register_forward_pre_hook(capture)
    with torch.no_grad():
        model(**batch)
    handle.remove()
    if captured is None:
        raise RuntimeError("failed to capture the Q-projection input")
    points_by_channel = captured[batch["attention_mask"].bool()]
    books = []
    for pair_position in range(count):
        points = points_by_channel[:, 2 * pair_position : 2 * pair_position + 2].contiguous()
        centroids = kmeans_codebook(points, 64)
        encode_scale, scale_report = _choose_encode_scale(
            points, centroids, assign_linf, scale_policy
        )
        decode_scale = 1.0 / encode_scale
        encoded_points = torch.round(points * encode_scale).clamp(-128, 127)
        encoded_centroids = torch.round(centroids * encode_scale).clamp(-128, 127)
        float_assignment = assign_linf(points, centroids)
        integer_assignment = assign_linf(encoded_points, encoded_centroids)
        books.append(
            {
                "pair_position": pair_position,
                "bits": 8,
                "samples": len(points),
                "activation_scale": decode_scale,
                "encode_scale": encode_scale,
                "scale_calibration": scale_report,
                "centroids": encoded_centroids.to(torch.int32).tolist(),
                "float_centroids": centroids.tolist(),
                "float_to_integer_assignment_disagreements": int(
                    (float_assignment != integer_assignment).sum()
                ),
            }
        )
        if (pair_position + 1) % 16 == 0 or pair_position + 1 == count:
            print(f"prepared {pair_position + 1}/{count} Q codebooks", flush=True)
    payload = {
        "schema": 1,
        "model": spec.model_id,
        "model_revision": spec.model_revision,
        "dataset": "glue/sst2",
        "dataset_revision": spec.dataset_revision,
        "split": "train",
        "sentences": [0, 64],
        "module": module_name,
        "scope": (
            "position-specific finite INT8 codebooks fitted from cached TinyBERT activations; "
            "not LUT-LLM author codebooks"
        ),
        "books": books,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"-> {output}")


def _runtime_search_sv(
    bits: int = 8, centroids: int = 64, *, module_name: str = "dut"
) -> str:
    iw = max(1, (centroids - 1).bit_length())
    lines = [
        f"module {module_name}(input logic clk, input logic load,",
        f"input logic [{iw - 1}:0] load_index, input logic [{2 * bits - 1}:0] centroid_pair,",
        f"input logic [{2 * bits - 1}:0] addr, output logic [{iw - 1}:0] y);",
        f"logic signed [{bits - 1}:0] cx [0:{centroids - 1}];",
        f"logic signed [{bits - 1}:0] cy [0:{centroids - 1}];",
        f"logic [{2 * bits - 1}:0] a;",
        "always_ff @(posedge clk) begin",
        "  a <= addr;",
        f"  if (load) begin cx[load_index] <= centroid_pair[{bits - 1}:0];",
        f"    cy[load_index] <= centroid_pair[{2 * bits - 1}:{bits}]; end",
        "end",
    ]
    active = []
    for index in range(centroids):
        lines += [
            f"wire signed [{bits}:0] dx{index} = "
            f"$signed({{a[{bits - 1}],a[{bits - 1}:0]}}) - "
            f"$signed({{cx[{index}][{bits - 1}],cx[{index}]}});",
            f"wire signed [{bits}:0] dy{index} = "
            f"$signed({{a[{2 * bits - 1}],a[{2 * bits - 1}:{bits}]}}) - "
            f"$signed({{cy[{index}][{bits - 1}],cy[{index}]}});",
            f"wire [{bits}:0] ux{index} = dx{index}[{bits}] ? -dx{index} : dx{index};",
            f"wire [{bits}:0] uy{index} = dy{index}[{bits}] ? -dy{index} : dy{index};",
            f"wire [{bits}:0] d{index} = ux{index} > uy{index} ? ux{index} : uy{index};",
            f"wire [{iw - 1}:0] i{index} = {iw}'d{index};",
        ]
        active.append((f"d{index}", f"i{index}"))
    counter = 0
    while len(active) > 1:
        following = []
        for offset in range(0, len(active), 2):
            if offset + 1 == len(active):
                following.append(active[offset])
                continue
            left_distance, left_index = active[offset]
            right_distance, right_index = active[offset + 1]
            distance, index = f"td{counter}", f"ti{counter}"
            lines += [
                f"wire [{bits}:0] {distance} = {left_distance} <= {right_distance} ? "
                f"{left_distance} : {right_distance};",
                f"wire [{iw - 1}:0] {index} = {left_distance} <= {right_distance} ? "
                f"{left_index} : {right_index};",
            ]
            following.append((distance, index))
            counter += 1
        active = following
    lines += [f"always_ff @(posedge clk) y <= {active[0][1]};", "endmodule", ""]
    return "\n".join(lines)


def _dag_bank_sv(dag: MultiDecisionDag, width: int = 6) -> str:
    book_bits = max(1, ceil(log2(len(dag.roots))))
    lines = [
        "module dut(input logic clk,",
        f"input logic [{book_bits - 1}:0] book, input logic [15:0] addr,",
        f"output logic [{width - 1}:0] y);",
        "logic [15:0] a;",
        f"logic [{book_bits - 1}:0] selected_book;",
        "always_ff @(posedge clk) begin a <= addr; selected_book <= book; end",
    ]

    def ref(node: int) -> str:
        return f"{width}'d{-node - 1}" if node < 0 else f"n{node}"

    for index, (bit, low, high) in enumerate(dag.nodes):
        lines.append(f"wire [{width - 1}:0] n{index} = a[{bit}] ? {ref(high)} : {ref(low)};")
    lines += [f"logic [{width - 1}:0] value;", "always_comb case (selected_book)"]
    for book, root in enumerate(dag.roots):
        lines.append(f"{book_bits}'d{book}: value = {ref(root)};")
    lines += [
        "default: value = '0;",
        "endcase",
        "always_ff @(posedge clk) y <= value;",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _rom_bank_sv(count: int, width: int = 6) -> str:
    book_bits = max(1, ceil(log2(count)))
    depth = count * 65_536
    return f"""module dut(input logic clk,
input logic [{book_bits - 1}:0] book, input logic [15:0] addr,
output logic [{width - 1}:0] y);
logic [15:0] a;
logic [{book_bits - 1}:0] selected_book;
(* rom_style = "block" *) logic [{width - 1}:0] mem [0:{depth - 1}];
initial $readmemh("encoder.hex", mem);
always_ff @(posedge clk) begin
  a <= addr; selected_book <= book;
  y <= mem[{{selected_book, a}}];
end
endmodule
"""


def _golden(build: Path, tables: list[list[int]]) -> None:
    build.mkdir(parents=True, exist_ok=True)
    (build / "golden.txt").write_text(
        "\n".join(str(value) for table in tables for value in table) + "\n",
        encoding="ascii",
    )


def _rom_hex(build: Path, tables: list[list[int]]) -> None:
    (build / "encoder.hex").write_text(
        "\n".join(f"{value:02x}" for table in tables for value in table) + "\n",
        encoding="ascii",
    )


def _bank_testbench(count: int) -> str:
    return f"""#include <cstdio>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *gold=std::fopen("golden.txt","r"); if (!gold) return 2;
  auto tick=[&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
  for (unsigned book=0; book<{count}; ++book) {{
    dut.book=book; dut.addr=0; tick();
    for (unsigned address=0; address<65536; ++address) {{
      dut.addr=(address+1)&65535; tick();
      unsigned want; if (std::fscanf(gold,"%u",&want)!=1) return 3;
      if (dut.y!=want) {{
        std::printf("FAIL book=%u address=%u got=%u want=%u\\n",book,address,dut.y,want);
        return 1;
      }}
    }}
  }}
  std::printf("PASS books={count} addresses={count * 65_536}\\n");
  std::fclose(gold); dut.final(); return 0;
}}
"""


def _runtime_testbench(books: list[dict]) -> str:
    loads = []
    for book, payload in enumerate(books):
        for index, (x, y) in enumerate(payload["centroids"]):
            packed = (int(x) & 255) | ((int(y) & 255) << 8)
            loads.append(f"load({index}, 0x{packed:04x});")
        loads += [
            "dut.addr=0; tick();",
            "for (unsigned address=0; address<65536; ++address) {",
            "  dut.addr=(address+1)&65535; tick();",
            "  unsigned want; if (std::fscanf(gold,\"%u\",&want)!=1) return 3;",
            f"  if (dut.y!=want) {{ std::printf(\"FAIL book={book} "
            "address=%u got=%u want=%u\\n\",address,dut.y,want); return 1; }",
            "}",
        ]
    body = "\n  ".join(loads)
    return f"""#include <cstdio>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *gold=std::fopen("golden.txt","r"); if (!gold) return 2;
  auto tick=[&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
  auto load=[&](unsigned index,unsigned pair) {{
    dut.load=1; dut.load_index=index; dut.centroid_pair=pair; tick(); dut.load=0;
  }};
  dut.load=0; dut.addr=0; tick();
  {body}
  std::printf("PASS books={len(books)} addresses={len(books) * 65_536}\\n");
  std::fclose(gold); dut.final(); return 0;
}}
"""


def _verify(build: Path, sv: str, testbench: str) -> str:
    tools = toolchain()
    build.mkdir(parents=True, exist_ok=True)
    (build / "design.sv").write_text(sv, encoding="utf-8")
    (build / "tb.cpp").write_text(testbench, encoding="utf-8")
    compiled = tools.run(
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
        timeout=1200,
    )
    (build / "verilator-build.log").write_text(
        compiled.stdout + compiled.stderr, encoding="utf-8"
    )
    run = tools.run(tools.guest_path(build / "obj_dir/Vdut"), cwd=build, timeout=600)
    if "PASS" not in run.stdout:
        raise RuntimeError(run.stdout + run.stderr)
    return run.stdout.strip()


def _route(sv: str, build: Path, part: str, target_ns: float = 4.0):
    from lutc.vivado import implement

    measured = implement(
        sv,
        "dut",
        build,
        part=part,
        target_ns=target_ns,
        clocked=True,
        out_of_context=True,
        max_dsp=0,
        stages=1,
        constrain_ports=True,
        timeout=1800,
    )
    result = {key: value for key, value in asdict(measured).items() if key != "log"}
    result["achieved_ns"] = measured.achieved_ns
    result["fmax_mhz"] = measured.fmax_mhz
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--prepare-books", type=int, default=156)
    parser.add_argument("--scale-policy", choices=("range", "assignment"), default="assignment")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["runtime", "dag", "rom"],
        default=["runtime", "dag", "rom"],
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=4.0)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.fixture, args.prepare_books, args.scale_policy)
        return
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")
    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    maximum = max(args.counts)
    if min(args.counts) < 1 or maximum > len(fixture["books"]):
        parser.error("requested count is outside the prepared fixture")
    books = fixture["books"][:maximum]
    specs = [
        EncoderSpec(tuple(tuple(int(value) for value in pair) for pair in book["centroids"]), 8)
        for book in books
    ]
    all_tables = [assignment_table(spec).astype(int).tolist() for spec in specs]
    result = {
        "schema": 1,
        "scope": fixture.get(
            "scope", "matched TinyBERT reconstruction; not an official LUT-LLM artifact result"
        ),
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "model": fixture["model"],
        "module": fixture["module"],
        "numeric_semantics": fixture.get(
            "numeric_semantics",
            "two INT8 coordinates, 64 INT8 centroids, L-inf, lowest-index ties",
        ),
        "target": {"part": args.part, "vivado_target_ns": args.target_ns, "max_dsp": 0},
        "schedule": {
            "runtime_search_configuration_cycles_per_book": 64,
            "dag_configuration_cycles_per_book": 0,
            "initiation_interval_after_configuration": 1,
            "registered_input_and_output": True,
        },
        "rows": [],
    }
    if args.verify:
        result["verilator"] = toolchain().run(toolchain().verilator, "--version").stdout.strip()

    if "runtime" in args.variants:
        build = BUILD / f"runtime-{maximum}books-verified"
        sv = _runtime_search_sv()
        _golden(build, all_tables)
        row = {
            "variant": "runtime_search",
            "books_verified": maximum,
            "resident_books": 1,
            "codebook_payload_bits": maximum * 64 * 16,
            "resident_codebook_ff_bits": 64 * 16,
            "configuration_cycles_per_book": 64,
        }
        if args.verify:
            print(f"verifying reusable runtime search across {maximum} books", flush=True)
            row["rtl"] = _verify(build, sv, _runtime_testbench(books))
        if args.measure:
            print("routing reusable runtime search", flush=True)
            row["routed"] = _route(sv, build, args.part, args.target_ns)
        result["rows"].append(row)
        # Write after EVERY row, not once per count after both the dag and
        # rom variants finish: a 32-book run once had its (successful,
        # hours-long) dag result silently lost because the rom variant
        # that followed it in the same count iteration hung before ever
        # reaching Vivado, and nothing had been flushed to disk yet.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    for count in args.counts:
        tables = all_tables[:count]
        selected, orders = select_multi_dag(tables, 8)
        separate = compile_multi_dag(tables, selected.order, share=False)
        if args.verify:
            for book, table in enumerate(tables):
                mismatch = any(
                    selected.evaluate(book, address) != value
                    for address, value in enumerate(table)
                )
                if mismatch:
                    raise AssertionError(f"shared DAG mismatch in book {book}")
        if "dag" in args.variants:
            build = BUILD / f"dag-{count}books"
            row = {
                "variant": "shared_dag",
                "books": count,
                "shared_nodes": len(selected.nodes),
                "independent_nodes": len(separate.nodes),
                "node_reduction_percent": 100 * (1 - len(selected.nodes) / len(separate.nodes)),
                "orders": orders,
                "configuration_cycles_per_book": 0,
                "codebook_payload_bits": 0,
                "resident_codebook_ff_bits": 0,
            }
            sv = ""
            if args.verify or args.measure:
                sv = _dag_bank_sv(selected)
                _golden(build, tables)
            if args.verify:
                print(f"verifying shared DAG bank with {count} books", flush=True)
                row["rtl"] = _verify(build, sv, _bank_testbench(count))
            if args.measure:
                print(f"routing shared DAG bank with {count} books", flush=True)
                row["routed"] = _route(sv, build, args.part, args.target_ns)
            result["rows"].append(row)
            # Write after EVERY row, not once per count after both the dag
            # and rom variants finish: a 32-book run once had its
            # (successful, hours-long) dag result silently lost because the
            # rom variant that followed it in the same count iteration hung
            # before ever reaching Vivado, and nothing had been flushed yet.
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if "rom" in args.variants:
            build = BUILD / f"rom-{count}books"
            row = {
                "variant": "assignment_rom",
                "books": count,
                "logical_bits": count * 65_536 * 6,
                "configuration_cycles_per_book": 0,
            }
            sv = ""
            if args.verify or args.measure:
                sv = _rom_bank_sv(count)
                _golden(build, tables)
                _rom_hex(build, tables)
            if args.verify:
                print(f"verifying assignment ROM with {count} books", flush=True)
                row["rtl"] = _verify(build, sv, _bank_testbench(count))
            if args.measure:
                print(f"routing assignment ROM with {count} books", flush=True)
                row["routed"] = _route(sv, build, args.part, args.target_ns)
            result["rows"].append(row)
        # Write after EVERY row, not once per count after both the dag and
        # rom variants finish: a 32-book run once had its (successful,
        # hours-long) dag result silently lost because the rom variant
        # that followed it in the same count iteration hung before ever
        # reaching Vivado, and nothing had been flushed to disk yet.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"books={count} shared_nodes={len(selected.nodes)} "
            f"independent_nodes={len(separate.nodes)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
