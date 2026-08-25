"""Generate a deterministic analytical TinyBERT report for the ZCU102.

Run from the repository root with::

    python -m scripts.tinybert_research [--output DIRECTORY]

The report uses the pure planning models in :mod:`lutc`; it does not invoke
synthesis, implementation, or external tools.  Consequently its resource and
latency values are estimates rather than measured hardware results.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from functools import cache
from math import ceil
from pathlib import Path
from typing import Any

from lutc.lowbit import classifier_agreement_study, lut_cost
from lutc.nonlinear import (
    compare_table_sizes_errors,
    exp_error_report,
    gelu_error_report,
    generate_exp_lut,
    generate_gelu_lut,
    generate_reciprocal_seed_lut,
    generate_sqrt_lut,
    reciprocal_error_report,
    sqrt_error_report,
)
from lutc.streaming import (
    ZCU102 as STREAMING_ZCU102,
)
from lutc.streaming import (
    ZCU102_DDR,
    ModelEstimate,
    ResourceUsage,
    TinyBERTLayer,
    attention_storage,
    build_encoder_schedule,
    check_resource_envelope,
    estimate_roofline,
    extrapolate_bert_base,
    tinybert_estimate,
)
from lutc.tiled import (
    TINYBERT_WORKLOADS,
    GemmWorkload,
    TileShape,
    estimate_resources,
    estimate_schedule,
)
from lutc.tiled import (
    ZCU102 as TILED_ZCU102,
)
from lutc.transformer import TinyBertConfig, estimate_operations, estimate_parameters

SCHEMA_VERSION = 1
DEFAULT_SEQUENCE_LENGTH = 128
DEFAULT_CLOCK_HZ = 200_000_000.0
TILE_M_CANDIDATES = (1, 2, 4, 8)
TILE_K_CANDIDATES = (1, 2, 4, 8, 16)
TILE_N_CANDIDATES = (1, 2, 4, 8)

Report = dict[str, Any]


def _schedule_row(workload: GemmWorkload, tile: TileShape) -> Report:
    estimate = estimate_schedule(workload, tile)
    return {
        "name": workload.name,
        "shape": {"m": workload.m, "k": workload.k, "n": workload.n},
        "activation_bits": workload.activation_bits,
        "weight_bits": workload.weight_bits,
        "macs": estimate.macs,
        "tile_grid": {
            "m_tiles": estimate.m_tiles,
            "k_tiles": estimate.k_tiles,
            "n_tiles": estimate.n_tiles,
        },
        "tile_invocations": estimate.tile_invocations,
        "idealized_cycles": estimate.cycles,
        "padded_macs": estimate.padded_macs,
        "mac_utilization": estimate.mac_utilization,
        "ddr_bytes": estimate.ddr_bytes,
        "traffic": asdict(estimate.traffic),
        "arithmetic_intensity_macs_per_byte": estimate.arithmetic_intensity,
    }


def _workloads(weight_bits: int) -> tuple[GemmWorkload, ...]:
    return tuple(
        GemmWorkload(
            workload.name,
            workload.m,
            workload.k,
            workload.n,
            activation_bits=workload.activation_bits,
            weight_bits=weight_bits,
            accumulator_bits=workload.accumulator_bits,
        )
        for workload in TINYBERT_WORKLOADS
    )


@cache
def _select_tile() -> TileShape:
    """Select the best W8 tile over the documented candidate grid."""

    candidates: list[tuple[int, TileShape]] = []
    workloads = _workloads(8)
    for m in TILE_M_CANDIDATES:
        for k in TILE_K_CANDIDATES:
            for n in TILE_N_CANDIDATES:
                tile = TileShape(m, k, n)
                resources = estimate_resources(tile)
                if not resources.fits(TILED_ZCU102):
                    continue
                cycles = sum(
                    ceil(workload.m / m) * ceil(workload.k / k) * ceil(workload.n / n)
                    for workload in workloads
                )
                candidates.append((cycles, tile))
    if not candidates:  # pragma: no cover - the fixed candidate grid always has feasible entries
        raise RuntimeError("no tile candidate fits the ZCU102 resource envelope")

    best_cycles = min(cycles for cycles, _ in candidates)
    finalists = (tile for cycles, tile in candidates if cycles == best_cycles)

    def tie_breaker(tile: TileShape) -> tuple[int, ...]:
        resources = estimate_resources(tile)
        return (
                    sum(estimate_schedule(workload, tile).ddr_bytes for workload in workloads),
                    resources.dsps,
                    resources.bram36,
                    tile.m,
                    tile.k,
                    tile.n,
                )

    return min(finalists, key=tie_breaker)


def _tile_report(tile: TileShape) -> Report:
    variants = {
        label: TileShape(
            tile.m,
            tile.k,
            tile.n,
            a_width=8,
            b_width=weight_bits,
            acc_width=tile.acc_width,
        )
        for label, weight_bits in (("W8", 8), ("W4", 4))
    }
    resources = {label: estimate_resources(value) for label, value in variants.items()}
    return {
        "selection": {
            "objective": "minimum summed idealized cycles across the four W8 projection GEMMs",
            "tie_breakers": [
                "summed useful DDR bytes",
                "DSP estimate",
                "BRAM36 lower bound",
                "lexicographic tile dimensions",
            ],
            "candidate_grid": {
                "m": list(TILE_M_CANDIDATES),
                "k": list(TILE_K_CANDIDATES),
                "n": list(TILE_N_CANDIDATES),
            },
        },
        "shape": {"m": tile.m, "k": tile.k, "n": tile.n},
        "variants": {
            label: {
                "activation_bits": value.a_width,
                "weight_bits": value.b_width,
                "accumulator_bits": value.acc_width,
                "resources": asdict(resources[label]),
                "fits_zcu102": resources[label].fits(TILED_ZCU102),
            }
            for label, value in variants.items()
        },
    }


def _nonlinear_report() -> Report:
    reports = (
        gelu_error_report(generate_gelu_lut()),
        exp_error_report(generate_exp_lut()),
        reciprocal_error_report(generate_reciprocal_seed_lut(), refinement_steps=1),
        sqrt_error_report(generate_sqrt_lut()),
    )
    rows = compare_table_sizes_errors(reports)
    domains = {
        "gelu": "all signed INT8 codes at scale 1/16",
        "max_sub_exp": "256 max-subtracted addresses at step 1/16",
        "reciprocal_1_refine": "integer divisors 1 through 256",
        "integer_sqrt": "unsigned integers 0 through 255",
    }
    return {
        "metric_scope": (
            "Errors are deterministic software-reference errors on each candidate's stated "
            "domain; values across different functions do not share units."
        ),
        "candidates": [
            {
                **asdict(row),
                "table_bytes": (row.table_bits + 7) // 8,
                "domain": domains[row.name],
            }
            for row in rows
        ],
    }


def _model_row(model: ModelEstimate) -> Report:
    return {
        "name": model.name,
        "layers": model.layers,
        "dimensions": {
            "sequence_length": model.layer.sequence,
            "hidden_size": model.layer.hidden,
            "intermediate_size": model.layer.intermediate,
            "attention_heads": model.layer.heads,
            "activation_bits": model.layer.activation_bits,
            "weight_bits": model.layer.weight_bits,
        },
        "encoder_weight_bytes": model.weight_bytes,
        "encoder_operations": model.operations,
        "encoder_traffic_bytes": model.traffic_bytes,
        "fits_pl_ddr_with_one_activation": model.fits(ZCU102_DDR.pl),
        "fits_ps_ddr_with_one_activation": model.fits(ZCU102_DDR.ps),
    }


def build_report() -> Report:
    """Build the report as JSON-compatible Python values."""

    config = TinyBertConfig()
    parameters = {
        f"W{bits}": asdict(estimate_parameters(config, weight_bits=bits)) for bits in (8, 4)
    }
    operations = estimate_operations(config, sequence_length=DEFAULT_SEQUENCE_LENGTH)
    selected = _select_tile()
    tiles = {
        label: TileShape(
            selected.m,
            selected.k,
            selected.n,
            a_width=8,
            b_width=bits,
            acc_width=selected.acc_width,
        )
        for label, bits in (("W8", 8), ("W4", 4))
    }
    schedules = {
        label: [_schedule_row(workload, tiles[label]) for workload in _workloads(bits)]
        for label, bits in (("W8", 8), ("W4", 4))
    }

    layer_w8 = TinyBERTLayer(sequence=DEFAULT_SEQUENCE_LENGTH)
    layer_w4 = TinyBERTLayer(sequence=DEFAULT_SEQUENCE_LENGTH, weight_bits=4)
    storage = attention_storage(layer_w8)
    tiny_models = {
        "W8": tinybert_estimate(DEFAULT_SEQUENCE_LENGTH),
        "W4": ModelEstimate("TinyBERT-4 W4", layer_w4, config.num_hidden_layers),
    }
    operations_per_cycle = 2.0 * tiles["W8"].multipliers
    rooflines = {
        label: estimate_roofline(
            model.operations,
            model.traffic_bytes,
            clock_hz=DEFAULT_CLOCK_HZ,
            operations_per_cycle=operations_per_cycle,
            memory=ZCU102_DDR.pl,
        )
        for label, model in tiny_models.items()
    }
    encoder = build_encoder_schedule(
        layer_w8,
        layers=config.num_hidden_layers,
        clock_hz=DEFAULT_CLOCK_HZ,
        operations_per_cycle=operations_per_cycle,
        memory=ZCU102_DDR.pl,
    )

    tile_resources = estimate_resources(tiles["W8"])
    envelope = check_resource_envelope(
        ResourceUsage(
            luts=tile_resources.luts,
            bram36=tile_resources.bram36,
            dsps=tile_resources.dsps,
        )
    )
    bert_w8 = extrapolate_bert_base(DEFAULT_SEQUENCE_LENGTH)
    bert_w4 = ModelEstimate(
        "BERT-base W4",
        TinyBERTLayer(
            sequence=DEFAULT_SEQUENCE_LENGTH,
            hidden=768,
            intermediate=3_072,
            heads=12,
            weight_bits=4,
        ),
        12,
    )
    agreement = classifier_agreement_study(seed=0, sample_count=32, sequence_length=4)
    lut_groups = tuple(
        lut_cost(group_size=size, weight_bits=4, input_bits=bits)
        for bits in (1, 2, 4, 8)
        for size in (1, 2, 4, 6)
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "report": {
            "name": "TinyBERT analytical research report",
            "deterministic": True,
            "synthesis_performed": False,
            "evidence_level": "analytical_estimate",
        },
        "assumptions": {
            "sequence_length": DEFAULT_SEQUENCE_LENGTH,
            "batch_size": 1,
            "clock_hz": DEFAULT_CLOCK_HZ,
            "pl_ddr_effective_bandwidth_bytes_per_s": (
                ZCU102_DDR.pl.effective_bandwidth_bytes_per_s
            ),
            "tile_cycle_model": (
                "one registered tile invocation per idealized cycle; controller, memory "
                "latency, bandwidth stalls, routing, and timing closure are not modeled"
            ),
            "roofline_model": "perfect overlap; latency is max(compute time, bandwidth time)",
            "scope_note": (
                "transformer parameter totals include embeddings; streaming model totals "
                "cover encoder layers and one resident activation only"
            ),
        },
        "target": {
            "board": TILED_ZCU102.name,
            "part": TILED_ZCU102.part,
            "resources": {
                "luts": STREAMING_ZCU102.luts,
                "flip_flops": STREAMING_ZCU102.flip_flops,
                "bram36": STREAMING_ZCU102.bram36,
                "uram": STREAMING_ZCU102.uram,
                "dsps": STREAMING_ZCU102.dsps,
            },
            "memory": {
                "ps_ddr_capacity_bytes": ZCU102_DDR.ps.capacity_bytes,
                "pl_ddr_capacity_bytes": ZCU102_DDR.pl.capacity_bytes,
            },
        },
        "tinybert": {
            "config": asdict(config),
            "parameters": parameters,
            "operations": {
                **asdict(operations),
                "total_operations": operations.total_operations,
                "total_bytes": operations.total_bytes,
                "scope": "dense model execution; weight traffic uses one byte per parameter",
            },
        },
        "selected_tile": _tile_report(selected),
        "workload_schedules": schedules,
        "nonlinear_candidates": _nonlinear_report(),
        "attention_storage": {
            **asdict(storage),
            "savings_bytes": storage.savings_bytes,
            "full_to_online_ratio": storage.savings_ratio,
            "scope": "one encoder layer, 32-bit score/state accounting",
        },
        "roofline": {
            "operations_per_cycle": operations_per_cycle,
            "precision_variants": {
                label: {
                    **asdict(value),
                    "arithmetic_intensity_operations_per_byte": value.arithmetic_intensity,
                }
                for label, value in rooflines.items()
            },
        },
        "encoder_schedule": {
            "serial_seconds": encoder.serial_seconds,
            "makespan_seconds": encoder.makespan_seconds,
            "overlap_seconds": encoder.overlap_seconds,
            "overlap_fraction": encoder.overlap_fraction,
            "dependencies_satisfied": encoder.dependencies_satisfied(),
            "events": [
                {**asdict(event), "depends_on": list(event.depends_on)}
                for event in encoder.events
            ],
        },
        "resource_envelope": {
            "variant": "W8 selected tile kernel",
            "accounted_usage": asdict(envelope.usage),
            "fits_accounted_resources": envelope.fits,
            "violations": list(envelope.violations),
            "utilization": {
                name: envelope.utilization(name)
                for name in ("luts", "bram36", "dsps")
            },
            "estimated_fields": ["luts", "bram36", "dsps"],
            "unmodeled": [
                "flip-flops",
                "routing",
                "control and address generation",
                "DDR interfaces",
                "timing closure",
            ],
            "qualification": (
                "LUTs cover explicit accumulator adder trees, DSPs assume one per "
                "multiplier, and BRAM36 is a packed single-buffer lower bound."
            ),
        },
        "lowbit_study": {
            "name": agreement.name,
            "sample_count": agreement.sample_count,
            "seed": agreement.seed,
            "prediction_agreement": dict(agreement.variants),
            "qualification": (
                "Deterministic synthetic agreement against the integer reference; "
                "this is neither training nor task accuracy."
            ),
            "lut_group_candidates": [asdict(candidate) for candidate in lut_groups],
        },
        "bert_base_extrapolation": {
            "scope": "encoder-only extrapolation under the same analytical accounting",
            "precision_variants": {
                "W8": _model_row(bert_w8),
                "W4": _model_row(bert_w4),
            },
            "relative_to_tinybert_w8": {
                "weight_bytes_ratio": bert_w8.weight_bytes / tiny_models["W8"].weight_bytes,
                "operations_ratio": bert_w8.operations / tiny_models["W8"].operations,
                "traffic_bytes_ratio": bert_w8.traffic_bytes / tiny_models["W8"].traffic_bytes,
            },
        },
    }


def render_markdown(report: Report) -> str:
    """Render a compact human-readable view of :func:`build_report`."""

    tinybert = report["tinybert"]
    tile = report["selected_tile"]
    storage = report["attention_storage"]
    lines = [
        "# TinyBERT on ZCU102: analytical research report",
        "",
        "This deterministic report contains software-model estimates only. No synthesis,",
        "implementation, timing closure, or hardware measurement was performed.",
        "",
        "## Model",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| Hidden size | {tinybert['config']['hidden_size']:,} |",
        f"| Intermediate size | {tinybert['config']['intermediate_size']:,} |",
        f"| Encoder layers | {tinybert['config']['num_hidden_layers']:,} |",
        f"| Attention heads | {tinybert['config']['num_attention_heads']:,} |",
        f"| Sequence length used | {report['assumptions']['sequence_length']:,} |",
        f"| Parameters | {tinybert['parameters']['W8']['total_parameters']:,} |",
        f"| Dense MACs | {tinybert['operations']['multiply_accumulates']:,} |",
        f"| Estimated total operations | {tinybert['operations']['total_operations']:,} |",
        "",
        "## Selected tile and projection schedules",
        "",
        (
            f"Selected shape: **M{tile['shape']['m']} × K{tile['shape']['k']} × "
            f"N{tile['shape']['n']}**. Both precision variants fit the accounted ZCU102 "
            "resource limits."
        ),
        "",
        "| Precision | Workload | Idealized cycles | MAC utilization | Useful DDR bytes |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for precision in ("W8", "W4"):
        for row in report["workload_schedules"][precision]:
            lines.append(
                f"| {precision} | {row['name']} | {row['idealized_cycles']:,} | "
                f"{row['mac_utilization']:.3f} | {row['ddr_bytes']:,} |"
            )

    lines += [
        "",
        "## Nonlinear candidates",
        "",
        "| Candidate | Domain | Entries | Table bytes | Max absolute error | RMSE |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["nonlinear_candidates"]["candidates"]:
        lines.append(
            f"| {row['name']} | {row['domain']} | {row['table_entries']:,} | "
            f"{row['table_bytes']:,} | {row['max_abs']:.6g} | {row['rmse']:.6g} |"
        )

    lines += [
        "",
        "## Attention storage",
        "",
        f"- Full score matrix: {storage['full_score_bytes']:,} bytes",
        f"- Online state: {storage['online_bytes']:,} bytes",
        f"- Full/online ratio: {storage['full_to_online_ratio']:.2f}×",
        "",
        "## Roofline latency split",
        "",
        "| Precision | Compute (ms) | Bandwidth (ms) | Roofline latency (ms) | Limit |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for precision in ("W8", "W4"):
        row = report["roofline"]["precision_variants"][precision]
        lines.append(
            f"| {precision} | {row['compute_seconds'] * 1e3:.3f} | "
            f"{row['bandwidth_seconds'] * 1e3:.3f} | "
            f"{row['latency_seconds'] * 1e3:.3f} | {row['bottleneck']} |"
        )

    encoder = report["encoder_schedule"]
    envelope = report["resource_envelope"]
    lowbit = report["lowbit_study"]
    lines += [
        "",
        "## Encoder schedule",
        "",
        f"- Events: {len(encoder['events'])}",
        f"- Dependency-safe: {str(encoder['dependencies_satisfied']).lower()}",
        f"- Serial time: {encoder['serial_seconds'] * 1e3:.3f} ms",
        f"- Overlapped makespan: {encoder['makespan_seconds'] * 1e3:.3f} ms",
        f"- Modeled overlap: {encoder['overlap_fraction']:.1%}",
        "",
        "## Resource envelope",
        "",
        f"- Accounted fields fit: {str(envelope['fits_accounted_resources']).lower()}",
        f"- Accounted LUTs: {envelope['accounted_usage']['luts']:,}",
        f"- Accounted DSPs: {envelope['accounted_usage']['dsps']:,}",
        f"- BRAM36 lower bound: {envelope['accounted_usage']['bram36']:,}",
        f"- Unmodeled: {', '.join(envelope['unmodeled'])}",
        "",
        "## Low-bit model study",
        "",
        lowbit["qualification"],
        "",
        "| Variant | Synthetic prediction agreement |",
        "| --- | ---: |",
    ]
    for name in ("W8 clipping", "symmetric W4", "mixed W2/W4", "ternary"):
        lines.append(f"| {name} | {lowbit['prediction_agreement'][name]:.1%} |")
    lines += [
        "",
        "## BERT-base extrapolation",
        "",
        "| Precision | Encoder weights | Encoder operations | Encoder traffic | PL DDR fit |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for precision in ("W8", "W4"):
        row = report["bert_base_extrapolation"]["precision_variants"][precision]
        lines.append(
            f"| {precision} | {row['encoder_weight_bytes']:,} B | "
            f"{row['encoder_operations']:,} | {row['encoder_traffic_bytes']:,} B | "
            f"{str(row['fits_pl_ddr_with_one_activation']).lower()} |"
        )
    lines += [
        "",
        "BERT-base values are encoder-only extrapolations under the same accounting; they",
        "are not benchmark or implementation results.",
        "",
    ]
    return "\n".join(lines)


def write_reports(output: Path, report: Report | None = None) -> tuple[Path, Path]:
    """Write ``tinybert_research.json`` and ``tinybert_research.md``."""

    data = build_report() if report is None else report
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "tinybert_research.json"
    markdown_path = output / "tinybert_research.md"
    json_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    markdown_path.write_text(render_markdown(data), encoding="utf-8", newline="\n")
    return json_path, markdown_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build") / "tinybert-research",
        help="report directory (default: build/tinybert-research)",
    )
    arguments = parser.parse_args(argv)
    json_path, markdown_path = write_reports(arguments.output)
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
