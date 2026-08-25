"""Contract tests for the deterministic TinyBERT research report."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.tinybert_research import build_report, main, render_markdown, write_reports

EXPECTED_SECTIONS = {
    "schema_version",
    "report",
    "assumptions",
    "target",
    "tinybert",
    "selected_tile",
    "workload_schedules",
    "nonlinear_candidates",
    "lowbit_study",
    "attention_storage",
    "roofline",
    "encoder_schedule",
    "resource_envelope",
    "bert_base_extrapolation",
}


def test_report_is_deterministic_and_has_complete_schema() -> None:
    first = build_report()
    second = build_report()

    assert first == second
    assert set(first) == EXPECTED_SECTIONS
    assert first["schema_version"] == 1
    assert first["report"] == {
        "name": "TinyBERT analytical research report",
        "deterministic": True,
        "synthesis_performed": False,
        "evidence_level": "analytical_estimate",
    }

    config = first["tinybert"]["config"]
    assert config["hidden_size"] == 312
    assert config["intermediate_size"] == 1_200
    assert config["num_hidden_layers"] == 4
    assert first["tinybert"]["parameters"]["W4"]["packed_bytes"] * 2 == (
        first["tinybert"]["parameters"]["W8"]["packed_bytes"]
    )
    assert first["tinybert"]["operations"]["multiply_accumulates"] > 0


def test_tile_schedules_storage_and_resource_claims_are_bounded() -> None:
    report = build_report()

    assert all(
        variant["fits_zcu102"]
        for variant in report["selected_tile"]["variants"].values()
    )
    assert set(report["workload_schedules"]) == {"W8", "W4"}
    for precision, rows in report["workload_schedules"].items():
        assert len(rows) == 4
        assert all(row["weight_bits"] == int(precision[1:]) for row in rows)
        assert all(0 < row["mac_utilization"] <= 1 for row in rows)
        assert all(row["idealized_cycles"] == row["tile_invocations"] for row in rows)

    storage = report["attention_storage"]
    assert storage["full_score_bytes"] > storage["online_bytes"] > 0
    assert storage["savings_bytes"] == storage["full_score_bytes"] - storage["online_bytes"]

    envelope = report["resource_envelope"]
    assert envelope["fits_accounted_resources"]
    assert envelope["violations"] == []
    assert set(envelope["estimated_fields"]) == {"luts", "bram36", "dsps"}
    assert {"flip-flops", "routing", "timing closure"} <= set(envelope["unmodeled"])
    assert report["encoder_schedule"]["dependencies_satisfied"]


def test_temp_output_round_trips_and_disclaims_hardware_evidence(tmp_path: Path) -> None:
    json_path, markdown_path = write_reports(tmp_path)
    assert (json_path.name, markdown_path.name) == (
        "tinybert_research.json",
        "tinybert_research.md",
    )
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")

    assert parsed == build_report()
    assert markdown == render_markdown(parsed)
    assert "No synthesis" in markdown
    assert "not benchmark or implementation results" in markdown
    assert "measured throughput" not in markdown.lower()
    assert "timing met" not in markdown.lower()
    assert main(["--output", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "tinybert_research.json").is_file()
    assert (tmp_path / "cli" / "tinybert_research.md").is_file()
