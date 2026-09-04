import numpy as np

from lutc.checkpoint import (
    compare_boundary_archives,
    load_boundary_archive,
    run_checkpoint,
    save_boundary_archive,
)
from lutc.encoder import default_encoder_plans
from lutc.schedule import ARTIX7_200T
from lutc.transformer import ModelManifest, TinyBertConfig, TinyBertWeights, save_model_npz


def test_checkpoint_round_trip_and_exact_boundaries(tmp_path) -> None:
    config = TinyBertConfig(
        vocab_size=12,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=8,
    )
    manifest = ModelManifest(config, "checkpoint-test")
    weights = TinyBertWeights.random(config, seed=3, parameter_bound=2)
    model_path = tmp_path / "model.npz"
    save_model_npz(model_path, manifest, weights)
    states = np.array([[[1, 2, -1, -2], [2, -1, 0, 1]]], dtype=np.int64)
    run = run_checkpoint(
        model_path,
        manifest,
        default_encoder_plans(config, ARTIX7_200T),
        states,
    )
    archive_path = tmp_path / "boundaries.npz"
    save_boundary_archive(archive_path, run)
    restored = load_boundary_archive(archive_path)
    assert compare_boundary_archives(run.boundaries(), restored) == ()
    changed = dict(restored)
    changed["encoder.output"] = changed["encoder.output"].copy()
    changed["encoder.output"].flat[0] += 1
    mismatch = compare_boundary_archives(run.boundaries(), changed)
    assert mismatch[0].name == "encoder.output"
    assert mismatch[0].mismatched_elements == 1
