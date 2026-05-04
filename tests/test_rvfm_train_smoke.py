from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.aerotrack.ingest import build_synthetic_volume
from src.aerotrack.models.rvfm import RVFMTensorConfig, save_npz_shard, tensorize_volume
from src.aerotrack.models.rvfm.config import model_config_from_mapping
from src.aerotrack.models.rvfm.data import (
    RVFMNPZShardDataset,
    RVFMShardFilterConfig,
    compute_npz_shard_quality,
    filter_npz_shards_by_metadata,
    filter_npz_shards_by_quality,
    find_npz_shards,
)
from src.aerotrack.models.rvfm.evaluate import (
    _next_calibration_score,
    calibrate_next_residual_scale,
    evaluate_next_volume,
    evaluate_reconstruction,
    temporal_persistence_patches,
)
from src.aerotrack.models.rvfm.gates import rvfm_gate_report, rvfm_next_gate_report
from src.aerotrack.models.rvfm.next_volume import RadarVideoNextVolumePredictor
from src.aerotrack.models.rvfm.train import (
    RVFMSamplingConfig,
    RVFMValidationConfig,
    load_train_config,
    train_mae_smoke,
    train_next_volume,
)
from src.aerotrack.models.rvfm.transfer import (
    RVFMTransferConfig,
    class_label,
    raw_summary_features,
    run_hardcases_patch_transfer,
    run_hardcases_transfer,
)


def _write_tiny_shards(root: Path, *, count: int = 2, target_time: int = 2) -> Path:
    for idx in range(count):
        volume = build_synthetic_volume(T=target_time, A=16, R=16, seed=100 + idx)
        clip = tensorize_volume(
            volume,
            RVFMTensorConfig(target_time=target_time, target_azimuth=16, target_range=16),
            metadata={
                "case_id": f"tiny_{idx:02d}",
                "case_class": "H0_CLEAR",
                "radar_id": "KTLX",
                "split": "train" if idx % 2 == 0 else "validation",
            },
        )
        save_npz_shard(clip, root / f"tiny_{idx:02d}" / "clip_000000.npz")
    return root


def _write_tiny_transfer_shards(root: Path) -> Path:
    rows = (
        ("train_h0", "H0_CLEAR", "train", 110),
        ("train_h1", "H1_REAL_WEAK", "train", 111),
        ("validation_h0", "H0_PRECIP", "validation", 112),
        ("validation_h1", "H1_SYNTH_INJECTED", "validation", 113),
        ("test_h0", "H0_CLUTTER_AP", "test", 114),
        ("test_h1", "H1_REAL_STRONG", "test", 115),
    )
    for case_id, case_class, split, seed in rows:
        volume = build_synthetic_volume(T=3, A=16, R=16, seed=seed)
        clip = tensorize_volume(
            volume,
            RVFMTensorConfig(target_time=3, target_azimuth=16, target_range=16),
            metadata={
                "case_id": case_id,
                "case_class": case_class,
                "radar_id": "KTLX",
                "split": split,
            },
        )
        save_npz_shard(clip, root / case_id / "clip_000000.npz")
    return root


def _write_tiny_patch_transfer_shards(root: Path) -> Path:
    rows = (
        ("train_h0", "H0_CLEAR", "train", 210, False),
        ("train_h1", "H1_SYNTH_INJECTED", "train", 211, True),
        ("validation_h0", "H0_CLEAR", "validation", 212, False),
        ("validation_h1", "H1_SYNTH_INJECTED", "validation", 213, True),
        ("test_h0", "H0_PRECIP", "test", 214, False),
        ("test_h1", "H1_SYNTH_INJECTED", "test", 215, True),
    )
    for case_id, case_class, split, seed, include_signal in rows:
        volume = build_synthetic_volume(T=3, A=16, R=16, include_signal=include_signal, seed=seed)
        clip = tensorize_volume(
            volume,
            RVFMTensorConfig(target_time=3, target_azimuth=16, target_range=16),
            metadata={
                "case_id": case_id,
                "case_class": case_class,
                "radar_id": "KTLX",
                "split": split,
                "source_case_id": case_id.replace("h1", "h0") if case_class == "H1_SYNTH_INJECTED" else case_id,
            },
        )
        save_npz_shard(clip, root / case_id / "clip_000000.npz")
    return root


def test_model_config_from_mapping_reads_json_shape_fields() -> None:
    payload = json.loads(Path("configs/rvfm/rvfm_smoke_tiny.json").read_text(encoding="utf-8"))

    cfg = model_config_from_mapping(payload)

    assert cfg.data_channels == 9
    assert cfg.aux_channels == 10
    assert cfg.patch.as_tuple() == (1, 1, 8, 8)
    assert cfg.encoder.hidden_dim == 32
    assert cfg.decoder.hidden_dim == 24


def test_npz_shard_dataset_finds_and_loads_tensors(tmp_path: Path) -> None:
    root = _write_tiny_shards(tmp_path)

    shards = find_npz_shards(root)
    dataset = RVFMNPZShardDataset(shards)
    row = dataset[0]

    assert len(shards) == 2
    assert row["x_data"].shape == (2, 1, 16, 16, 9)
    assert row["x_aux"].shape == (2, 1, 16, 16, 10)
    assert row["valid_mask"].shape == (2, 1, 16, 16, 9)
    assert row["missing_mask"].shape == (2, 1, 16, 16, 9)
    assert str(row["case_id"]).startswith("tiny_")
    assert row["case_class"] == "H0_CLEAR"
    assert row["radar_id"] == "KTLX"


def test_npz_shard_metadata_filter_by_split(tmp_path: Path) -> None:
    root = _write_tiny_shards(tmp_path, count=3)

    shards = find_npz_shards(root)
    train_shards = filter_npz_shards_by_metadata(shards, splits=("train",))
    validation_shards = filter_npz_shards_by_metadata(shards, splits=("validation",))

    assert len(train_shards) == 2
    assert len(validation_shards) == 1


def test_npz_shard_quality_filter_removes_non_reflectivity_targets(tmp_path: Path) -> None:
    root = _write_tiny_shards(tmp_path, count=2)
    bad = sorted(find_npz_shards(root))[0]
    clip = tensorize_volume(
        build_synthetic_volume(T=2, A=16, R=16, seed=909),
        RVFMTensorConfig(target_time=2, target_azimuth=16, target_range=16),
        metadata={"case_id": "bad_ref_target", "case_class": "H0_CLEAR", "split": "train"},
    )
    ref_idx = clip.data_channels.index("reflectivity_dbz")
    clip.valid_mask[-1, ..., ref_idx] = False
    save_npz_shard(clip, bad)

    quality = compute_npz_shard_quality(bad)
    filtered = filter_npz_shards_by_quality(
        find_npz_shards(root),
        RVFMShardFilterConfig(min_target_reflectivity_valid_fraction=0.5),
    )

    assert quality["target_reflectivity_valid_fraction"] == 0.0
    assert bad not in filtered
    assert len(filtered) == 1


def test_npz_shard_quality_filter_can_require_real_target(tmp_path: Path) -> None:
    root = _write_tiny_shards(tmp_path, count=1)
    shard = find_npz_shards(root)[0]
    clip = tensorize_volume(
        build_synthetic_volume(T=2, A=16, R=16, seed=910),
        RVFMTensorConfig(target_time=3, target_azimuth=16, target_range=16),
        metadata={
            "case_id": "padded_target",
            "case_class": "H0_CLEAR",
            "split": "train",
            "original_time_count": 2,
        },
    )
    save_npz_shard(clip, shard)

    quality = compute_npz_shard_quality(shard)
    filtered = filter_npz_shards_by_quality(find_npz_shards(root), RVFMShardFilterConfig(require_real_target=True))

    assert quality["target_is_padded"] is True
    assert filtered == ()


def test_raw_summary_features_and_transfer_labels() -> None:
    x = torch.zeros(3, 1, 8, 8, 9).numpy().astype("float32")
    valid = torch.ones(3, 1, 8, 8, 9).numpy().astype(bool)
    x[..., 0] = 2.0
    x[-1, ..., 0] = 4.0

    features = raw_summary_features(x, valid)

    assert features.shape == (90,)
    assert class_label("H1_REAL_WEAK") == 1
    assert class_label("H0_PRECIP") == 0
    assert class_label("U_AMBIG") is None
    assert class_label("DAYTIME_INSECT") is None
    assert class_label("DAYTIME_INSECT", include_daytime_insect_as_positive=True) == 1


def test_train_mae_smoke_writes_metrics_and_checkpoint(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards")
    out_dir = tmp_path / "run"
    cfg = load_train_config("configs/rvfm/rvfm_smoke_tiny.json")

    result = train_mae_smoke(shard_root=shard_root, config=cfg, out_dir=out_dir, max_steps=2)

    assert result["max_steps"] == 2
    assert result["num_shards"] == 2
    assert result["device"] == "cpu"
    assert result["last_loss"] is not None
    assert result["last_zero_baseline_loss"] is not None
    assert result["last_persistence_baseline_loss"] is not None
    assert result["logs"][0]["loss_over_persistence_baseline"] is not None
    assert Path(result["checkpoint_path"]).exists()
    assert (out_dir / "metrics.json").exists()


def test_temporal_persistence_patches_shift_previous_volume() -> None:
    cfg = load_train_config("configs/rvfm/rvfm_smoke_tiny.json").model
    x_data = torch.zeros(1, 2, 1, 16, 16, 9)
    x_data[:, 0] = 2.0
    x_data[:, 1] = 5.0

    patches = temporal_persistence_patches(x_data, cfg)

    assert patches.shape == (1, 8, cfg.patch_data_dim)
    assert torch.isclose(patches.mean(), torch.tensor(2.0))


def test_evaluate_reconstruction_writes_baseline_metrics(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards")
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    cfg = load_train_config("configs/rvfm/rvfm_smoke_tiny.json")
    train_result = train_mae_smoke(shard_root=shard_root, config=cfg, out_dir=train_dir, max_steps=1)

    result = evaluate_reconstruction(
        shard_root=shard_root,
        checkpoint=train_result["checkpoint_path"],
        config=cfg,
        out_dir=eval_dir,
    )

    assert result["num_shards"] == 2
    assert result["num_batches"] == 2
    assert result["model_loss"] is not None
    assert result["zero_baseline_loss"] is not None
    assert result["persistence_baseline_loss"] is not None
    assert "reflectivity_dbz" in result["channel_losses"]["model"]
    assert result["batches"][0]["case_classes"] == ["H0_CLEAR"]
    assert result["batches"][0]["masked_valid_fraction"] is not None
    assert "high_valid_fraction_ge_0.8" in result["subsets"]
    assert (eval_dir / "reconstruction_metrics.json").exists()


def test_train_and_evaluate_next_volume_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next", count=2, target_time=3)
    train_dir = tmp_path / "next_train"
    eval_dir = tmp_path / "next_eval"
    cfg = load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json")

    train_result = train_next_volume(
        shard_root=shard_root,
        config=cfg,
        out_dir=train_dir,
        max_steps=1,
        splits=("train",),
    )
    result = evaluate_next_volume(
        shard_root=shard_root,
        checkpoint=train_result["checkpoint_path"],
        config=cfg,
        out_dir=eval_dir,
        splits=("validation",),
    )

    assert train_result["num_shards"] == 1
    assert train_result["splits"] == ["train"]
    assert result["num_shards"] == 1
    assert result["splits"] == ["validation"]
    assert result["model_loss"] is not None
    assert result["persistence_baseline_loss"] is not None
    assert result["batches"][0]["target_valid_fraction"] is not None
    assert "reflectivity_dbz" in result["channel_losses"]["model"]
    assert (eval_dir / "next_volume_metrics.json").exists()

    persistence_result = evaluate_next_volume(
        shard_root=shard_root,
        checkpoint=train_result["checkpoint_path"],
        config=cfg,
        residual_scale=0.0,
        splits=("validation",),
    )
    assert persistence_result["residual_scale"] == 0.0
    assert persistence_result["model_loss"] == persistence_result["persistence_baseline_loss"]


def test_hardcases_transfer_smoke_writes_artifacts(tmp_path: Path) -> None:
    shard_root = _write_tiny_transfer_shards(tmp_path / "transfer_shards")
    out_dir = tmp_path / "transfer_out"
    cfg = load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json")
    checkpoint = tmp_path / "tiny_next.pt"
    torch.save({"model_state_dict": RadarVideoNextVolumePredictor(cfg.model).state_dict()}, checkpoint)

    result = run_hardcases_transfer(
        shard_root=shard_root,
        config=cfg,
        checkpoint=checkpoint,
        out_dir=out_dir,
        transfer_config=RVFMTransferConfig(
            feature_sets=("raw", "rvfm", "raw_rvfm"),
            epochs=2,
            batch_size=2,
        ),
    )

    assert result["num_labeled_clips"] == 6
    assert set(result["feature_sets"]) == {"raw", "rvfm", "raw_rvfm"}
    assert (out_dir / "transfer_metrics.json").exists()
    assert (out_dir / "transfer_clip_scores.csv").exists()
    assert (out_dir / "transfer_case_scores.csv").exists()
    for feature_set in result["feature_sets"].values():
        assert "0.05" in feature_set["thresholds"]
        assert feature_set["num_train_examples"] == 2


def test_hardcases_patch_transfer_smoke_writes_artifacts(tmp_path: Path) -> None:
    shard_root = _write_tiny_patch_transfer_shards(tmp_path / "patch_transfer_shards")
    out_dir = tmp_path / "patch_transfer_out"
    cfg = load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json")
    checkpoint = tmp_path / "tiny_next.pt"
    torch.save({"model_state_dict": RadarVideoNextVolumePredictor(cfg.model).state_dict()}, checkpoint)

    result = run_hardcases_patch_transfer(
        shard_root=shard_root,
        config=cfg,
        checkpoint=checkpoint,
        out_dir=out_dir,
        transfer_config=RVFMTransferConfig(
            feature_sets=("raw", "rvfm", "raw_rvfm"),
            epochs=2,
            batch_size=2,
        ),
    )

    assert result["num_patches"] > 0
    assert result["num_positive_patches"] > 0
    assert result["num_negative_patches"] > 0
    assert result["num_synthetic_source_control_cases"] > 0
    assert set(result["feature_sets"]) == {"raw", "rvfm", "raw_rvfm"}
    assert (out_dir / "patch_transfer_metrics.json").exists()
    assert (out_dir / "patch_transfer_patch_scores.csv").exists()
    assert (out_dir / "patch_transfer_case_scores.csv").exists()
    assert (out_dir / "patch_transfer_event_scores.csv").exists()
    assert (out_dir / "patch_transfer_matched_source.csv").exists()
    for feature_set in result["feature_sets"].values():
        assert "0.05" in feature_set["thresholds"]
        assert "0.05" in feature_set["event_thresholds"]
        assert "0.05" in feature_set["event_threshold_details"]
        assert "component_top3_mean" in feature_set["event_thresholds"]["0.05"]
        assert "large_component_top3_mean" in feature_set["event_thresholds"]["0.05"]
        assert "background_norm_top1pct_minus_q95" in feature_set["event_thresholds"]["0.05"]
        assert "background_norm_large_component_top3_minus_rest_q95" in feature_set["event_thresholds"]["0.05"]
        assert "large_component_top3_mean" in feature_set["event_threshold_details"]["0.05"]
        assert "raw_threshold" in feature_set["event_threshold_details"]["0.05"]["large_component_top3_mean"]
        assert "policy" in feature_set["event_threshold_details"]["0.05"]["large_component_top3_mean"]
        assert "component_top3_mean" in feature_set["event_metrics"]["0.05"]
        assert "large_component_top3_mean" in feature_set["event_metrics"]["0.05"]
        assert "background_norm_top1pct_minus_q95" in feature_set["event_metrics"]["0.05"]
        assert "source_delta_background_norm_top1pct_minus_q95" in feature_set["event_metrics"]["0.05"]
        event_metric = feature_set["event_metrics"]["0.05"]["component_top3_mean"][0]
        assert "event_fpr_non_source_h0" in event_metric
        assert "event_fpr_source_control_h0" in event_metric
        assert "event_threshold_raw" in event_metric
        assert "event_threshold_policy" in event_metric
        assert feature_set["matched_source"]["num_matched_cases"] > 0
        assert feature_set["num_train_positive_patches"] > 0
        assert feature_set["num_synthetic_source_control_cases"] > 0


def test_train_next_volume_saves_best_validation_checkpoint(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_validation", count=4, target_time=3)
    train_dir = tmp_path / "next_train_validation"
    cfg = replace(
        load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json"),
        validation=RVFMValidationConfig(
            enabled=True,
            splits=("validation",),
            every_steps=1,
            max_batches=1,
            patience=0,
            save_best=True,
        ),
    )

    result = train_next_volume(
        shard_root=shard_root,
        config=cfg,
        out_dir=train_dir,
        max_steps=2,
        splits=("train",),
    )

    assert result["validation_num_shards"] == 2
    assert result["validation_logs"]
    assert result["best_validation_step"] is not None
    assert result["validation_logs"][0]["metric"] == cfg.validation.metric
    assert "weighted_loss_over_persistence_baseline" in result["validation_logs"][0]
    assert result["best_checkpoint_path"] is not None
    assert result["checkpoint_path"] == result["best_checkpoint_path"]
    assert Path(result["best_checkpoint_path"]).exists()
    assert Path(result["final_checkpoint_path"]).exists()


def test_train_next_volume_can_select_best_reflectivity_checkpoint(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_reflectivity_validation", count=4, target_time=3)
    cfg = replace(
        load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json"),
        validation=RVFMValidationConfig(
            enabled=True,
            splits=("validation",),
            every_steps=1,
            max_batches=1,
            patience=0,
            save_best=True,
            metric="reflectivity_dbz_loss_over_persistence_baseline",
        ),
    )

    result = train_next_volume(
        shard_root=shard_root,
        config=cfg,
        out_dir=tmp_path / "next_train_reflectivity_validation",
        max_steps=2,
        splits=("train",),
    )

    first_validation = result["validation_logs"][0]
    assert first_validation["metric"] == "reflectivity_dbz_loss_over_persistence_baseline"
    assert first_validation["reflectivity_dbz_loss_over_persistence_baseline"] is not None
    assert "channel_losses" in first_validation
    assert "reflectivity_dbz" in first_validation["channel_losses"]["model_over_persistence"]
    assert result["best_checkpoint_path"] is not None


def test_train_next_volume_applies_quality_filter(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_filter", count=3, target_time=3)
    bad = sorted(filter_npz_shards_by_metadata(find_npz_shards(shard_root), splits=("train",)))[0]
    clip = tensorize_volume(
        build_synthetic_volume(T=3, A=16, R=16, seed=1200),
        RVFMTensorConfig(target_time=3, target_azimuth=16, target_range=16),
        metadata={"case_id": "bad_train_target", "case_class": "H0_CLEAR", "radar_id": "KTLX", "split": "train"},
    )
    ref_idx = clip.data_channels.index("reflectivity_dbz")
    clip.valid_mask[-1, ..., ref_idx] = False
    save_npz_shard(clip, bad)

    cfg = replace(
        load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json"),
        data_filter=RVFMShardFilterConfig(min_target_reflectivity_valid_fraction=0.5),
    )
    result = train_next_volume(shard_root=shard_root, config=cfg, out_dir=tmp_path / "next_filter", max_steps=1)

    assert result["num_shards"] == 2
    assert result["data_filter"]["min_target_reflectivity_valid_fraction"] == 0.5


def test_train_next_volume_reports_sampling_config(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_sampling", count=3, target_time=3)
    cfg = replace(
        load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json"),
        sampling=RVFMSamplingConfig(case_class_weights={"H0_CLEAR": 2.5}, replacement=True),
    )

    result = train_next_volume(
        shard_root=shard_root,
        config=cfg,
        out_dir=tmp_path / "next_sampling",
        max_steps=1,
        splits=("train",),
    )

    assert result["sampling"]["enabled"] is True
    assert result["sampling"]["case_class_weights"] == {"H0_CLEAR": 2.5}
    assert result["sampling"]["replacement"] is True


def test_calibrate_next_residual_scale_scans_candidates(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_cal", count=2, target_time=3)
    train_dir = tmp_path / "next_train_cal"
    out_dir = tmp_path / "next_cal"
    cfg = load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json")
    train_result = train_next_volume(shard_root=shard_root, config=cfg, out_dir=train_dir, max_steps=1)

    result = calibrate_next_residual_scale(
        shard_root=shard_root,
        checkpoint=train_result["checkpoint_path"],
        config=cfg,
        scales=(0.0, 0.5, 1.0),
        splits=("validation",),
        out_dir=out_dir,
    )

    assert result["best_residual_scale"] in {0.0, 0.5, 1.0}
    assert len(result["candidates"]) == 3
    assert (out_dir / "next_residual_scale_calibration.json").exists()


def test_next_calibration_gate_score_ignores_unavailable_optional_channels() -> None:
    score = _next_calibration_score(
        {
            "subsets": {
                "high_valid_fraction_ge_0.8": {"model_over_persistence_baseline": 0.82},
                "excluding_h0_clear": {"model_over_persistence_baseline": 0.84},
            },
            "channel_losses": {
                "model_over_persistence": {
                    "reflectivity_dbz": 0.86,
                    "velocity_sin": None,
                    "velocity_cos": None,
                }
            },
        },
        "gate",
    )

    assert score < float("inf")


def test_rvfm_gate_report_tracks_sparse_without_gating() -> None:
    report = rvfm_gate_report(
        {
            "num_batches": 3,
            "num_shards": 3,
            "device": "cpu",
            "amp_dtype": None,
            "model_over_persistence_baseline": 1.1,
            "subsets": {
                "high_valid_fraction_ge_0.8": {"model_over_persistence_baseline": 0.79},
                "excluding_h0_clear": {"model_over_persistence_baseline": 0.84},
                "sparse_valid_fraction_lt_0.8": {"model_over_persistence_baseline": 1.7},
            },
            "channel_losses": {
                "model_over_persistence": {
                    "reflectivity_dbz": 1.4,
                    "velocity_sin": 2.0,
                    "valid_mask": 0.7,
                }
            },
        }
    )

    assert report["passed"] is True
    assert report["tracked_not_gating"]["sparse_valid_fraction_lt_0.8_model_over_persistence"] == 1.7
    assert report["diagnostics"]["worst_channels_model_over_persistence"][0] == ("velocity_sin", 2.0)


def test_rvfm_next_gate_requires_reflectivity_channel_gain() -> None:
    report = rvfm_next_gate_report(
        {
            "num_batches": 3,
            "num_shards": 3,
            "device": "cpu",
            "amp_dtype": None,
            "model_over_persistence_baseline": 0.7,
            "subsets": {
                "high_valid_fraction_ge_0.8": {"model_over_persistence_baseline": 0.7},
                "excluding_h0_clear": {"model_over_persistence_baseline": 0.7},
                "sparse_valid_fraction_lt_0.8": {"model_over_persistence_baseline": 1.1},
            },
            "channel_losses": {
                "model_over_persistence": {
                    "reflectivity_dbz": 1.1,
                    "velocity_sin": 0.6,
                    "velocity_cos": 0.7,
                }
            },
        }
    )

    assert report["passed"] is False
    assert report["criteria"]["reflectivity_dbz_model_over_persistence"]["passed"] is False
    assert report["criteria"]["velocity_sin_model_over_persistence"]["passed"] is True


def test_rvfm_train_cli_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards")
    out_dir = tmp_path / "run_cli"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_train.py",
            "--config",
            "configs/rvfm/rvfm_smoke_tiny.json",
            "--shard-root",
            str(shard_root),
            "--out-dir",
            str(out_dir),
            "--max-steps",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["max_steps"] == 1
    assert payload["num_shards"] == 2
    assert Path(payload["checkpoint_path"]).exists()


def test_rvfm_train_next_cli_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_cli", target_time=3)
    out_dir = tmp_path / "run_next_cli"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_train_next.py",
            "--config",
            "configs/rvfm/rvfm_next_smoke_tiny.json",
            "--shard-root",
            str(shard_root),
            "--out-dir",
            str(out_dir),
            "--max-steps",
            "1",
            "--splits",
            "train",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["max_steps"] == 1
    assert payload["num_shards"] == 1
    assert payload["splits"] == ["train"]
    assert Path(payload["checkpoint_path"]).exists()


def test_rvfm_evaluate_reconstruction_cli_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards")
    train_dir = tmp_path / "train_cli_eval"
    eval_dir = tmp_path / "eval_cli"
    cfg = load_train_config("configs/rvfm/rvfm_smoke_tiny.json")
    train_result = train_mae_smoke(shard_root=shard_root, config=cfg, out_dir=train_dir, max_steps=1)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_evaluate_reconstruction.py",
            "--config",
            "configs/rvfm/rvfm_smoke_tiny.json",
            "--shard-root",
            str(shard_root),
            "--checkpoint",
            str(train_result["checkpoint_path"]),
            "--out-dir",
            str(eval_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["num_batches"] == 2
    assert payload["model_loss"] is not None
    assert payload["persistence_baseline_loss"] is not None
    assert (eval_dir / "reconstruction_metrics.json").exists()


def test_rvfm_evaluate_next_cli_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_cli_eval", target_time=3)
    train_dir = tmp_path / "train_next_cli_eval"
    eval_dir = tmp_path / "eval_next_cli"
    cfg = load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json")
    train_result = train_next_volume(shard_root=shard_root, config=cfg, out_dir=train_dir, max_steps=1)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_evaluate_next.py",
            "--config",
            "configs/rvfm/rvfm_next_smoke_tiny.json",
            "--shard-root",
            str(shard_root),
            "--checkpoint",
            str(train_result["checkpoint_path"]),
            "--out-dir",
            str(eval_dir),
            "--splits",
            "validation",
            "--residual-scale",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["num_batches"] == 1
    assert payload["residual_scale"] == 0.0
    assert payload["model_loss"] is not None
    assert payload["persistence_baseline_loss"] is not None
    assert (eval_dir / "next_volume_metrics.json").exists()


def test_rvfm_calibrate_next_residual_cli_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_next_cal_cli", target_time=3)
    train_dir = tmp_path / "train_next_cal_cli"
    out_dir = tmp_path / "cal_next_cli"
    cfg = load_train_config("configs/rvfm/rvfm_next_smoke_tiny.json")
    train_result = train_next_volume(shard_root=shard_root, config=cfg, out_dir=train_dir, max_steps=1)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_calibrate_next_residual.py",
            "--config",
            "configs/rvfm/rvfm_next_smoke_tiny.json",
            "--shard-root",
            str(shard_root),
            "--checkpoint",
            str(train_result["checkpoint_path"]),
            "--out-dir",
            str(out_dir),
            "--splits",
            "validation",
            "--scales",
            "0,1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["best_residual_scale"] in {0.0, 1.0}
    assert len(payload["candidates"]) == 2
    assert (out_dir / "next_residual_scale_calibration.json").exists()


def test_rvfm_screen_shards_cli_smoke(tmp_path: Path) -> None:
    shard_root = _write_tiny_shards(tmp_path / "shards_screen", count=2, target_time=3)
    out = tmp_path / "screen.json"
    csv_out = tmp_path / "screen.csv"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_screen_shards.py",
            "--shard-root",
            str(shard_root),
            "--min-target-reflectivity-valid-fraction",
            "0.5",
            "--require-real-target",
            "--out",
            str(out),
            "--csv-out",
            str(csv_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["total"]["count"] == 2
    assert payload["passed"]["count"] == 2
    assert out.exists()
    assert csv_out.exists()
