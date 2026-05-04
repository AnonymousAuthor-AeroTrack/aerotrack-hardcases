from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack.ingest import build_synthetic_volume
from src.aerotrack.models.rvfm import (
    compute_npz_shard_quality,
    RVFMTensorConfig,
    load_npz_shard,
    save_npz_shard,
    tensorize_volume,
)
from src.aerotrack.models.rvfm.tensorize import DATA_CHANNELS, AUX_CHANNELS


def _write_npz(path: Path, *, T: int = 2, A: int = 8, R: int = 10) -> None:
    np.savez_compressed(
        path,
        field_reflectivity=np.full((T, A, R), 4.0, dtype=np.float32),
        field_radial_velocity=np.full((T, A, R), 6.0, dtype=np.float32),
        field_spectrum_width=np.full((T, A, R), 1.2, dtype=np.float32),
        field_cross_correlation_ratio=np.full((T, A, R), 0.7, dtype=np.float32),
        time_utc=np.asarray([f"2026-04-23T00:{idx:02d}:00Z" for idx in range(T)]),
        site_id=np.asarray("TST"),
        range_m=np.arange(R, dtype=np.float32) * 250.0,
        azimuth_deg=np.linspace(0.0, 360.0, A, endpoint=False, dtype=np.float32),
        elevation_deg=np.full((A,), 0.5, dtype=np.float32),
        valid_mask=np.ones((T, A, R), dtype=bool),
    )


def test_tensorize_volume_produces_rvfm_shapes_and_channels() -> None:
    volume = build_synthetic_volume(T=3, A=6, R=12)
    clip = tensorize_volume(volume)

    assert clip.x_data.shape == (3, 1, 6, 12, len(DATA_CHANNELS))
    assert clip.x_aux.shape == (3, 1, 6, 12, len(AUX_CHANNELS))
    assert clip.valid_mask.shape == clip.x_data.shape
    assert clip.missing_mask.shape == clip.x_data.shape
    assert clip.data_channels == DATA_CHANNELS
    assert clip.aux_channels == AUX_CHANNELS
    assert np.isfinite(clip.x_data).all()
    assert np.isfinite(clip.x_aux).all()


def test_tensorize_volume_marks_missing_channels_without_nan_payloads() -> None:
    volume = build_synthetic_volume(T=2, A=5, R=7)
    clip = tensorize_volume(volume)
    phidp_idx = clip.data_channels.index("phidp_sin")

    assert bool(clip.missing_mask[..., phidp_idx].all())
    assert not bool(clip.valid_mask[..., phidp_idx].any())
    assert np.isfinite(clip.x_data[..., phidp_idx]).all()


def test_tensorize_volume_can_crop_and_pad_to_model_tile() -> None:
    volume = build_synthetic_volume(T=2, A=4, R=5)
    cfg = RVFMTensorConfig(target_time=3, target_azimuth=6, target_range=8)

    clip = tensorize_volume(volume, cfg)

    assert clip.x_data.shape == (3, 1, 6, 8, len(DATA_CHANNELS))
    valid_idx = clip.data_channels.index("valid_mask")
    assert np.isclose(clip.x_data[:2, :, :4, :5, valid_idx].mean(), 1.0)
    assert np.isclose(clip.x_data[2:, :, :, :, valid_idx].mean(), 0.0)


def test_npz_shard_round_trip(tmp_path: Path) -> None:
    volume = build_synthetic_volume(T=2, A=4, R=5)
    clip = tensorize_volume(volume, metadata={"case_id": "round_trip"})

    out = save_npz_shard(clip, tmp_path / "clip.npz")
    loaded = load_npz_shard(out)

    assert loaded.metadata["case_id"] == "round_trip"
    assert loaded.data_channels == clip.data_channels
    assert loaded.aux_channels == clip.aux_channels
    assert np.allclose(loaded.x_data, clip.x_data)
    assert np.array_equal(loaded.valid_mask, clip.valid_mask)


def test_npz_shard_round_trip_preserves_truth_mask(tmp_path: Path) -> None:
    volume = build_synthetic_volume(T=3, A=6, R=8, include_signal=True)
    clip = tensorize_volume(
        volume,
        RVFMTensorConfig(target_time=3, target_azimuth=6, target_range=8),
        metadata={"case_id": "truth_round_trip"},
    )

    out = save_npz_shard(clip, tmp_path / "truth_clip.npz")
    loaded = load_npz_shard(out)

    assert loaded.truth_mask is not None
    assert loaded.truth_mask.shape == (3, 1, 6, 8)
    assert int(loaded.truth_mask.sum()) == int(np.asarray(volume.metadata["label_mask"]).sum())
    assert loaded.summary_dict()["truth_fraction"] is not None


def test_rvfm_build_shards_cli_smoke(tmp_path: Path) -> None:
    raw = tmp_path / "raw.npz"
    manifest = tmp_path / "cases.jsonl"
    out_dir = tmp_path / "shards"
    _write_npz(raw)
    manifest.write_text(
        json.dumps(
            {
                "case_id": "rvfm_cli_smoke",
                "radar_id": "TST",
                "case_class": "H0_CLEAR",
                "split": "train",
                "local_paths": [str(raw)],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_build_shards.py",
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--target-time",
            "2",
            "--target-azimuth",
            "8",
            "--target-range",
            "10",
            "--limit",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    shard = out_dir / "rvfm_cli_smoke" / "clip_000000.npz"

    assert payload["num_built"] == 1
    assert shard.exists()
    assert load_npz_shard(shard).shape == (2, 1, 8, 10, len(DATA_CHANNELS))


def test_rvfm_build_shards_expands_siblings_and_applies_stressor(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for idx in range(3):
        _write_npz(raw_dir / f"clip_{idx:02d}.npz", T=1, A=8, R=12)
    manifest = tmp_path / "cases.jsonl"
    out_dir = tmp_path / "shards"
    manifest.write_text(
        json.dumps(
            {
                "case_id": "rvfm_cli_injection",
                "radar_id": "TST",
                "case_class": "H1_SYNTH_INJECTED",
                "split": "train",
                "stressor_type": "injection",
                "stressor_parameters": {
                    "amplitude_dbz": 6.0,
                    "start_azimuth_idx": 2,
                    "start_range_idx": 5,
                    "neighborhood_radius": 1,
                },
                "local_paths": [str(raw_dir / "clip_00.npz")],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_build_shards.py",
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--target-time",
            "3",
            "--target-azimuth",
            "8",
            "--target-range",
            "12",
            "--max-files",
            "3",
            "--limit",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    shard = out_dir / "rvfm_cli_injection" / "clip_000000.npz"
    clip = load_npz_shard(shard)
    quality = compute_npz_shard_quality(shard)

    assert payload["num_built"] == 1
    assert len(clip.metadata["local_paths"]) == 3
    assert clip.metadata["stressor_type"] == "injection"
    assert clip.metadata["stressor_applied"]["type"] == "injection"
    assert clip.truth_mask is not None
    assert int(clip.truth_mask.sum()) > 0
    assert quality["target_reflectivity_valid_fraction"] == 1.0


def test_rvfm_build_shards_repeats_short_clip_without_invalid_target(tmp_path: Path) -> None:
    raw = tmp_path / "short.npz"
    manifest = tmp_path / "cases.jsonl"
    out_dir = tmp_path / "shards"
    _write_npz(raw, T=1, A=8, R=10)
    manifest.write_text(
        json.dumps(
            {
                "case_id": "rvfm_cli_short_repeat",
                "radar_id": "TST",
                "case_class": "H0_CLEAR",
                "split": "train",
                "local_paths": [str(raw)],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_build_shards.py",
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--target-time",
            "3",
            "--target-azimuth",
            "8",
            "--target-range",
            "10",
            "--limit",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    shard = out_dir / "rvfm_cli_short_repeat" / "clip_000000.npz"
    clip = load_npz_shard(shard)
    quality = compute_npz_shard_quality(shard)

    assert clip.shape == (3, 1, 8, 10, len(DATA_CHANNELS))
    assert clip.metadata["short_clip_padding"]["added_repeated_volumes"] == 2
    assert quality["target_reflectivity_valid_fraction"] == 1.0
    assert quality["target_is_padded"] is True


def test_rvfm_build_shards_creates_multiple_real_windows(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_windows"
    raw_dir.mkdir()
    for idx in range(8):
        _write_npz(raw_dir / f"clip_{idx:02d}.npz", T=1, A=8, R=10)
    manifest = tmp_path / "cases.jsonl"
    out_dir = tmp_path / "shards"
    manifest.write_text(
        json.dumps(
            {
                "case_id": "rvfm_cli_windows",
                "radar_id": "TST",
                "case_class": "H0_CLEAR",
                "split": "train",
                "local_paths": [str(raw_dir / "clip_00.npz")],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rvfm_build_shards.py",
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--target-time",
            "3",
            "--target-azimuth",
            "8",
            "--target-range",
            "10",
            "--max-files",
            "3",
            "--clips-per-case",
            "4",
            "--window-stride",
            "2",
            "--limit",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    shards = sorted((out_dir / "rvfm_cli_windows").glob("clip_*.npz"))
    clips = [load_npz_shard(shard) for shard in shards]
    qualities = [compute_npz_shard_quality(shard) for shard in shards]

    assert payload["num_built"] == 4
    assert [shard.name for shard in shards] == [
        "clip_000000.npz",
        "clip_000001.npz",
        "clip_000002.npz",
        "clip_000003.npz",
    ]
    assert [clip.metadata["source_window_start_index"] for clip in clips] == [0, 2, 4, 5]
    assert all(quality["target_is_padded"] is False for quality in qualities)
