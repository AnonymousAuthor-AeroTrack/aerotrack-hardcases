from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack import AeroTrackCase, read_moment_sequence, run_case
from src.aerotrack.ingest import _sanitize_xradar_field


def _write_npz(
    path: Path,
    *,
    T: int,
    A: int,
    R: int,
    reflectivity: float,
    include_velocity: bool = True,
) -> None:
    payload = {
        "field_reflectivity": np.full((T, A, R), reflectivity, dtype=np.float32),
        "field_cross_correlation_ratio": np.full((T, A, R), 0.58, dtype=np.float32),
        "time_utc": np.asarray([f"2026-04-23T00:{idx:02d}:00Z" for idx in range(T)]),
        "site_id": np.asarray("TST"),
        "range_m": np.arange(R, dtype=np.float32) * 250.0,
        "azimuth_deg": np.linspace(0.0, 360.0, A, endpoint=False, dtype=np.float32),
        "elevation_deg": np.full((A,), 0.5, dtype=np.float32),
        "valid_mask": np.ones((T, A, R), dtype=bool),
    }
    if include_velocity:
        payload["field_radial_velocity"] = np.full((T, A, R), 7.5, dtype=np.float32)
        payload["field_spectrum_width"] = np.full((T, A, R), 1.8, dtype=np.float32)
    np.savez_compressed(path, **payload)


def test_read_moment_sequence_stacks_crops_and_fills_missing_fields(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _write_npz(first, T=1, A=4, R=6, reflectivity=8.0, include_velocity=True)
    _write_npz(second, T=2, A=3, R=5, reflectivity=9.0, include_velocity=False)

    volume = read_moment_sequence([first, second], site_id="TST")

    assert volume.shape == (3, 3, 5)
    assert volume.azimuth_deg.shape == (3, 3)
    assert volume.elevation_deg.shape == (3, 3)
    assert np.isclose(volume.field("reflectivity")[2, 0, 0], 9.0)
    assert np.isnan(volume.field("radial_velocity")[1:]).all()
    assert volume.metadata["stacked_files"] == 2
    assert "radial_velocity" in volume.metadata["field_fill_values"]
    assert any("cropped" in warning for warning in volume.metadata["warnings"])


def test_xradar_velocity_and_width_sentinels_are_nan() -> None:
    raw = np.asarray([-64.5, -63.0, -62.5, 0.0, 3.0], dtype=np.float32)

    velocity = _sanitize_xradar_field("radial_velocity", raw)
    width = _sanitize_xradar_field("spectrum_width", raw)

    assert np.isnan(velocity[:2]).all()
    assert np.isfinite(velocity[2:]).all()
    assert np.isnan(width[:3]).all()
    assert np.isfinite(width[3:]).all()


def test_run_case_uses_all_local_paths_without_nan_mixture(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _write_npz(first, T=1, A=4, R=6, reflectivity=8.0, include_velocity=True)
    _write_npz(second, T=1, A=4, R=6, reflectivity=8.0, include_velocity=False)
    case = AeroTrackCase(
        case_id="sequence_smoke",
        site_id="TST",
        category="real_seed",
        local_paths=(str(first), str(second)),
    )

    result = run_case(case)

    assert result.volume_summary["shape"] == [2, 4, 6]
    assert np.isfinite(result.posterior.p_bio).all()
    assert np.isfinite(result.posterior.p_bird).all()
    assert np.isfinite(result.posterior.p_insect).all()
    assert np.isfinite(result.posterior.p_uncertain).all()


def test_real_background_injection_cli_uses_materialized_manifest(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    manifest = tmp_path / "manifest.json"
    out_json = tmp_path / "report.json"
    _write_npz(first, T=1, A=6, R=12, reflectivity=-6.0, include_velocity=True)
    _write_npz(second, T=1, A=6, R=12, reflectivity=-6.0, include_velocity=True)
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "real_background_smoke",
                        "site_id": "TST",
                        "category": "real_seed",
                        "local_paths": [str(first), str(second)],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_aerotrack_real_background_injection",
            "--case-manifest",
            str(manifest),
            "--case",
            "real_background_smoke",
            "--out-json",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    report = json.loads(out_json.read_text(encoding="utf-8"))

    assert payload["shape"] == [2, 6, 12]
    assert report["methods"]["aerotrack_temporal"]["pd_cell"] >= 0.0
