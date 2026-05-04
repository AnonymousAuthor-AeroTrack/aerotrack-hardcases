from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack import (
    AeroTrackCase,
    AeroTrackConfig,
    build_synthetic_volume,
    calibrate_thresholds_from_background,
    limit_volume_grid,
    run_injection_amplitude_sweep,
)


def _write_background_npz(path: Path, *, T: int = 2, A: int = 7, R: int = 14) -> None:
    np.savez_compressed(
        path,
        field_reflectivity=np.full((T, A, R), -6.0, dtype=np.float32),
        field_cross_correlation_ratio=np.full((T, A, R), 0.58, dtype=np.float32),
        field_radial_velocity=np.full((T, A, R), 6.0, dtype=np.float32),
        field_spectrum_width=np.full((T, A, R), 1.7, dtype=np.float32),
        time_utc=np.asarray([f"2026-04-23T00:{idx:02d}:00Z" for idx in range(T)]),
        site_id=np.asarray("TST"),
        range_m=np.arange(R, dtype=np.float32) * 250.0,
        azimuth_deg=np.linspace(0.0, 360.0, A, endpoint=False, dtype=np.float32),
        elevation_deg=np.full((A,), 0.5, dtype=np.float32),
        valid_mask=np.ones((T, A, R), dtype=bool),
    )


def test_limit_volume_grid_caps_shape_and_metadata() -> None:
    volume = build_synthetic_volume(T=5, A=10, R=20, include_signal=False)

    limited = limit_volume_grid(volume, max_times=3, max_azimuth=8, max_range=12, azimuth_stride=2, range_stride=3)

    assert limited.shape == (3, 4, 4)
    assert limited.range_m.shape == (4,)
    assert limited.metadata["grid_limit"]["original_shape"] == [5, 10, 20]
    assert limited.metadata["grid_limit"]["limited_shape"] == [3, 4, 4]


def test_calibrate_thresholds_from_background_by_method() -> None:
    maps = {
        "a": np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float32),
        "b": np.asarray([0.0, 0.5, 0.5, 1.0], dtype=np.float32),
    }

    thresholds = calibrate_thresholds_from_background(maps, false_event_rates=(0.25, 0.5))

    assert set(thresholds) == {"a", "b"}
    assert thresholds["a"]["0.25"] >= thresholds["a"]["0.5"]


def test_run_injection_amplitude_sweep_reports_calibrated_rows() -> None:
    background = build_synthetic_volume(T=4, A=8, R=14, include_signal=False)
    calibration_background = build_synthetic_volume(T=4, A=8, R=14, include_signal=False, seed=321)
    case = AeroTrackCase(case_id="sweep_smoke", site_id="SYN", category="synthetic_background")
    calibration_case = AeroTrackCase(case_id="h0_smoke", site_id="SYN", category="synthetic_h0")

    report = run_injection_amplitude_sweep(
        background,
        amplitudes_dbz=(4.0, 10.0),
        config=AeroTrackConfig(),
        case=case,
        calibration_background=calibration_background,
        calibration_case=calibration_case,
        false_event_rates=(0.1,),
    )

    assert report["background_summary"]["shape"] == [4, 8, 14]
    assert report["calibration_case"]["case_id"] == "h0_smoke"
    assert report["calibration_background_summary"]["shape"] == [4, 8, 14]
    assert len(report["background_rows"]) == 3
    assert len(report["target_background_rows"]) == 3
    assert len(report["sweep_rows"]) == 6
    assert len(report["summary_rows"]) == 2
    assert {"fixed_threshold", "naive_smoother", "aerotrack_temporal"} == set(report["calibrated_thresholds"])


def test_real_background_calibration_cli_writes_json_and_csv(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    calibration = tmp_path / "calibration.npz"
    manifest = tmp_path / "manifest.json"
    out_dir = tmp_path / "calibration"
    _write_background_npz(first)
    _write_background_npz(second)
    _write_background_npz(calibration, T=1)
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "calibration_smoke",
                        "site_id": "TST",
                        "category": "real_seed",
                        "local_paths": [str(first), str(second)],
                    },
                    {
                        "case_id": "calibration_h0",
                        "site_id": "TST",
                        "category": "control",
                        "local_paths": [str(calibration)],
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
            "scripts.run_aerotrack_real_background_calibration",
            "--case-manifest",
            str(manifest),
            "--case",
            "calibration_smoke",
            "--calibration-case",
            "calibration_h0",
            "--out-dir",
            str(out_dir),
            "--max-times",
            "2",
            "--max-azimuth",
            "6",
            "--max-range",
            "12",
            "--amplitudes-dbz",
            "4,8",
            "--false-event-rates",
            "0.1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))

    assert payload["shape"] == [2, 6, 12]
    assert payload["calibration_shape"] == [1, 6, 12]
    assert payload["calibration_case"] == "calibration_h0"
    assert (out_dir / "background_calibration.csv").exists()
    assert (out_dir / "amplitude_sweep.csv").exists()
    assert (out_dir / "summary.csv").exists()
    assert len(report["sweep_rows"]) == 6
    assert report["calibration_case"]["case_id"] == "calibration_h0"
