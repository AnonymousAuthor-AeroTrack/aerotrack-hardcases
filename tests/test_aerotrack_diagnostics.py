from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack import AeroTrackCase, build_case_diagnostics, build_synthetic_volume


def _write_npz(path: Path, *, T: int = 2, A: int = 6, R: int = 12, reflectivity: float = -6.0) -> None:
    np.savez_compressed(
        path,
        field_reflectivity=np.full((T, A, R), reflectivity, dtype=np.float32),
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


def test_build_case_diagnostics_reports_expected_tables() -> None:
    target = build_synthetic_volume(T=3, A=6, R=10, include_signal=True, weak=True)
    calibration = build_synthetic_volume(T=3, A=6, R=10, include_signal=False)
    target_case = AeroTrackCase(case_id="target", site_id="SYN", category="diagnostic")
    calibration_case = AeroTrackCase(case_id="h0", site_id="SYN", category="control")

    report = build_case_diagnostics(
        target,
        calibration_volume=calibration,
        target_case=target_case,
        calibration_case=calibration_case,
        false_event_rates=(0.1,),
        histogram_bins=5,
        azimuth_band_bins=3,
        range_band_bins=4,
    )

    assert report["target_case"]["case_id"] == "target"
    assert report["calibration_case"]["case_id"] == "h0"
    assert report["target_summary"]["shape"] == [3, 6, 10]
    assert report["threshold_exceedance_rows"]
    assert report["alert_time_rows"]
    assert report["alert_azimuth_rows"]
    assert report["alert_range_rows"]
    assert report["alert_moment_summary_rows"]
    assert len(report["score_histogram_rows"]) == 2 * 3 * 5
    assert report["case_assessment"]["decision"] in {
        "probable_broad_bioscatter_event",
        "probable_localized_bioscatter_event",
        "mixed_or_uncertain_review_required",
        "control_like_or_no_strong_event",
    }
    assert report["case_assessment"]["evidence"]


def test_case_diagnostics_cli_writes_json_and_csv(tmp_path: Path) -> None:
    target = tmp_path / "target.npz"
    calibration = tmp_path / "calibration.npz"
    manifest = tmp_path / "manifest.json"
    out_dir = tmp_path / "diagnostics"
    _write_npz(target, reflectivity=8.0)
    _write_npz(calibration, reflectivity=-6.0)
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "target_case",
                        "site_id": "TST",
                        "category": "target",
                        "local_paths": [str(target)],
                    },
                    {
                        "case_id": "h0_case",
                        "site_id": "TST",
                        "category": "control",
                        "local_paths": [str(calibration)],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_aerotrack_case_diagnostics",
            "--case-manifest",
            str(manifest),
            "--case",
            "target_case",
            "--calibration-case",
            "h0_case",
            "--out-dir",
            str(out_dir),
            "--false-event-rates",
            "0.1",
            "--histogram-bins",
            "5",
            "--azimuth-band-bins",
            "3",
            "--range-band-bins",
            "4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))

    assert payload["target_shape"] == [2, 6, 12]
    assert payload["calibration_case"] == "h0_case"
    assert "decision" in payload
    assert "taxon_hint" in payload
    assert (out_dir / "moment_summary.csv").exists()
    assert (out_dir / "score_histogram.csv").exists()
    assert (out_dir / "threshold_exceedance.csv").exists()
    assert (out_dir / "alert_time.csv").exists()
    assert (out_dir / "alert_azimuth.csv").exists()
    assert (out_dir / "alert_range.csv").exists()
    assert (out_dir / "alert_moment_summary.csv").exists()
    assert (out_dir / "case_assessment.json").exists()
    assert (out_dir / "case_assessment_evidence.csv").exists()
    assert report["artifact_paths"]["report_json"] == str(out_dir / "report.json")
    assert report["case_assessment"]["decision"] == payload["decision"]
