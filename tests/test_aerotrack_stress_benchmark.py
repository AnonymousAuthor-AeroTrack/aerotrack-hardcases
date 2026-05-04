from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack import (
    StressBenchmarkCase,
    apply_stressor,
    build_synthetic_volume,
    evaluate_stress_benchmark,
)


def _case(case_id: str, case_class: str, split: str, stressor_type: str = "none") -> StressBenchmarkCase:
    return StressBenchmarkCase(
        case_id=case_id,
        radar_id="SYN",
        start_time_utc="2026-04-23T00:00:00Z",
        end_time_utc="2026-04-23T00:30:00Z",
        split=split,
        case_class=case_class,
        stressor_type=stressor_type,
        stressor_parameters={"amplitude_dbz": 6.0} if stressor_type == "injection" else {},
        source_case_id=case_id,
        truth_source="synthetic",
        usable_for_calibration=case_class.startswith("H0") and split == "train",
        usable_for_detection_metrics=True,
        usable_for_calibration_metrics=True,
    )


def test_evaluate_stress_benchmark_uses_train_h0_event_calibration() -> None:
    cases = [
        _case("h0", "H0_CLEAR", "train"),
        _case("positive", "H1_SYNTH_INJECTED", "validation", "injection"),
    ]
    h0 = apply_stressor(build_synthetic_volume(include_signal=False, seed=1), stressor_type="none")
    positive = apply_stressor(
        build_synthetic_volume(include_signal=False, seed=2),
        stressor_type="injection",
        params={"amplitude_dbz": 6.0, "start_azimuth_idx": 2, "start_range_idx": 5},
    )

    report = evaluate_stress_benchmark(
        cases,
        {"h0": h0, "positive": positive},
        false_event_rates=(0.01, 0.05),
        event_alert_fraction=0.01,
    )

    assert set(report["thresholds"]["event_thresholds"]) >= {
        "fixed_threshold",
        "naive_smoother",
        "aerotrack_temporal",
        "scan_local",
    }
    assert report["summary"]["num_cases"] == 2
    assert len(report["operating_point_rows"]) == 8
    h0_rows = [row for row in report["case_metrics"] if row["case_id"] == "h0"]
    assert all(row["event_alert"] is False for row in h0_rows)
    assert "0.05" in report["go_no_go"]


def _write_npz(path: Path, *, include_signal: bool, seed: int) -> None:
    vol = build_synthetic_volume(include_signal=include_signal, T=4, A=10, R=18, seed=seed)
    np.savez_compressed(
        path,
        **{f"field_{name}": values for name, values in vol.fields.items()},
        time_utc=np.asarray(vol.time_utc),
        site_id=np.asarray(vol.site_id),
        range_m=vol.range_m,
        azimuth_deg=vol.azimuth_deg,
        elevation_deg=vol.elevation_deg,
        valid_mask=vol.valid(),
    )


def test_stress_benchmark_cli_writes_expected_artifacts(tmp_path: Path) -> None:
    h0_path = tmp_path / "h0.npz"
    pos_path = tmp_path / "pos.npz"
    manifest = tmp_path / "stress_cases.json"
    out_dir = tmp_path / "out"
    _write_npz(h0_path, include_signal=False, seed=1)
    _write_npz(pos_path, include_signal=False, seed=2)
    cases = [
        {
            **_case("h0", "H0_CLEAR", "train").as_dict(),
            "local_paths": [str(h0_path)],
        },
        {
            **_case("positive", "H1_SYNTH_INJECTED", "validation", "injection").as_dict(),
            "local_paths": [str(pos_path)],
            "stressor_parameters": {"amplitude_dbz": 6.0, "start_azimuth_idx": 2, "start_range_idx": 5},
        },
    ]
    manifest.write_text(json.dumps({"cases": cases}), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_aerotrack_stress_benchmark",
            "--stress-manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--false-event-rates",
            "0.05",
            "--event-alert-fraction",
            "0.01",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["summary"]["num_cases"] == 2
    assert (out_dir / "benchmark_metrics.json").exists()
    assert (out_dir / "method_metrics.csv").exists()
    assert (out_dir / "case_metrics.csv").exists()
    assert (out_dir / "go_no_go.json").exists()
