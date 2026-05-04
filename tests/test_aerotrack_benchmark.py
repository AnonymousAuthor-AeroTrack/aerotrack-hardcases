from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack import (
    AeroTrackCase,
    build_synthetic_volume,
    calibrate_thresholds_from_train_h0,
    evaluate_curated_benchmark,
)


def _write_npz(path: Path, *, T: int = 2, A: int = 8, R: int = 14, reflectivity: float = -6.0, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    np.savez_compressed(
        path,
        field_reflectivity=rng.normal(reflectivity, 0.6, size=(T, A, R)).astype(np.float32),
        field_cross_correlation_ratio=np.clip(rng.normal(0.58, 0.04, size=(T, A, R)), 0.2, 0.85).astype(np.float32),
        field_radial_velocity=rng.normal(6.0, 1.0, size=(T, A, R)).astype(np.float32),
        field_spectrum_width=np.clip(rng.normal(1.7, 0.2, size=(T, A, R)), 0.1, None).astype(np.float32),
        time_utc=np.asarray([f"2026-04-23T00:{idx:02d}:00Z" for idx in range(T)]),
        site_id=np.asarray("TST"),
        range_m=np.arange(R, dtype=np.float32) * 250.0,
        azimuth_deg=np.linspace(0.0, 360.0, A, endpoint=False, dtype=np.float32),
        elevation_deg=np.full((A,), 0.5, dtype=np.float32),
        valid_mask=np.ones((T, A, R), dtype=bool),
    )


def _curated_rows() -> list[dict[str, object]]:
    return [
        {
            "case_id": "h0",
            "site_id": "SYN",
            "curated_label": "h0_control_candidate",
            "label_policy": "h0_control_candidate",
            "label_confidence": "medium",
            "taxon_hint": "none_expected",
            "split": "train",
        },
        {
            "case_id": "positive",
            "site_id": "SYN",
            "curated_label": "positive_broad_bioscatter_candidate",
            "label_policy": "positive_candidate",
            "label_confidence": "medium",
            "taxon_hint": "bird_leaning_not_species_level",
            "split": "validation",
        },
    ]


def test_curated_benchmark_calibrates_from_train_h0_and_scores_positive() -> None:
    rows = _curated_rows()
    volumes = {
        "h0": build_synthetic_volume(site_id="SYN", T=3, A=8, R=14, include_signal=False, seed=1),
        "positive": build_synthetic_volume(site_id="SYN", T=3, A=8, R=14, include_signal=True, weak=False, seed=2),
    }

    report = evaluate_curated_benchmark(
        rows,
        volumes,
        false_event_rates=(0.1,),
        min_event_alert_fraction=0.01,
    )

    assert set(report["thresholds"]) == {"fixed_threshold", "naive_smoother", "aerotrack_temporal"}
    assert len(report["operating_point_rows"]) == 3
    assert len(report["case_metrics"]) == 6
    assert any(row["split"] == "validation" for row in report["method_metrics"])
    assert report["summary"]["counts_by_label_policy"] == {
        "h0_control_candidate": 1,
        "positive_candidate": 1,
    }


def test_calibration_requires_train_h0() -> None:
    rows = [
        {
            "case_id": "positive",
            "label_policy": "positive_candidate",
            "split": "validation",
        }
    ]
    scores = {"positive": {"fixed_threshold": np.zeros((1, 2, 3), dtype=np.float32)}}

    try:
        calibrate_thresholds_from_train_h0(rows, scores, false_event_rates=(0.1,))
    except ValueError as exc:
        assert "train h0_control_candidate" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected missing-train-H0 ValueError")


def test_curated_benchmark_cli_writes_expected_artifacts(tmp_path: Path) -> None:
    h0 = tmp_path / "h0.npz"
    positive = tmp_path / "positive.npz"
    case_manifest = tmp_path / "cases.json"
    curated = tmp_path / "curated.json"
    out_dir = tmp_path / "benchmark"
    _write_npz(h0, reflectivity=-12.0, seed=1)
    _write_npz(positive, reflectivity=8.0, seed=2)
    case_manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {"case_id": "h0", "site_id": "TST", "local_paths": [str(h0)]},
                    {"case_id": "positive", "site_id": "TST", "local_paths": [str(positive)]},
                ]
            }
        ),
        encoding="utf-8",
    )
    curated.write_text(json.dumps({"cases": _curated_rows()}), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_aerotrack_curated_benchmark",
            "--case-manifest",
            str(case_manifest),
            "--curated-cases",
            str(curated),
            "--out-dir",
            str(out_dir),
            "--max-times",
            "2",
            "--max-azimuth",
            "8",
            "--max-range",
            "14",
            "--false-event-rates",
            "0.1",
            "--min-event-alert-fraction",
            "0.01",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    report = json.loads((out_dir / "benchmark_metrics.json").read_text(encoding="utf-8"))

    assert payload["summary"]["num_curated_cases"] == 2
    assert (out_dir / "method_metrics.csv").exists()
    assert (out_dir / "case_metrics.csv").exists()
    assert (out_dir / "operating_points.csv").exists()
    assert len(report["case_metrics"]) == 6
