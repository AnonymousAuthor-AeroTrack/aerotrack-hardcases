from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.aerotrack import (
    AeroTrackCase,
    control_case_row,
    curation_summary,
    curation_summary_csv_rows,
    curated_case_from_assessment,
    label_from_assessment,
    split_rows,
    validate_curated_cases,
)


def _assessment(decision: str = "probable_broad_bioscatter_event") -> dict[str, object]:
    return {
        "decision": decision,
        "confidence": "medium_high",
        "taxon_hint": "bird_leaning_not_species_level",
        "recommended_next_step": "use as candidate",
        "evidence": [
            {"name": "target_exceedance_at_calibrated_operating_point", "value": 0.8},
            {"name": "target_to_calibration_exceedance_ratio", "value": 20.0},
        ],
    }


def _write_npz(
    path: Path,
    *,
    T: int = 2,
    A: int = 8,
    R: int = 14,
    reflectivity: float = -6.0,
    seed: int = 1,
) -> None:
    rng = np.random.default_rng(seed)
    z = rng.normal(reflectivity, 0.75, size=(T, A, R)).astype(np.float32)
    rho = np.clip(rng.normal(0.58, 0.05, size=(T, A, R)), 0.20, 0.85).astype(np.float32)
    np.savez_compressed(
        path,
        field_reflectivity=z,
        field_cross_correlation_ratio=rho,
        field_radial_velocity=rng.normal(6.0, 1.0, size=(T, A, R)).astype(np.float32),
        field_spectrum_width=np.clip(rng.normal(1.7, 0.2, size=(T, A, R)), 0.1, None).astype(np.float32),
        time_utc=np.asarray([f"2026-04-23T00:{idx:02d}:00Z" for idx in range(T)]),
        site_id=np.asarray("TST"),
        range_m=np.arange(R, dtype=np.float32) * 250.0,
        azimuth_deg=np.linspace(0.0, 360.0, A, endpoint=False, dtype=np.float32),
        elevation_deg=np.full((A,), 0.5, dtype=np.float32),
        valid_mask=np.ones((T, A, R), dtype=bool),
    )


def test_label_from_assessment_maps_decisions_to_policies() -> None:
    assert label_from_assessment(_assessment("probable_broad_bioscatter_event")) == (
        "positive_broad_bioscatter_candidate",
        "positive_candidate",
    )
    assert label_from_assessment(_assessment("control_like_or_no_strong_event")) == (
        "h0_control_candidate",
        "h0_control_candidate",
    )
    assert label_from_assessment(_assessment("likely_weather_contamination")) == (
        "weather_contamination_candidate",
        "exclude_for_now",
    )
    assert label_from_assessment(_assessment("unknown")) == ("mixed_review_required", "mixed_review_required")


def test_curated_case_validation_blocks_positive_h0_leakage() -> None:
    case = AeroTrackCase(case_id="same", site_id="TST")
    control = control_case_row(case=case, supporting_assessment_artifact="assessment.json")
    positive = curated_case_from_assessment(
        case=case,
        calibration_case=AeroTrackCase(case_id="h0", site_id="TST"),
        assessment=_assessment(),
        assessment_artifact="assessment.json",
    )

    with pytest.raises(ValueError, match="cannot be both"):
        validate_curated_cases([control, positive])


def test_split_rows_are_deterministic() -> None:
    rows = [
        {"case_id": "b", "split": "validation"},
        {"case_id": "a", "split": "train"},
        {"case_id": "c", "split": "review"},
    ]

    assert split_rows(rows) == {"train": ["a"], "validation": ["b"], "test": [], "review": ["c"]}


def test_curation_summary_counts_labels_and_numeric_ranges() -> None:
    rows = [
        {
            "case_id": "positive",
            "curated_label": "positive_broad_bioscatter_candidate",
            "label_policy": "positive_candidate",
            "split": "validation",
            "assessment_decision": "probable_broad_bioscatter_event",
            "taxon_hint": "bird_leaning_not_species_level",
            "target_exceedance_at_h0_operating_point": 0.8,
            "target_to_calibration_exceedance_ratio": 20.0,
        },
        {
            "case_id": "h0",
            "curated_label": "h0_control_candidate",
            "label_policy": "h0_control_candidate",
            "split": "train",
            "assessment_decision": "assigned_control_candidate",
            "taxon_hint": "none_expected",
            "target_exceedance_at_h0_operating_point": None,
            "target_to_calibration_exceedance_ratio": None,
        },
    ]

    summary = curation_summary(rows)
    csv_rows = curation_summary_csv_rows(summary)

    assert summary["counts_by_label_policy"] == {"h0_control_candidate": 1, "positive_candidate": 1}
    assert summary["counts_by_split"] == {"train": 1, "validation": 1}
    assert summary["target_exceedance_summary"]["count"] == 1
    assert any(row["section"] == "counts_by_label" for row in csv_rows)


def test_curation_cli_writes_curated_cases_and_splits(tmp_path: Path) -> None:
    target = tmp_path / "target.npz"
    calibration = tmp_path / "calibration.npz"
    case_manifest = tmp_path / "cases.json"
    curation_manifest = tmp_path / "curation.json"
    out_dir = tmp_path / "curation_out"
    _write_npz(target, reflectivity=8.0, seed=10)
    _write_npz(calibration, reflectivity=-12.0, seed=20)
    case_manifest.write_text(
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
    curation_manifest.write_text(
        json.dumps(
            {
                "curation_id": "test_curation",
                "label_policies": [
                    "positive_candidate",
                    "h0_control_candidate",
                    "mixed_review_required",
                    "exclude_for_now",
                ],
                "assessment_pairs": [
                    {
                        "target_case_id": "target_case",
                        "calibration_case_id": "h0_case",
                        "expected_target_label_policy": "positive_candidate",
                        "expected_control_label_policy": "h0_control_candidate",
                        "target_split": "validation",
                        "control_split": "train",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_aerotrack_curation",
            "--case-manifest",
            str(case_manifest),
            "--curation-manifest",
            str(curation_manifest),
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
            "--histogram-bins",
            "5",
            "--azimuth-band-bins",
            "4",
            "--range-band-bins",
            "7",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    curated = json.loads((out_dir / "curated_cases.json").read_text(encoding="utf-8"))
    splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))

    assert payload["num_cases"] == 2
    assert (out_dir / "case_assessments.csv").exists()
    assert (out_dir / "benchmark_summary.json").exists()
    assert (out_dir / "benchmark_summary.csv").exists()
    assert (out_dir / "diagnostics" / "target_case" / "case_assessment.json").exists()
    assert {row["case_id"]: row["label_policy"] for row in curated["cases"]} == {
        "target_case": "positive_candidate",
        "h0_case": "h0_control_candidate",
    }
    assert splits["validation"] == ["target_case"]
    assert splits["train"] == ["h0_case"]
    assert curated["summary"]["counts_by_label_policy"] == {
        "h0_control_candidate": 1,
        "positive_candidate": 1,
    }
