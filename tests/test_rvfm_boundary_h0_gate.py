from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.rvfm_boundary_h0_gate import BOUNDARY_GROUP, boundary_gate_report, build_boundary_h0_artifacts


def _boundary_rows() -> list[dict[str, object]]:
    return [
        {
            "selection_bucket": "source_control_high",
            "case_id": "src_h0",
            "case_class": "H0_CLEAR",
            "split": "test",
            "event_role": "synthetic_source_control",
            "case_label": 0,
            "event_score": 0.85,
            "event_threshold": 0.90,
            "margin": -0.05,
            "top_patch_score": 0.88,
            "top_patch_t": 0,
            "top_patch_azimuth": 1,
            "top_patch_range": 2,
            "panel_path": "panels/source.png",
        },
        {
            "selection_bucket": "ordinary_h0_boundary",
            "case_id": "ord_h0",
            "case_class": "H0_CLEAR",
            "split": "validation",
            "event_role": "ordinary_h0",
            "case_label": 0,
            "event_score": 0.89,
            "event_threshold": 0.90,
            "margin": -0.01,
            "top_patch_score": 0.91,
            "top_patch_t": 1,
            "top_patch_azimuth": 2,
            "top_patch_range": 3,
            "panel_path": "panels/ordinary.png",
        },
        {
            "selection_bucket": "injected_positive_near_gate",
            "case_id": "inj_h1",
            "case_class": "H1_SYNTH_INJECTED",
            "split": "test",
            "event_role": "synthetic_injection",
            "case_label": 1,
            "event_score": 0.91,
            "event_threshold": 0.90,
            "margin": 0.01,
            "top_patch_score": 0.92,
            "top_patch_t": 1,
            "top_patch_azimuth": 2,
            "top_patch_range": 3,
            "panel_path": "panels/injection.png",
        },
    ]


def _event_rows(*, ord_alert: bool = False) -> list[dict[str, object]]:
    return [
        {
            "feature_set": "raw_rvfm",
            "case_id": "src_h0",
            "case_class": "H0_CLEAR",
            "radar_id": "KTLX",
            "split": "test",
            "source_case_id": "src_h0",
            "is_source_control": True,
            "event_role": "synthetic_source_control",
            "target_fpr": 0.05,
            "patch_threshold": 0.5,
            "event_scorer": "large_component_top3_mean",
            "event_score": 0.85,
            "case_label": 0,
            "num_patches": 32,
            "num_positive_patches": 0,
            "max_positive_score": "",
            "component_count": 1,
            "max_component_patches": 8,
            "max_component_time_patches": 2,
            "event_threshold": 0.90,
            "event_threshold_raw": 0.90,
            "event_threshold_policy": "finite_sample_conservative",
            "event_threshold_reason": "test",
            "event_threshold_validation_h0_max": 0.88,
            "event_threshold_positive_reference": 0.95,
            "event_alert": False,
        },
        {
            "feature_set": "raw_rvfm",
            "case_id": "ord_h0",
            "case_class": "H0_CLEAR",
            "radar_id": "KTLX",
            "split": "validation",
            "source_case_id": "ord_h0",
            "is_source_control": False,
            "event_role": "ordinary_h0",
            "target_fpr": 0.05,
            "patch_threshold": 0.5,
            "event_scorer": "large_component_top3_mean",
            "event_score": 0.91 if ord_alert else 0.89,
            "case_label": 0,
            "num_patches": 32,
            "num_positive_patches": 0,
            "max_positive_score": "",
            "component_count": 1,
            "max_component_patches": 8,
            "max_component_time_patches": 2,
            "event_threshold": 0.90,
            "event_threshold_raw": 0.90,
            "event_threshold_policy": "finite_sample_conservative",
            "event_threshold_reason": "test",
            "event_threshold_validation_h0_max": 0.88,
            "event_threshold_positive_reference": 0.95,
            "event_alert": ord_alert,
        },
        {
            "feature_set": "raw_rvfm",
            "case_id": "inj_h1",
            "case_class": "H1_SYNTH_INJECTED",
            "radar_id": "KTLX",
            "split": "test",
            "source_case_id": "src_h0",
            "is_source_control": False,
            "event_role": "synthetic_injection",
            "target_fpr": 0.05,
            "patch_threshold": 0.5,
            "event_scorer": "large_component_top3_mean",
            "event_score": 0.91,
            "case_label": 1,
            "num_patches": 32,
            "num_positive_patches": 5,
            "max_positive_score": 0.95,
            "component_count": 1,
            "max_component_patches": 8,
            "max_component_time_patches": 2,
            "event_threshold": 0.90,
            "event_threshold_raw": 0.90,
            "event_threshold_policy": "finite_sample_conservative",
            "event_threshold_reason": "test",
            "event_threshold_validation_h0_max": 0.88,
            "event_threshold_positive_reference": 0.95,
            "event_alert": True,
        },
    ]


def test_boundary_h0_artifacts_and_gate_report(tmp_path: Path) -> None:
    boundary_csv = tmp_path / "boundary_cases.csv"
    event_csv = tmp_path / "event_scores.csv"
    pd.DataFrame(_boundary_rows()).to_csv(boundary_csv, index=False)
    pd.DataFrame(_event_rows()).to_csv(event_csv, index=False)

    out_dir = tmp_path / "boundary_gate"
    summary = build_boundary_h0_artifacts(
        boundary_cases_csv=boundary_csv,
        event_scores_csv=event_csv,
        out_dir=out_dir,
        feature_set="raw_rvfm",
        scorer="large_component_top3_mean",
        target_fpr=0.05,
        max_boundary_alerts=0,
    )

    assert summary["boundary_h0_case_count"] == 2
    assert summary["gate_passed"] is True
    assert (out_dir / "boundary_h0_review_status.csv").exists()
    assert (out_dir / "h0_boundary_cases.jsonl").exists()
    assert (out_dir / "h0_boundary_case_ids.txt").read_text(encoding="utf-8").splitlines() == ["ord_h0", "src_h0"]

    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "h0_boundary_cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["case_id"] for row in manifest_rows} == {"src_h0", "ord_h0"}
    assert all(row["boundary_group"] == BOUNDARY_GROUP for row in manifest_rows)
    assert all(row["review_label"] == "hard_negative" for row in manifest_rows)

    annotated = pd.read_csv(out_dir / "patch_transfer_event_scores_boundary_annotated.csv")
    boundary_groups = dict(zip(annotated["case_id"], annotated["boundary_group"]))
    assert boundary_groups["src_h0"] == BOUNDARY_GROUP
    assert boundary_groups["ord_h0"] == BOUNDARY_GROUP
    assert boundary_groups["inj_h1"] == "NON_BOUNDARY"

    gate = json.loads((out_dir / "boundary_h0_gate_report.json").read_text(encoding="utf-8"))
    assert gate["passed"] is True
    assert gate["criteria"]["boundary_h0_alert_count"]["value"] == 0


def test_boundary_gate_report_fails_on_boundary_alert() -> None:
    boundary = pd.DataFrame(_boundary_rows()).iloc[:2].copy()
    boundary["boundary_group"] = BOUNDARY_GROUP
    boundary["review_label"] = "hard_negative"
    boundary["review_status"] = "unreviewed"
    event_scores = pd.DataFrame(_event_rows(ord_alert=True))

    report = boundary_gate_report(
        event_scores,
        boundary,
        feature_set="raw_rvfm",
        scorer="large_component_top3_mean",
        target_fpr=0.05,
        max_boundary_alerts=0,
    )

    assert report["passed"] is False
    assert report["criteria"]["boundary_h0_alert_count"]["value"] == 1
