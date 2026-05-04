from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.rvfm_boundary_scorer_sweep import build_boundary_scorer_sweep, scorer_sweep


def _event_row(
    *,
    feature_set: str,
    scorer: str,
    case_id: str,
    case_label: int,
    split: str,
    score: float,
    threshold: float,
    alert: bool,
) -> dict[str, object]:
    return {
        "feature_set": feature_set,
        "case_id": case_id,
        "case_class": "H1_SYNTH_INJECTED" if case_label else "H0_CLEAR",
        "radar_id": "KTLX",
        "split": split,
        "source_case_id": case_id,
        "is_source_control": False,
        "event_role": "synthetic_injection" if case_label else "ordinary_h0",
        "target_fpr": 0.05,
        "patch_threshold": 0.5,
        "event_scorer": scorer,
        "event_score": score,
        "case_label": case_label,
        "num_patches": 32,
        "num_positive_patches": 5 if case_label else 0,
        "max_positive_score": 0.9 if case_label else "",
        "component_count": 1,
        "max_component_patches": 8,
        "max_component_time_patches": 2,
        "event_threshold": threshold,
        "event_threshold_raw": threshold,
        "event_threshold_policy": "source_delta_train_h0_quantile"
        if scorer.startswith("source_delta_")
        else "finite_sample_conservative",
        "event_threshold_reason": "test",
        "event_threshold_validation_h0_max": 0.8,
        "event_threshold_positive_reference": 0.9,
        "event_alert": alert,
    }


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    # Deployable scorer passes boundary, but with a thin positive margin.
    rows.extend(
        [
            _event_row(
                feature_set="raw_rvfm",
                scorer="large_component_top3_mean",
                case_id="boundary_h0",
                case_label=0,
                split="test",
                score=0.89,
                threshold=0.90,
                alert=False,
            ),
            _event_row(
                feature_set="raw_rvfm",
                scorer="large_component_top3_mean",
                case_id="test_h1",
                case_label=1,
                split="test",
                score=0.91,
                threshold=0.90,
                alert=True,
            ),
            _event_row(
                feature_set="raw_rvfm",
                scorer="large_component_top3_mean",
                case_id="test_h0",
                case_label=0,
                split="test",
                score=0.10,
                threshold=0.90,
                alert=False,
            ),
        ]
    )
    # Diagnostic source-delta scorer passes boundary and has a better H1 margin.
    rows.extend(
        [
            _event_row(
                feature_set="raw_rvfm",
                scorer="source_delta_top1pct_mean",
                case_id="boundary_h0",
                case_label=0,
                split="test",
                score=0.0,
                threshold=0.0,
                alert=False,
            ),
            _event_row(
                feature_set="raw_rvfm",
                scorer="source_delta_top1pct_mean",
                case_id="test_h1",
                case_label=1,
                split="test",
                score=0.20,
                threshold=0.0,
                alert=True,
            ),
            _event_row(
                feature_set="raw_rvfm",
                scorer="source_delta_top1pct_mean",
                case_id="test_h0",
                case_label=0,
                split="test",
                score=0.0,
                threshold=0.0,
                alert=False,
            ),
        ]
    )
    # A higher-margin deployable scorer is rejected because it alerts the boundary H0.
    rows.extend(
        [
            _event_row(
                feature_set="rvfm",
                scorer="top5_mean",
                case_id="boundary_h0",
                case_label=0,
                split="test",
                score=0.95,
                threshold=0.90,
                alert=True,
            ),
            _event_row(
                feature_set="rvfm",
                scorer="top5_mean",
                case_id="test_h1",
                case_label=1,
                split="test",
                score=0.99,
                threshold=0.90,
                alert=True,
            ),
        ]
    )
    return rows


def test_scorer_sweep_separates_deployable_and_diagnostic() -> None:
    sweep = scorer_sweep(
        pd.DataFrame(_rows()),
        {"boundary_h0"},
        target_fpr=0.05,
        max_boundary_alerts=0,
    )

    deployable = sweep[(sweep["event_scorer"] == "large_component_top3_mean")].iloc[0]
    diagnostic = sweep[(sweep["event_scorer"] == "source_delta_top1pct_mean")].iloc[0]
    rejected = sweep[(sweep["event_scorer"] == "top5_mean")].iloc[0]

    assert deployable["scorer_kind"] == "deployable"
    assert bool(deployable["boundary_passed"]) is True
    assert abs(float(deployable["test_h1_min_margin"]) - 0.01) < 1.0e-9
    assert diagnostic["scorer_kind"] == "diagnostic_source_delta"
    assert abs(float(diagnostic["test_h1_min_margin"]) - 0.20) < 1.0e-9
    assert bool(rejected["boundary_passed"]) is False


def test_boundary_scorer_sweep_cli_artifacts(tmp_path: Path) -> None:
    event_csv = tmp_path / "event_scores.csv"
    boundary_csv = tmp_path / "boundary_cases.csv"
    pd.DataFrame(_rows()).to_csv(event_csv, index=False)
    pd.DataFrame(
        [
            {
                "case_id": "boundary_h0",
                "case_class": "H0_CLEAR",
                "case_label": 0,
                "split": "test",
                "selection_bucket": "ordinary_h0_boundary",
                "event_score": 0.89,
                "event_threshold": 0.90,
                "margin": -0.01,
            }
        ]
    ).to_csv(boundary_csv, index=False)

    out_dir = tmp_path / "sweep"
    summary = build_boundary_scorer_sweep(
        event_scores_csv=event_csv,
        boundary_cases_csv=boundary_csv,
        out_dir=out_dir,
        target_fpr=0.05,
        max_boundary_alerts=0,
    )

    assert Path(summary["sweep_csv"]).exists()
    assert Path(summary["sweep_json"]).exists()
    assert Path(summary["sweep_markdown"]).exists()
    payload = json.loads(Path(summary["sweep_json"]).read_text(encoding="utf-8"))
    assert payload["best_deployable"]["event_scorer"] == "large_component_top3_mean"
    assert payload["best_diagnostic_source_delta"]["event_scorer"] == "source_delta_top1pct_mean"
