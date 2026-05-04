from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.rvfm_paper_artifacts import generate_paper_artifacts


pytest.importorskip("matplotlib")


def _event_row(
    *,
    feature_set: str,
    case_id: str,
    case_label: int,
    split: str,
    score: float,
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
        "event_scorer": "large_component_mass_top3",
        "event_score": score,
        "case_label": case_label,
        "num_patches": 8,
        "num_positive_patches": 2 if case_label else 0,
        "max_positive_score": 0.8 if case_label else "",
        "component_count": 1,
        "max_component_patches": 4,
        "max_component_time_patches": 2,
        "event_threshold": 1.0,
        "event_threshold_raw": 1.0,
        "event_threshold_policy": "finite_sample_sparse_support",
        "event_threshold_reason": "test",
        "event_threshold_validation_h0_max": 1.0,
        "event_threshold_positive_reference": 1.1,
        "event_alert": alert,
    }


def _patch_rows(*, feature_set: str, case_id: str, case_label: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for t in range(2):
        for a in range(2):
            for r in range(2):
                active = t == 1 and a == 1 and r == 1
                rows.append(
                    {
                        "feature_set": feature_set,
                        "path": f"{case_id}.npz",
                        "clip_id": f"{case_id}_clip",
                        "clip_index": 0,
                        "patch_index": len(rows),
                        "patch_t": t,
                        "patch_sweep": 0,
                        "patch_azimuth": a,
                        "patch_range": r,
                        "patch_grid_t": 2,
                        "patch_grid_sweep": 1,
                        "patch_grid_azimuth": 2,
                        "patch_grid_range": 2,
                        "case_id": case_id,
                        "case_class": "H1_SYNTH_INJECTED" if case_label else "H0_CLEAR",
                        "radar_id": "KTLX",
                        "split": "test",
                        "source_case_id": case_id,
                        "label": int(active and case_label),
                        "is_source_control": False,
                        "event_role": "synthetic_injection" if case_label else "ordinary_h0",
                        "score": 0.9 if active else 0.1,
                    }
                )
    return rows


def test_generate_paper_artifacts_writes_tables_and_figures(tmp_path: Path) -> None:
    paper = tmp_path / "paper"
    runs = tmp_path / "runs"
    baseline = tmp_path / "baseline"
    rvfm_event = runs / "rvfm_events.csv"
    rvfm_patch = runs / "rvfm_patches.csv"
    boundary = runs / "boundary_cases.csv"
    baseline_event = baseline / "baseline_event_scores.csv"
    for path in (runs, baseline):
        path.mkdir(parents=True)

    rvfm_rows = []
    baseline_rows = []
    for feature_set in ("raw", "raw_rvfm"):
        rvfm_rows.extend(
            [
                _event_row(feature_set=feature_set, case_id="train_h0", case_label=0, split="train", score=0.2, alert=False),
                _event_row(
                    feature_set=feature_set,
                    case_id="validation_h0",
                    case_label=0,
                    split="validation",
                    score=0.3,
                    alert=False,
                ),
                _event_row(feature_set=feature_set, case_id="test_h0", case_label=0, split="test", score=0.4, alert=False),
                _event_row(feature_set=feature_set, case_id="test_h1", case_label=1, split="test", score=1.2, alert=True),
            ]
        )
    for feature_set in ("fixed_threshold_proxy", "naive_smoother_alpha065"):
        baseline_rows.extend(
            [
                _event_row(feature_set=feature_set, case_id="train_h0", case_label=0, split="train", score=0.2, alert=False),
                _event_row(
                    feature_set=feature_set,
                    case_id="validation_h0",
                    case_label=0,
                    split="validation",
                    score=0.3,
                    alert=False,
                ),
                _event_row(feature_set=feature_set, case_id="test_h0", case_label=0, split="test", score=0.4, alert=False),
                _event_row(feature_set=feature_set, case_id="test_h1", case_label=1, split="test", score=0.7, alert=False),
            ]
        )
    pd.DataFrame(rvfm_rows).to_csv(rvfm_event, index=False)
    pd.DataFrame(_patch_rows(feature_set="raw_rvfm", case_id="test_h1", case_label=1)).to_csv(rvfm_patch, index=False)
    pd.DataFrame(baseline_rows).to_csv(baseline_event, index=False)
    pd.DataFrame([{"case_id": "test_h0", "case_class": "H0_CLEAR", "case_label": 0}]).to_csv(boundary, index=False)

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "event_scores": str(rvfm_event),
                "patch_scores": str(rvfm_patch),
                "boundary_cases": str(boundary),
                "selected": {
                    "feature_set": "raw_rvfm",
                    "event_scorer": "large_component_mass_top3",
                    "target_fpr": 0.05,
                },
            }
        ),
        encoding="utf-8",
    )
    summary = generate_paper_artifacts(
        config_path=config,
        baseline_dir=baseline,
        out_dir=tmp_path / "artifacts",
        paper_dir=paper,
    )

    assert Path(summary["method_comparison_csv"]).exists()
    assert Path(summary["manifest_counts_csv"]).exists()
    for figure in summary["figures"].values():
        assert Path(figure).exists()
        assert Path(figure).stat().st_size > 0
