from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.rvfm_learned_background_estimator import run_learned_background_estimator


def _event_row(
    *,
    case_id: str,
    source_case_id: str,
    case_label: int,
    split: str,
    score: float,
) -> dict[str, object]:
    return {
        "feature_set": "raw_rvfm",
        "case_id": case_id,
        "case_class": "H1_SYNTH_INJECTED" if case_label else "H0_CLEAR",
        "radar_id": "KTLX",
        "split": split,
        "source_case_id": source_case_id,
        "is_source_control": case_id == source_case_id and case_id.startswith("src"),
        "event_role": "synthetic_injection" if case_label else "ordinary_h0",
        "target_fpr": 0.05,
        "patch_threshold": 0.5,
        "event_scorer": "large_component_top3_mean",
        "event_score": score,
        "case_label": case_label,
        "num_patches": 16,
        "num_positive_patches": 3 if case_label else 0,
        "max_positive_score": 0.9 if case_label else "",
        "component_count": 1,
        "max_component_patches": 4,
        "max_component_time_patches": 2,
        "event_threshold": 0.3,
        "event_threshold_raw": 0.3,
        "event_threshold_policy": "test",
        "event_threshold_reason": "test",
        "event_threshold_validation_h0_max": 0.2,
        "event_threshold_positive_reference": 0.9,
        "event_alert": score > 0.3,
    }


def _patch_rows(case_id: str, scores: list[float]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, score in enumerate(scores):
        rows.append(
            {
                "feature_set": "raw_rvfm",
                "path": f"{case_id}.npz",
                "clip_id": case_id,
                "clip_index": 0,
                "patch_index": idx,
                "patch_t": idx // 4,
                "patch_sweep": 0,
                "patch_azimuth": idx % 4,
                "patch_range": 0,
                "patch_grid_t": 4,
                "patch_grid_sweep": 1,
                "patch_grid_azimuth": 4,
                "patch_grid_range": 1,
                "case_id": case_id,
                "case_class": "H1_SYNTH_INJECTED" if case_id.startswith("h1") else "H0_CLEAR",
                "radar_id": "KTLX",
                "split": "test" if "test" in case_id else "train",
                "source_case_id": case_id.replace("h1", "src") if case_id.startswith("h1") else case_id,
                "label": 1 if case_id.startswith("h1") and idx >= 13 else 0,
                "is_source_control": case_id.startswith("src"),
                "event_role": "synthetic_injection" if case_id.startswith("h1") else "ordinary_h0",
                "score": score,
            }
        )
    return rows


def test_learned_background_estimator_writes_artifacts(tmp_path: Path) -> None:
    event_csv = tmp_path / "event_scores.csv"
    patch_csv = tmp_path / "patch_scores.csv"
    boundary_csv = tmp_path / "boundary_cases.csv"
    out_dir = tmp_path / "learned_background"

    event_rows = [
        _event_row(case_id="train_h0", source_case_id="train_h0", case_label=0, split="train", score=0.10),
        _event_row(case_id="train_h0_b", source_case_id="train_h0_b", case_label=0, split="train", score=0.20),
        _event_row(case_id="src_train", source_case_id="src_train", case_label=0, split="train", score=0.12),
        _event_row(case_id="h1_train", source_case_id="src_train", case_label=1, split="train", score=0.82),
        _event_row(case_id="validation_h0", source_case_id="validation_h0", case_label=0, split="validation", score=0.18),
        _event_row(case_id="src_test", source_case_id="src_test", case_label=0, split="test", score=0.24),
        _event_row(case_id="h1_test", source_case_id="src_test", case_label=1, split="test", score=0.86),
        _event_row(case_id="boundary_h0_test", source_case_id="boundary_h0_test", case_label=0, split="test", score=0.26),
    ]
    patch_rows: list[dict[str, object]] = []
    patch_rows.extend(_patch_rows("train_h0", [0.10] * 16))
    patch_rows.extend(_patch_rows("train_h0_b", [0.20] * 16))
    patch_rows.extend(_patch_rows("src_train", [0.12] * 16))
    patch_rows.extend(_patch_rows("h1_train", [0.12] * 13 + [0.80, 0.82, 0.84]))
    patch_rows.extend(_patch_rows("validation_h0", [0.18] * 16))
    patch_rows.extend(_patch_rows("src_test", [0.24] * 16))
    patch_rows.extend(_patch_rows("h1_test", [0.24] * 13 + [0.84, 0.86, 0.88]))
    patch_rows.extend(_patch_rows("boundary_h0_test", [0.26] * 16))

    pd.DataFrame(event_rows).to_csv(event_csv, index=False)
    pd.DataFrame(patch_rows).to_csv(patch_csv, index=False)
    pd.DataFrame(
        [
            {
                "case_id": "boundary_h0_test",
                "case_class": "H0_CLEAR",
                "split": "test",
                "case_label": 0,
                "event_score": 0.26,
                "event_threshold": 0.3,
                "margin": -0.04,
            }
        ]
    ).to_csv(boundary_csv, index=False)

    summary = run_learned_background_estimator(
        event_scores_csv=event_csv,
        patch_scores_csv=patch_csv,
        boundary_cases_csv=boundary_csv,
        out_dir=out_dir,
        target_fpr=0.05,
        feature_sets=("raw_rvfm",),
        base_scorers=("large_component_top3_mean",),
        feature_modes=("patch_distribution",),
        ridge_alphas=(0.0,),
        max_boundary_alerts=0,
        chunksize=8,
    )

    assert Path(summary["case_scores_csv"]).exists()
    assert Path(summary["summary_csv"]).exists()
    assert Path(summary["summary_json"]).exists()
    assert Path(summary["report_markdown"]).exists()
    best = summary["best_candidate"]
    assert best is not None
    assert best["boundary_alert_count"] == 0
    assert best["test_h1_pd"] == 1.0

    rows = pd.read_csv(out_dir / "learned_background_case_scores.csv")
    selected = rows[(rows["case_id"] == "h1_test") & (rows["feature_mode"] == "patch_distribution")].iloc[0]
    assert bool(selected["event_alert"]) is True
    boundary = rows[(rows["case_id"] == "boundary_h0_test") & (rows["feature_mode"] == "patch_distribution")].iloc[0]
    assert bool(boundary["event_alert"]) is False

    payload = json.loads((out_dir / "learned_background_summary.json").read_text(encoding="utf-8"))
    assert payload["num_candidates"] == 1
