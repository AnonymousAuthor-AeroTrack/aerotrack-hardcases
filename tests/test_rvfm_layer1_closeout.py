from __future__ import annotations

import pandas as pd

from scripts.rvfm_layer1_closeout import summarize_selected


def test_summarize_selected_reports_split_level_h0_fpr_and_h1_pd() -> None:
    rows = pd.DataFrame(
        [
            {
                "feature_set": "raw_rvfm",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "split": "test",
                "case_id": "h0",
                "case_label": 0,
                "event_score": 0.1,
                "event_alert": False,
                "event_threshold": 0.5,
                "event_threshold_policy": "finite_sample_sparse_support",
                "event_threshold_reason": "train_h0_sparse_use_validation_h0_max",
            },
            {
                "feature_set": "raw_rvfm",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "split": "test",
                "case_id": "h1",
                "case_label": 1,
                "event_score": 0.9,
                "event_alert": True,
                "event_threshold": 0.5,
                "event_threshold_policy": "finite_sample_sparse_support",
                "event_threshold_reason": "train_h0_sparse_use_validation_h0_max",
            },
        ]
    )

    summary = summarize_selected(
        rows,
        {
            "feature_set": "raw_rvfm",
            "event_scorer": "large_component_mass_top3",
            "target_fpr": 0.05,
        },
    )

    assert summary["event_threshold"] == 0.5
    assert summary["event_threshold_policy"] == "finite_sample_sparse_support"
    assert summary["test_h0_fpr"] == 0.0
    assert summary["test_h1_pd"] == 1.0
