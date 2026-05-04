from __future__ import annotations

import pandas as pd

from scripts.rvfm_boundary_baseline_table import build_boundary_baseline_counts


def test_build_boundary_baseline_counts_reports_each_method() -> None:
    boundary = pd.DataFrame(
        [
            {"case_id": "h0_a", "case_class": "H0_CLEAR"},
            {"case_id": "h0_b", "case_class": "H0_PRECIP"},
            {"case_id": "h1_a", "case_class": "H1_SYNTH_INJECTED"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "feature_set": "fixed_threshold_proxy",
                "case_id": "h0_a",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "event_score": 0.0,
                "event_threshold": 1.0,
                "event_alert": False,
            },
            {
                "feature_set": "fixed_threshold_proxy",
                "case_id": "h0_b",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "event_score": 0.0,
                "event_threshold": 1.0,
                "event_alert": False,
            },
            {
                "feature_set": "raw",
                "case_id": "h0_a",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "event_score": 2.0,
                "event_threshold": 1.0,
                "event_alert": True,
            },
            {
                "feature_set": "raw",
                "case_id": "h0_b",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "event_score": 0.5,
                "event_threshold": 1.0,
                "event_alert": False,
            },
            {
                "feature_set": "raw",
                "case_id": "h1_a",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "event_score": 8.0,
                "event_threshold": 1.0,
                "event_alert": True,
            },
        ]
    )

    table = build_boundary_baseline_counts(
        boundary_cases=boundary,
        event_scores=events,
        event_scorer="large_component_mass_top3",
        target_fpr=0.05,
        feature_order=("fixed_threshold_proxy", "raw"),
    )

    by_method = table.set_index("feature_set")
    assert int(by_method.loc["fixed_threshold_proxy", "boundary_h0_case_count"]) == 2
    assert int(by_method.loc["fixed_threshold_proxy", "boundary_h0_alert_count"]) == 0
    assert int(by_method.loc["raw", "boundary_h0_alert_count"]) == 1
    assert float(by_method.loc["raw", "boundary_h0_realized_fpr"]) == 0.5
