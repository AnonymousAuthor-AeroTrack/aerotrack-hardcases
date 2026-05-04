from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.rvfm_extra_paper_diagnostics import (
    build_h0_type_breakdown,
    build_injection_source_control_ablation,
    build_real_h1_sanity_gap,
)


def _event_row(
    *,
    feature_set: str = "raw_rvfm",
    case_id: str,
    split: str,
    case_class: str,
    case_label: int,
    event_score: float,
    alert: bool,
    source_score: float | None = None,
    source_found: bool | None = None,
) -> dict[str, object]:
    return {
        "feature_set": feature_set,
        "case_id": case_id,
        "case_class": case_class,
        "radar_id": "KTLX",
        "split": split,
        "source_case_id": "source",
        "is_source_control": case_label == 0,
        "event_role": "synthetic_injection" if case_label else "synthetic_source_control",
        "target_fpr": 0.05,
        "patch_threshold": 0.5,
        "event_scorer": "large_component_mass_top3",
        "event_score": event_score,
        "case_label": case_label,
        "num_patches": 8,
        "num_positive_patches": 2 if case_label else 0,
        "max_positive_score": event_score if case_label else "",
        "component_count": 1 if event_score else 0,
        "max_component_patches": 3,
        "max_component_time_patches": 2,
        "event_threshold": 1.0,
        "event_threshold_raw": 1.0,
        "event_threshold_policy": "finite_sample_conservative",
        "event_threshold_reason": "test",
        "event_threshold_validation_h0_max": 0.8,
        "event_threshold_positive_reference": 1.2,
        "event_alert": alert,
        "source_event_score": "" if source_score is None else source_score,
        "source_event_found": "" if source_found is None else source_found,
    }


def test_h0_type_breakdown_counts_alerts_by_method() -> None:
    events = pd.DataFrame(
        [
            _event_row(case_id="h0a", split="test", case_class="H0_CLEAR", case_label=0, event_score=0.2, alert=False),
            _event_row(case_id="h0b", split="test", case_class="H0_PRECIP", case_label=0, event_score=1.3, alert=True),
            _event_row(
                feature_set="raw",
                case_id="h0b",
                split="test",
                case_class="H0_PRECIP",
                case_label=0,
                event_score=1.3,
                alert=True,
            ),
        ]
    )
    events["event_alert_bool"] = events["event_alert"].astype(bool)
    events["event_score_float"] = events["event_score"].astype(float)
    events["case_label_int"] = events["case_label"].astype(int)

    breakdown = build_h0_type_breakdown(events, event_scorer="large_component_mass_top3", target_fpr=0.05)

    row = breakdown[(breakdown["feature_set"] == "raw_rvfm") & (breakdown["case_class"] == "H0_PRECIP")].iloc[0]
    assert row["case_count"] == 1
    assert row["alert_count"] == 1
    assert row["realized_fpr"] == 1.0


def test_injection_source_control_ablation_reports_delta() -> None:
    events = pd.DataFrame(
        [
            _event_row(
                case_id="source",
                split="test",
                case_class="H0_CLEAR",
                case_label=0,
                event_score=0.4,
                alert=False,
            ),
            _event_row(
                case_id="h1",
                split="test",
                case_class="H1_SYNTH_INJECTED",
                case_label=1,
                event_score=2.5,
                alert=True,
            )
        ]
    )

    table, summary = build_injection_source_control_ablation(
        events,
        feature_set="raw_rvfm",
        event_scorer="large_component_mass_top3",
        target_fpr=0.05,
    )

    assert summary["available"] is True
    assert summary["test_synthetic_case_count"] == 1
    assert summary["test_injected_alert_count"] == 1
    assert summary["test_source_event_found_count"] == 0
    assert float(table.loc[0, "score_delta_vs_source"]) == 2.1


def test_real_h1_gap_is_explicit_when_missing() -> None:
    manifest = pd.DataFrame(
        [
            {
                "case_id": "h0",
                "split": "test",
                "case_class": "H0_CLEAR",
                "radar_id": "KTLX",
                "truth_source": "known_negative_protocol",
            },
            {
                "case_id": "h1",
                "split": "test",
                "case_class": "H1_SYNTH_INJECTED",
                "radar_id": "KTLX",
                "truth_source": "synthetic_injection",
            },
        ]
    )

    table, summary = build_real_h1_sanity_gap(manifest)

    assert summary["available"] is False
    assert table.loc[0, "status"] == "not_available_in_v0_1"
