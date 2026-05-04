from __future__ import annotations

import numpy as np

from src.aerotrack.models.rvfm.transfer import _event_threshold_policy


def test_event_threshold_policy_uses_validation_h0_when_train_event_support_is_sparse() -> None:
    train_h0 = [0.0] * 193 + [0.91]
    info = _event_threshold_policy(
        train_h0_scores=train_h0,
        validation_h0_scores=[0.94],
        calibration_positive_scores=[0.96, 0.99],
        target_fpr=0.05,
        scorer="large_component_top3_mean",
    )

    assert info["policy"] == "finite_sample_sparse_support"
    assert info["reason"] == "train_h0_sparse_use_validation_h0_max"
    assert info["threshold"] > 0.94
    assert np.isfinite(info["threshold"])


def test_event_threshold_policy_keeps_source_delta_raw_threshold() -> None:
    info = _event_threshold_policy(
        train_h0_scores=[0.0] * 20,
        validation_h0_scores=[0.8],
        calibration_positive_scores=[1.0],
        target_fpr=0.05,
        scorer="source_delta_component_excess_mass",
    )

    assert info["policy"] == "source_delta_train_h0_quantile"
    assert info["reason"] == "source_delta_diagnostic_uses_raw_threshold"
    assert info["threshold"] == info["raw_threshold"]


def test_event_threshold_policy_reports_zero_support_validation_fallback_reason() -> None:
    info = _event_threshold_policy(
        train_h0_scores=[0.0] * 20,
        validation_h0_scores=[0.8],
        calibration_positive_scores=[1.0],
        target_fpr=0.05,
        scorer="large_component_top3_mean",
    )

    assert info["policy"] == "finite_sample_conservative"
    assert info["reason"] == "train_h0_zero_use_validation_h0_max"
    assert info["threshold"] > 0.8
