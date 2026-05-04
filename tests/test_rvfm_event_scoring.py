from __future__ import annotations

import numpy as np

from src.aerotrack.models.rvfm.event_scoring import (
    component_event_scores,
    event_threshold_policy,
    threshold_from_scores,
)
from src.aerotrack.models.rvfm.transfer import (
    _component_event_scores as transfer_component_event_scores,
    _event_threshold_policy as transfer_event_threshold_policy,
    _threshold as transfer_threshold,
)


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for t in range(3):
        for a in range(4):
            for r in range(4):
                score = 0.1
                if t in {0, 1} and a in {1, 2} and r in {1, 2}:
                    score = 0.9 - 0.02 * t
                rows.append(
                    {
                        "score": score,
                        "patch_t": t,
                        "patch_sweep": 0,
                        "patch_azimuth": a,
                        "patch_range": r,
                        "patch_grid_t": 3,
                        "patch_grid_sweep": 1,
                        "patch_grid_azimuth": 4,
                        "patch_grid_range": 4,
                    }
                )
    return rows


def test_shared_component_event_scores_match_transfer_implementation() -> None:
    expected = transfer_component_event_scores(_rows(), patch_threshold=0.5, min_component_patches=2, min_time_patches=2)
    actual = component_event_scores(_rows(), patch_threshold=0.5, min_component_patches=2, min_time_patches=2)
    assert actual == expected


def test_shared_threshold_policy_matches_transfer_implementation() -> None:
    train = [0.0, 0.0, 0.1, 0.0]
    validation = [0.2, 0.3]
    positives = [0.4, 0.5]

    assert threshold_from_scores(train, 0.05) == transfer_threshold(train, 0.05)

    expected = transfer_event_threshold_policy(
        train_h0_scores=train,
        validation_h0_scores=validation,
        calibration_positive_scores=positives,
        target_fpr=0.05,
        scorer="large_component_mass_top3",
    )
    actual = event_threshold_policy(
        train_h0_scores=train,
        validation_h0_scores=validation,
        calibration_positive_scores=positives,
        target_fpr=0.05,
        scorer="large_component_mass_top3",
    )
    assert actual == expected
    assert np.isfinite(actual["threshold"])
