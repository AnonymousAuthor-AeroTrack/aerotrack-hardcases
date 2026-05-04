from __future__ import annotations

import numpy as np

from src.aerotrack import (
    bird_insect_mixture,
    bioscatter_tbd_tracks,
    brier_score,
    build_synthetic_volume,
    detection_metrics_at_threshold,
    reliability_bins,
    threshold_at_false_event_rate,
)


def test_tbd_wrapper_recovers_synthetic_path() -> None:
    vol = build_synthetic_volume(T=7, A=8, R=16, include_signal=True, weak=False)
    label = np.asarray(vol.metadata["label_mask"], dtype=bool)
    p = np.full(vol.shape, 0.01, dtype=np.float32)
    p[label] = 0.9

    tracks = bioscatter_tbd_tracks(
        p,
        vol,
        params={"r_max_bins": 2, "d_max_bins": 1, "top_p_per_frame": 32, "max_paths": 1},
        score_threshold=0.05,
    )

    assert len(tracks) == 1
    assert max(tracks[0].range_indices) >= 8
    assert tracks[0].score > 0.05


def test_bird_insect_mixture_normalizes_biological_mass() -> None:
    vol = build_synthetic_volume(T=4, A=6, R=10, include_signal=True, weak=False)
    p_bio = np.clip(np.asarray(vol.metadata["label_mask"], dtype=np.float32) * 0.8, 0.0, 1.0)

    p_bird, p_insect, p_uncertain = bird_insect_mixture(vol, p_bio)

    total = p_bird + p_insect + p_uncertain
    assert np.all(total <= p_bio + 1e-6)
    assert float(np.max(p_bird)) > float(np.max(p_insect))


def test_calibration_metrics_are_well_formed() -> None:
    probs = np.asarray([0.05, 0.2, 0.8, 0.95], dtype=np.float32)
    labels = np.asarray([0, 0, 1, 1], dtype=np.float32)
    bins = reliability_bins(probs, labels, n_bins=2)
    tau = threshold_at_false_event_rate(np.asarray([0.1, 0.2, 0.3]), 0.34)
    metrics = detection_metrics_at_threshold(np.asarray([0.8, 0.9]), np.asarray([0.1, 0.2]), tau)

    assert brier_score(probs, labels) < 0.05
    assert len(bins) == 2
    assert tau >= 0.2
    assert metrics["pd"] == 1.0
    assert metrics["false_event_rate"] <= 1.0
