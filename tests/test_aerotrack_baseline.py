from __future__ import annotations

import numpy as np

from src.aerotrack import AeroTrackConfig, build_synthetic_volume, fixed_threshold_bioscatter, naive_temporal_smoother


def test_fixed_threshold_bioscatter_scores_synthetic_signal() -> None:
    vol = build_synthetic_volume(T=6, A=8, R=12, include_signal=True, weak=False)
    posterior = fixed_threshold_bioscatter(vol, AeroTrackConfig())
    label = np.asarray(vol.metadata["label_mask"], dtype=bool)

    assert float(np.mean(posterior.p_bio[label])) > float(np.mean(posterior.p_bio[~label]))
    assert posterior.p_weather_or_clutter.shape == vol.shape
    assert posterior.reliability_score.min() >= 0.0
    assert posterior.reliability_score.max() <= 1.0


def test_naive_temporal_smoother_reduces_dropouts_without_creating_signal_from_zero() -> None:
    p = np.zeros((4, 2, 3), dtype=np.float32)
    assert np.allclose(naive_temporal_smoother(p), 0.0)

    p[0, 0, 1] = 1.0
    smoothed = naive_temporal_smoother(p, alpha=0.5)
    assert smoothed[1, 0, 1] > 0.0
    assert smoothed[1, 0, 1] < smoothed[0, 0, 1]
