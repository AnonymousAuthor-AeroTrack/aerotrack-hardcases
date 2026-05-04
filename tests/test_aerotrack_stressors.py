from __future__ import annotations

import numpy as np

from src.aerotrack import apply_stressor, build_synthetic_volume, proxy_truth_mask


def test_injection_stressor_adds_truth_mask() -> None:
    volume = build_synthetic_volume(include_signal=False, T=4, A=10, R=16, seed=1)

    stressed = apply_stressor(
        volume,
        stressor_type="injection",
        params={"amplitude_dbz": 5.0, "start_azimuth_idx": 2, "start_range_idx": 4},
    )

    mask = stressed.metadata["label_mask"]
    assert stressed.shape == volume.shape
    assert mask.shape == volume.shape
    assert bool(mask.any())
    assert stressed.metadata["truth_source"] == "synthetic_injection"


def test_event_injection_stressor_adds_footprint_truth_mask() -> None:
    volume = build_synthetic_volume(include_signal=False, T=6, A=48, R=64, seed=11)

    stressed = apply_stressor(
        volume,
        stressor_type="injection",
        params={
            "event_scale": True,
            "morphology": "diffuse_layer",
            "amplitude_dbz": -5.0,
            "start_azimuth_idx": 22,
            "start_range_idx": 24,
            "azimuth_width_bins": 6,
            "range_width_bins": 7,
            "duration_volumes": 5,
            "random_seed": 2,
        },
    )

    mask = np.asarray(stressed.metadata["label_mask"], dtype=bool)
    assert stressed.shape == volume.shape
    assert int(mask.sum()) > 5
    assert stressed.metadata["truth_source"] == "synthetic_injection"
    assert stressed.metadata["injection"]["mode"] == "event"
    assert stressed.metadata["stressor_applied"]["morphology"] == "diffuse_layer"


def test_dropout_stressor_preserves_pre_dropout_truth() -> None:
    volume = build_synthetic_volume(include_signal=True, T=5, A=10, R=16, seed=2)
    before_truth = proxy_truth_mask(volume)

    stressed = apply_stressor(volume, stressor_type="dropout", params={"dropout_fraction": 0.4, "random_seed": 3})

    assert stressed.shape == volume.shape
    assert np.array_equal(stressed.metadata["label_mask"], before_truth)
    assert int((~stressed.valid()).sum()) > 0


def test_reduced_cadence_stressor_slices_time_and_truth() -> None:
    volume = build_synthetic_volume(include_signal=True, T=6, A=10, R=16, seed=4)

    stressed = apply_stressor(volume, stressor_type="reduced_cadence", params={"stride": 2})

    assert stressed.shape[0] == 3
    assert stressed.metadata["label_mask"].shape == stressed.shape
