from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.rvfm_injection_moment_ablation import (
    make_injection_moment_variant,
    moment_variant_channel_indices,
    summarize_injection_moment_ablation,
)
from src.aerotrack.models.rvfm.tensorize import AUX_CHANNELS, DATA_CHANNELS, RVFMClipTensor


def _clip(value: float, *, case_id: str = "case") -> RVFMClipTensor:
    shape = (3, 1, 4, 4, len(DATA_CHANNELS))
    return RVFMClipTensor(
        x_data=np.full(shape, value, dtype=np.float32),
        x_aux=np.zeros((3, 1, 4, 4, len(AUX_CHANNELS)), dtype=np.float32),
        valid_mask=np.ones(shape, dtype=bool),
        missing_mask=np.zeros(shape, dtype=bool),
        data_channels=DATA_CHANNELS,
        aux_channels=AUX_CHANNELS,
        time_utc=("t0", "t1", "t2"),
        range_m=np.arange(4, dtype=np.float32),
        azimuth_deg=np.zeros((3, 4), dtype=np.float32),
        elevation_deg=np.zeros((3, 4), dtype=np.float32),
        truth_mask=np.ones((3, 1, 4, 4), dtype=bool),
        truth_source="synthetic_injection",
        metadata={"case_id": case_id, "case_class": "H1_SYNTH_INJECTED", "source_case_id": "source"},
    )


def test_moment_variant_channel_indices() -> None:
    assert moment_variant_channel_indices(DATA_CHANNELS, "reflectivity_only") == [0]
    assert moment_variant_channel_indices(DATA_CHANNELS, "reflectivity_velocity") == [0, 1, 2]
    assert moment_variant_channel_indices(DATA_CHANNELS, "full_current") == list(range(len(DATA_CHANNELS)))


def test_make_injection_moment_variant_copies_only_selected_channels() -> None:
    source = _clip(0.0, case_id="source")
    injected = _clip(1.0, case_id="injected")

    reflectivity_only = make_injection_moment_variant(source=source, injected=injected, variant="reflectivity_only")
    reflectivity_velocity = make_injection_moment_variant(
        source=source,
        injected=injected,
        variant="reflectivity_velocity",
    )
    full = make_injection_moment_variant(source=source, injected=injected, variant="full_current")

    assert np.all(reflectivity_only.x_data[..., 0] == 1.0)
    assert np.all(reflectivity_only.x_data[..., 1:] == 0.0)
    assert np.all(reflectivity_velocity.x_data[..., 0:3] == 1.0)
    assert np.all(reflectivity_velocity.x_data[..., 3:] == 0.0)
    assert np.all(full.x_data == 1.0)
    assert reflectivity_only.metadata["injection_moment_variant"] == "reflectivity_only"


def test_summarize_injection_moment_ablation_counts_test_positive_alerts() -> None:
    frame = pd.DataFrame(
        [
            {
                "feature_set": "raw_rvfm",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "split": "test",
                "case_label": 1,
                "case_id": "h1_a",
                "event_alert": True,
            },
            {
                "feature_set": "raw_rvfm",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "split": "test",
                "case_label": 1,
                "case_id": "h1_b",
                "event_alert": False,
            },
            {
                "feature_set": "raw_rvfm",
                "event_scorer": "large_component_mass_top3",
                "target_fpr": 0.05,
                "split": "test",
                "case_label": 0,
                "case_id": "h0_a",
                "event_alert": False,
            },
        ]
    )

    summary = summarize_injection_moment_ablation(
        variant_event_tables={"reflectivity_only": frame},
        event_scorer="large_component_mass_top3",
        target_fpr=0.05,
    )

    row = summary.iloc[0]
    assert row["injection_moment_variant"] == "reflectivity_only"
    assert int(row["test_h1_alerts"]) == 1
    assert int(row["test_h1_count"]) == 2
    assert float(row["test_h1_pd"]) == 0.5
