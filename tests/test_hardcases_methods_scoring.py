from __future__ import annotations

from pathlib import Path

import numpy as np

from src.aerotrack import build_synthetic_volume
from src.aerotrack_hardcases.io import load_case_bundle
from src.aerotrack_hardcases.manifest import HardCase
from src.aerotrack_hardcases.methods import run_named_method
from src.aerotrack_hardcases.scoring import _event_threshold, aggregate_leaderboard, calibrate_thresholds, score_outputs
from src.aerotrack_hardcases.schemas import MethodOutput


def _write_npz(path: Path, *, include_signal: bool) -> None:
    volume = build_synthetic_volume(include_signal=include_signal, T=4, A=12, R=20, seed=4 if include_signal else 1)
    np.savez_compressed(
        path,
        **{f"field_{name}": values for name, values in volume.fields.items()},
        time_utc=np.asarray(volume.time_utc),
        site_id=np.asarray(volume.site_id),
        range_m=volume.range_m,
        azimuth_deg=volume.azimuth_deg,
        elevation_deg=volume.elevation_deg,
        valid_mask=volume.valid(),
    )


def _case(case_id: str, case_class: str, split: str, path: Path, *, stressor: str = "none") -> HardCase:
    return HardCase(
        case_id=case_id,
        radar_id="SYN",
        start_time_utc="2026-04-23T00:00:00Z",
        end_time_utc="2026-04-23T00:30:00Z",
        split=split,
        source_case_id=case_id,
        case_class=case_class,
        label_policy="calibration_only" if case_class.startswith("H0") else "hard",
        weather_risk="low",
        insect_risk="low",
        clutter_risk="low",
        beam_geometry_risk="low",
        coverage_risk="low",
        stressor_type=stressor,
        stressor_parameters={"amplitude_dbz": 6.0, "start_azimuth_idx": 2, "start_range_idx": 5} if stressor == "injection" else {},
        truth_source="synthetic_injection" if stressor == "injection" else "known_negative_protocol",
        local_paths=(str(path),),
        usable_for_calibration=case_class.startswith("H0") and split == "train",
        usable_for_detection_metrics=True,
    )


def test_builtin_methods_save_load_and_score(tmp_path: Path) -> None:
    h0_path = tmp_path / "h0.npz"
    h1_path = tmp_path / "h1.npz"
    _write_npz(h0_path, include_signal=False)
    _write_npz(h1_path, include_signal=False)
    cases = [
        _case("h0", "H0_CLEAR", "train", h0_path),
        _case("h1", "H1_SYNTH_INJECTED", "test", h1_path, stressor="injection"),
    ]

    outputs = {}
    for case in cases:
        bundle = load_case_bundle(case)
        outputs[case.case_id] = {}
        for method in ("fixed_threshold", "naive_smoother", "aerotrack_current"):
            output = run_named_method(method, bundle)
            saved = output.save_npz(tmp_path / method / f"{case.case_id}.npz")
            loaded = MethodOutput.load_npz(saved)
            outputs[case.case_id][method] = loaded
            assert loaded.case_id == case.case_id
            assert loaded.p_bio.shape == output.p_bio.shape

    thresholds = calibrate_thresholds(cases, outputs, fpr_targets=(0.05,))
    rows = score_outputs(cases, outputs, thresholds)
    leaderboard = aggregate_leaderboard(rows, split="test", target_fpr=0.05)

    assert thresholds["calibration_case_ids"] == ["h0"]
    assert rows
    assert {row["method"] for row in leaderboard} == {"fixed_threshold", "naive_smoother", "aerotrack_current"}


def test_event_score_prefers_persistent_area_over_single_hot_pixel() -> None:
    isolated = np.zeros((4, 12, 12), dtype=np.float32)
    isolated[0, 0, 0] = 1.0
    coherent = np.zeros((4, 12, 12), dtype=np.float32)
    coherent[:, 3:8, 4:9] = 0.65

    isolated_output = MethodOutput(case_id="a", method_name="m", method_version="0", p_bio=isolated)
    coherent_output = MethodOutput(case_id="b", method_name="m", method_version="0", p_bio=coherent)

    assert coherent_output.event_score() > isolated_output.event_score()


def test_event_threshold_uses_quantile_for_small_h0_calibration_sets() -> None:
    scores = [0.1, 0.2, 0.3, 0.4]

    threshold = _event_threshold(scores, 0.10)

    assert threshold < max(scores)
    assert threshold > 0.3
