from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.aerotrack import (
    AeroTrackConfig,
    build_synthetic_volume,
    evaluate_injection_methods,
    inject_bioscatter_event,
    inject_bioscatter_path,
)


def test_inject_bioscatter_path_adds_labels_and_signal() -> None:
    background = build_synthetic_volume(include_signal=False, T=5, A=7, R=12)
    injected = inject_bioscatter_path(background, amplitude_dbz=11.0)
    label = np.asarray(injected.metadata["label_mask"], dtype=bool)

    assert int(label.sum()) == 5
    assert float(injected.field("reflectivity")[label].mean()) == 11.0
    assert float(injected.field("cross_correlation_ratio")[label].mean()) < 0.7


def test_inject_bioscatter_event_adds_event_scale_truth() -> None:
    background = build_synthetic_volume(include_signal=False, T=6, A=48, R=64, seed=12)
    before = background.field("reflectivity").copy()

    injected = inject_bioscatter_event(
        background,
        morphology="localized_plume",
        amplitude_dbz=-5.0,
        start_azimuth_idx=20,
        start_range_idx=24,
        azimuth_width_bins=6,
        range_width_bins=7,
        duration_volumes=4,
        random_seed=22,
    )
    label = np.asarray(injected.metadata["label_mask"], dtype=bool)
    touched_times = np.where(label.reshape(label.shape[0], -1).any(axis=1))[0]

    assert int(label.sum()) > 4 * 30
    assert touched_times.tolist() == [0, 1, 2, 3]
    assert injected.metadata["injection"]["mode"] == "event"
    assert injected.metadata["injection"]["morphology"] == "localized_plume"
    assert float(injected.field("reflectivity")[label].mean()) > float(before[label].mean())
    assert float(injected.field("cross_correlation_ratio")[label].mean()) < float(
        background.field("cross_correlation_ratio")[label].mean()
    )


def test_inject_bioscatter_event_moment_modes_limit_modified_channels() -> None:
    background = build_synthetic_volume(include_signal=False, T=6, A=48, R=64, seed=17)
    kwargs = dict(
        morphology="localized_plume",
        amplitude_dbz=-4.0,
        start_azimuth_idx=18,
        start_range_idx=22,
        azimuth_width_bins=5,
        range_width_bins=6,
        duration_volumes=4,
        random_seed=4,
    )

    reflectivity_only = inject_bioscatter_event(background, moment_mode="reflectivity_only", **kwargs)
    reflectivity_velocity = inject_bioscatter_event(background, moment_mode="reflectivity_velocity", **kwargs)
    full = inject_bioscatter_event(background, moment_mode="full", **kwargs)
    label = np.asarray(full.metadata["label_mask"], dtype=bool)

    assert reflectivity_only.metadata["injection"]["moment_mode"] == "reflectivity_only"
    assert reflectivity_velocity.metadata["injection"]["moment_mode"] == "reflectivity_velocity"
    assert full.metadata["injection"]["moment_mode"] == "full"
    assert np.asarray(reflectivity_only.metadata["label_mask"], dtype=bool).sum() == label.sum()
    assert float(reflectivity_only.field("reflectivity")[label].mean()) > float(
        background.field("reflectivity")[label].mean()
    )
    assert np.allclose(reflectivity_only.field("radial_velocity"), background.field("radial_velocity"))
    assert np.allclose(
        reflectivity_only.field("cross_correlation_ratio"),
        background.field("cross_correlation_ratio"),
    )
    assert not np.allclose(reflectivity_velocity.field("radial_velocity")[label], background.field("radial_velocity")[label])
    assert np.allclose(
        reflectivity_velocity.field("cross_correlation_ratio"),
        background.field("cross_correlation_ratio"),
    )
    assert not np.allclose(full.field("cross_correlation_ratio")[label], background.field("cross_correlation_ratio")[label])


def test_evaluate_injection_methods_reports_all_methods() -> None:
    background = build_synthetic_volume(include_signal=False, T=6, A=8, R=14)
    injected = inject_bioscatter_path(background, amplitude_dbz=12.0)
    report = evaluate_injection_methods(injected, config=AeroTrackConfig())

    assert set(report["methods"]) == {"fixed_threshold", "naive_smoother", "aerotrack_temporal"}
    assert report["methods"]["aerotrack_temporal"]["pd_cell"] >= 0.0
    assert report["temporal_summary"]["posterior"]["event_tracks"]


def test_injection_benchmark_cli_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "report.json"
    cmd = [
        sys.executable,
        "-m",
        "scripts.run_aerotrack_injection_benchmark",
        "--config",
        "configs/aerotrack/default_v0.json",
        "--out-json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)

    assert Path(payload["out_json"]).exists()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert "aerotrack_temporal" in report["methods"]
