from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.rvfm_baseline_event_scores import run_baseline_event_scores
from src.aerotrack.ingest import build_synthetic_volume
from src.aerotrack.injection import inject_bioscatter_event
from src.aerotrack.models.rvfm import RVFMTensorConfig, save_npz_shard, tensorize_volume


def _write_model_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "input": {"data_channels": ["reflectivity_dbz"], "aux_channels": []},
                "patch": {"pT": 1, "pS": 1, "pA": 8, "pR": 8},
            }
        ),
        encoding="utf-8",
    )


def _write_shard(root: Path, *, case_id: str, case_class: str, split: str, seed: int, injected: bool = False) -> None:
    volume = build_synthetic_volume(T=4, A=16, R=16, include_signal=False, seed=seed)
    if injected:
        volume = inject_bioscatter_event(
            volume,
            morphology="localized_plume",
            amplitude_dbz=8.0,
            start_azimuth_idx=6,
            start_range_idx=6,
            azimuth_width_bins=3,
            range_width_bins=3,
            duration_volumes=4,
            random_seed=seed,
        )
    clip = tensorize_volume(
        volume,
        RVFMTensorConfig(target_time=4, target_azimuth=16, target_range=16),
        metadata={
            "case_id": case_id,
            "case_class": case_class,
            "radar_id": "KTLX",
            "split": split,
            "source_case_id": "source_h0" if injected else case_id,
        },
    )
    save_npz_shard(clip, root / case_id / "clip_000000.npz")


def test_baseline_event_scores_writes_closeout_compatible_artifacts(tmp_path: Path) -> None:
    model_config = tmp_path / "model.json"
    _write_model_config(model_config)
    shard_root = tmp_path / "shards"
    _write_shard(shard_root, case_id="train_h0", case_class="H0_CLEAR", split="train", seed=1)
    _write_shard(shard_root, case_id="validation_h0", case_class="H0_CLEAR", split="validation", seed=2)
    _write_shard(shard_root, case_id="test_h0", case_class="H0_CLEAR", split="test", seed=3)
    _write_shard(shard_root, case_id="test_h1", case_class="H1_SYNTH_INJECTED", split="test", seed=4, injected=True)

    config = tmp_path / "closeout.json"
    config.write_text(
        json.dumps(
            {
                "model_config": str(model_config),
                "shard_root": str(shard_root),
                "selected": {"target_fpr": 0.05},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "baselines"
    report = run_baseline_event_scores(config_path=config, out_dir=out_dir, target_fprs=(0.05,))

    assert Path(report["patch_scores"]).exists()
    assert Path(report["event_scores"]).exists()
    assert (out_dir / "baseline_summary.csv").exists()
    events = pd.read_csv(out_dir / "baseline_event_scores.csv")
    assert {"fixed_threshold_proxy", "naive_smoother_alpha065"} <= set(events["feature_set"].astype(str))
    assert {"event_threshold", "event_threshold_policy", "event_alert"} <= set(events.columns)
