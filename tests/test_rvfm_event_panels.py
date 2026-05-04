from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.rvfm_event_panels import run_event_panel_export, select_boundary_cases
from src.aerotrack.ingest import build_synthetic_volume
from src.aerotrack.models.rvfm import RVFMTensorConfig, save_npz_shard, tensorize_volume


pytest.importorskip("matplotlib")


def _write_clip(root: Path, *, case_id: str, case_class: str, split: str, seed: int, include_signal: bool) -> Path:
    volume = build_synthetic_volume(T=4, A=16, R=16, seed=seed, include_signal=include_signal)
    clip = tensorize_volume(
        volume,
        RVFMTensorConfig(target_time=4, target_azimuth=16, target_range=16),
        metadata={
            "case_id": case_id,
            "case_class": case_class,
            "radar_id": "KTLX",
            "split": split,
            "source_case_id": case_id.replace("inj_h1", "src_h0") if include_signal else case_id,
        },
    )
    return save_npz_shard(clip, root / case_id / "clip_000000.npz")


def _event_row(
    *,
    case_id: str,
    case_class: str,
    split: str,
    event_role: str,
    event_score: float,
    case_label: int,
) -> dict[str, object]:
    return {
        "feature_set": "raw_rvfm",
        "case_id": case_id,
        "case_class": case_class,
        "radar_id": "KTLX",
        "split": split,
        "source_case_id": case_id,
        "is_source_control": event_role == "synthetic_source_control",
        "event_role": event_role,
        "target_fpr": 0.05,
        "patch_threshold": 0.5,
        "event_scorer": "large_component_top3_mean",
        "event_score": event_score,
        "case_label": case_label,
        "num_patches": 32,
        "num_positive_patches": 4 if case_label else 0,
        "max_positive_score": 0.8 if case_label else "",
        "component_count": 1,
        "max_component_patches": 8,
        "max_component_time_patches": 2,
        "event_threshold": 0.9,
        "event_threshold_raw": 0.9,
        "event_threshold_policy": "finite_sample_conservative",
        "event_threshold_reason": "test",
        "event_threshold_validation_h0_max": 0.88,
        "event_threshold_positive_reference": 0.95,
        "event_alert": event_score > 0.9,
    }


def _patch_rows(*, case_id: str, case_class: str, split: str, role: str, path: Path, top_score: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    patch_index = 0
    for patch_t in range(2):
        for patch_azimuth in range(4):
            for patch_range in range(4):
                score = 0.1
                if patch_t == 1 and patch_azimuth == 2 and patch_range == 1:
                    score = top_score
                rows.append(
                    {
                        "feature_set": "raw_rvfm",
                        "path": str(path),
                        "clip_id": f"{case_id}_clip_000000",
                        "clip_index": 0,
                        "patch_index": patch_index,
                        "patch_t": patch_t,
                        "patch_sweep": 0,
                        "patch_azimuth": patch_azimuth,
                        "patch_range": patch_range,
                        "patch_grid_t": 2,
                        "patch_grid_sweep": 1,
                        "patch_grid_azimuth": 4,
                        "patch_grid_range": 4,
                        "case_id": case_id,
                        "case_class": case_class,
                        "radar_id": "KTLX",
                        "split": split,
                        "source_case_id": case_id,
                        "label": 1 if case_class == "H1_SYNTH_INJECTED" and patch_range == 1 else 0,
                        "is_source_control": role == "synthetic_source_control",
                        "event_role": role,
                        "score": score,
                    }
                )
                patch_index += 1
    return rows


def test_rvfm_event_panel_export_writes_review_artifacts(tmp_path: Path) -> None:
    shard_root = tmp_path / "shards"
    cases = [
        ("src_h0", "H0_CLEAR", "test", "synthetic_source_control", 0.85, 0, 101, False),
        ("ord_h0", "H0_CLEAR", "validation", "ordinary_h0", 0.89, 0, 102, False),
        ("inj_h1", "H1_SYNTH_INJECTED", "test", "synthetic_injection", 0.91, 1, 103, True),
    ]
    event_rows: list[dict[str, object]] = []
    patch_rows: list[dict[str, object]] = []
    for case_id, case_class, split, role, score, label, seed, include_signal in cases:
        shard = _write_clip(
            shard_root,
            case_id=case_id,
            case_class=case_class,
            split=split,
            seed=seed,
            include_signal=include_signal,
        )
        event_rows.append(
            _event_row(
                case_id=case_id,
                case_class=case_class,
                split=split,
                event_role=role,
                event_score=score,
                case_label=label,
            )
        )
        patch_rows.extend(_patch_rows(case_id=case_id, case_class=case_class, split=split, role=role, path=shard, top_score=score))

    event_csv = tmp_path / "event_scores.csv"
    patch_csv = tmp_path / "patch_scores.csv"
    pd.DataFrame(event_rows).to_csv(event_csv, index=False)
    pd.DataFrame(patch_rows).to_csv(patch_csv, index=False)

    selected = select_boundary_cases(
        event_csv,
        feature_set="raw_rvfm",
        scorer="large_component_top3_mean",
        target_fpr=0.05,
        max_per_bucket=1,
    )
    assert set(selected["selection_bucket"]) == {
        "source_control_high",
        "ordinary_h0_boundary",
        "injected_positive_near_gate",
    }

    out_dir = tmp_path / "event_panels"
    summary = run_event_panel_export(
        event_scores=event_csv,
        patch_scores=patch_csv,
        shard_root=shard_root,
        out_dir=out_dir,
        feature_set="raw_rvfm",
        scorer="large_component_top3_mean",
        target_fpr=0.05,
        max_per_bucket=1,
        chunksize=10,
    )

    assert summary["selected_cases"] == 3
    assert (out_dir / "boundary_cases.csv").exists()
    assert (out_dir / "event_panel_index.md").exists()
    panels = sorted((out_dir / "panels").glob("*.png"))
    assert len(panels) == 3
    assert all(panel.stat().st_size > 0 for panel in panels)
