from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.config import RVFMModelConfig, model_config_from_mapping
from src.aerotrack.models.rvfm.data import find_npz_shards
from src.aerotrack.models.rvfm.event_scoring import (
    PATCH_EVENT_SCORERS,
    apply_event_thresholds,
    patch_event_case_rows,
    source_delta_event_rows,
    split_summary,
    threshold_from_scores,
)
from src.aerotrack.models.rvfm.patch_embed import patchify_5d
from src.aerotrack.models.rvfm.tensorize import load_npz_shard, load_npz_shard_metadata
from src.aerotrack.schemas import AeroTrackConfig


NEGATIVE_CLASSES = frozenset({"H0_CLEAR", "H0_PRECIP", "H0_CLUTTER_AP"})


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def _channel_index(channels: Sequence[str], name: str) -> int:
    try:
        return tuple(channels).index(name)
    except ValueError as exc:
        raise ValueError(f"missing channel {name!r}; available={tuple(channels)}") from exc


def _fixed_threshold_proxy(clip: Any, config: AeroTrackConfig) -> np.ndarray:
    channels = tuple(str(v) for v in clip.data_channels)
    x = np.asarray(clip.x_data, dtype=np.float32)
    valid_mask = np.asarray(clip.valid_mask, dtype=bool)
    ref_idx = _channel_index(channels, "reflectivity_dbz")
    rho_idx = _channel_index(channels, "rhohv_logit")
    valid_idx = _channel_index(channels, "valid_mask")

    reflectivity = x[..., ref_idx] * 20.0 + 10.0
    rhohv = _sigmoid(x[..., rho_idx])
    valid = (x[..., valid_idx] > 0.5) & valid_mask[..., valid_idx] & valid_mask[..., ref_idx]

    lower = _sigmoid((reflectivity - float(config.min_reflectivity_dbz)) / 2.5)
    upper = _sigmoid((float(config.max_bio_reflectivity_dbz) - reflectivity) / 4.0)
    moderate_reflectivity = lower * upper
    non_weather_corr = 1.0 - _sigmoid((rhohv - float(config.weather_rhohv_threshold)) / 0.03)
    p_bio = np.clip(moderate_reflectivity * (0.55 + 0.45 * non_weather_corr), 0.0, 1.0)
    return np.where(valid, p_bio, 0.0).astype(np.float32)


def _naive_smoother(p_bio: np.ndarray, *, alpha: float) -> np.ndarray:
    p = np.asarray(p_bio, dtype=np.float32)
    if p.shape[0] == 0:
        return p.copy()
    out = np.zeros_like(p, dtype=np.float32)
    out[0] = p[0]
    for t in range(1, p.shape[0]):
        out[t] = float(alpha) * p[t] + (1.0 - float(alpha)) * out[t - 1]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _patch_grid_shape(x_data: np.ndarray, model_config: RVFMModelConfig) -> tuple[int, int, int, int]:
    x = np.asarray(x_data)
    if x.ndim != 5:
        raise ValueError(f"expected [T,S,A,R,C], got {x.shape}")
    if x.shape[0] < 2:
        raise ValueError("patch scoring requires at least two time steps")
    t_count, sweep_count, azimuth_count, range_count = (int(v) for v in x[:-1].shape[:4])
    pT, pS, pA, pR = model_config.patch.as_tuple()
    if t_count % pT or sweep_count % pS or azimuth_count % pA or range_count % pR:
        raise ValueError(
            "context shape must be divisible by patch size: "
            f"context={(t_count, sweep_count, azimuth_count, range_count)}, patch={(pT, pS, pA, pR)}"
        )
    return (t_count // pT, sweep_count // pS, azimuth_count // pA, range_count // pR)


def _patch_grid_coordinates(grid_shape: tuple[int, int, int, int]) -> list[dict[str, int]]:
    time_count, sweep_count, azimuth_count, range_count = (int(v) for v in grid_shape)
    coords: list[dict[str, int]] = []
    for patch_t in range(time_count):
        for patch_sweep in range(sweep_count):
            for patch_azimuth in range(azimuth_count):
                for patch_range in range(range_count):
                    coords.append(
                        {
                            "patch_t": patch_t,
                            "patch_sweep": patch_sweep,
                            "patch_azimuth": patch_azimuth,
                            "patch_range": patch_range,
                            "patch_grid_t": time_count,
                            "patch_grid_sweep": sweep_count,
                            "patch_grid_azimuth": azimuth_count,
                            "patch_grid_range": range_count,
                        }
                    )
    return coords


def _patch_scores_from_probability(p_bio: np.ndarray, model_config: RVFMModelConfig) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(p_bio[:-1], dtype=np.float32)[None, ..., None])
    patches = patchify_5d(tensor, model_config.patch).patches[0]
    return patches.reshape(patches.shape[0], -1).amax(dim=1).numpy().astype(np.float32)


def _patch_labels_from_truth(truth_mask: np.ndarray, model_config: RVFMModelConfig) -> np.ndarray:
    truth = torch.from_numpy(np.asarray(truth_mask[:-1], dtype=np.float32)[None, ..., None])
    patches = patchify_5d(truth, model_config.patch).patches[0]
    return (patches.reshape(patches.shape[0], -1).amax(dim=1).numpy() > 0).astype(np.int32)


def _source_case_ids(shards: Sequence[Path]) -> set[str]:
    source_ids: set[str] = set()
    for shard in shards:
        meta = load_npz_shard_metadata(shard)
        if str(meta.get("case_class", "")) != "H1_SYNTH_INJECTED":
            continue
        case_id = str(meta.get("case_id", Path(shard).parent.name))
        source_id = str(meta.get("source_case_id", meta.get("derived_from_case_id", "")))
        if source_id and source_id != case_id:
            source_ids.add(source_id)
    return source_ids


def _patch_rows_for_method(
    *,
    shard_root: Path,
    model_config: RVFMModelConfig,
    method: str,
    aerotrack_config: AeroTrackConfig,
) -> list[dict[str, Any]]:
    shards = find_npz_shards(shard_root)
    if not shards:
        raise ValueError(f"no RVFM shards found under {shard_root}")
    synthetic_source_case_ids = _source_case_ids(shards)
    rows: list[dict[str, Any]] = []
    for shard in shards:
        clip = load_npz_shard(shard)
        case_class = str(clip.metadata.get("case_class", "unknown"))
        is_h0 = case_class in NEGATIVE_CLASSES
        is_injected = case_class == "H1_SYNTH_INJECTED"
        if not is_h0 and not is_injected:
            continue
        if is_injected and clip.truth_mask is None:
            continue
        case_id = str(clip.metadata.get("case_id", Path(shard).parent.name))
        source_case_id = str(clip.metadata.get("source_case_id", clip.metadata.get("derived_from_case_id", case_id)))
        is_source_control = bool(is_h0 and case_id in synthetic_source_case_ids)
        event_role = (
            "synthetic_source_control"
            if is_source_control
            else ("synthetic_injection" if is_injected else ("ordinary_h0" if is_h0 else "other"))
        )
        fixed = _fixed_threshold_proxy(clip, aerotrack_config)
        if method == "fixed_threshold_proxy":
            p_bio = fixed
        elif method == "naive_smoother_alpha065":
            p_bio = _naive_smoother(fixed, alpha=float(aerotrack_config.smoothing_alpha))
        else:
            raise ValueError(f"unknown baseline method: {method}")
        patch_scores = _patch_scores_from_probability(p_bio, model_config)
        if is_h0:
            labels = np.zeros((patch_scores.shape[0],), dtype=np.int32)
        else:
            labels = _patch_labels_from_truth(np.asarray(clip.truth_mask, dtype=bool), model_config)
        grid_shape = _patch_grid_shape(clip.x_data, model_config)
        coords = _patch_grid_coordinates(grid_shape)
        if len(coords) != int(patch_scores.shape[0]) or labels.shape[0] != patch_scores.shape[0]:
            raise ValueError(f"patch shape mismatch for {shard}")
        clip_id = str(clip.metadata.get("clip_id", Path(shard).stem))
        clip_index = int(clip.metadata.get("clip_index", 0) or 0)
        for patch_idx, score in enumerate(patch_scores.tolist()):
            rows.append(
                {
                    "feature_set": method,
                    "path": str(shard),
                    "clip_id": clip_id,
                    "clip_index": clip_index,
                    "patch_index": int(patch_idx),
                    **coords[patch_idx],
                    "case_id": case_id,
                    "case_class": case_class,
                    "radar_id": str(clip.metadata.get("radar_id", clip.metadata.get("site_id", "UNKNOWN"))),
                    "split": str(clip.metadata.get("split", "unknown")),
                    "source_case_id": source_case_id,
                    "label": int(labels[patch_idx]),
                    "is_source_control": bool(is_source_control),
                    "event_role": event_role,
                    "score": float(score),
                }
            )
    if not rows:
        raise ValueError("no baseline patch rows were produced")
    return rows


def _write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    frame.to_csv(path, index=False)


def _summarize_methods(event_rows: Sequence[Mapping[str, Any]], *, target_fpr: float, scorer: str) -> list[dict[str, Any]]:
    methods = sorted({str(row["feature_set"]) for row in event_rows})
    out: list[dict[str, Any]] = []
    for method in methods:
        rows = [row for row in event_rows if str(row["feature_set"]) == method]
        summary = split_summary(rows, scorer=scorer, target_fpr=float(target_fpr))
        summary["feature_set"] = method
        matching = [
            row
            for row in rows
            if str(row["event_scorer"]) == scorer and float(row["target_fpr"]) == float(target_fpr)
        ]
        if matching:
            summary["event_threshold"] = float(matching[0].get("event_threshold", 0.0))
            summary["event_threshold_policy"] = str(matching[0].get("event_threshold_policy", ""))
            summary["event_threshold_reason"] = str(matching[0].get("event_threshold_reason", ""))
        out.append(summary)
    return out


def run_baseline_event_scores(
    *,
    config_path: Path,
    out_dir: Path,
    target_fprs: Sequence[float] | None = None,
    methods: Sequence[str] = ("fixed_threshold_proxy", "naive_smoother_alpha065"),
    selected_scorer: str = "large_component_mass_top3",
) -> dict[str, Any]:
    start = time.perf_counter()
    closeout_config = _load_json(config_path)
    model_config = model_config_from_mapping(_load_json(ROOT / str(closeout_config["model_config"])))
    shard_root = ROOT / str(closeout_config["shard_root"])
    aerotrack_config = AeroTrackConfig()
    targets = tuple(float(v) for v in (target_fprs or (0.01, 0.05, 0.10)))
    out_dir.mkdir(parents=True, exist_ok=True)

    all_patch_rows: list[dict[str, Any]] = []
    all_event_rows: list[dict[str, Any]] = []
    threshold_details: dict[str, Any] = {}
    for method in methods:
        patch_rows = _patch_rows_for_method(
            shard_root=shard_root,
            model_config=model_config,
            method=str(method),
            aerotrack_config=aerotrack_config,
        )
        train_h0_scores = [
            float(row["score"])
            for row in patch_rows
            if str(row["split"]) == "train" and int(row["label"]) == 0
        ]
        patch_thresholds = {str(float(target)): threshold_from_scores(train_h0_scores, float(target)) for target in targets}
        event_rows = source_delta_event_rows(patch_event_case_rows(patch_rows, patch_thresholds=patch_thresholds))
        details = apply_event_thresholds(event_rows)
        threshold_details[str(method)] = details
        all_patch_rows.extend(patch_rows)
        all_event_rows.extend(event_rows)

    _write_csv(all_patch_rows, out_dir / "baseline_patch_scores.csv")
    _write_csv(all_event_rows, out_dir / "baseline_event_scores.csv")
    summaries = _summarize_methods(
        all_event_rows,
        target_fpr=float(closeout_config["selected"]["target_fpr"]),
        scorer=selected_scorer,
    )
    _write_csv(summaries, out_dir / "baseline_summary.csv")
    report = {
        "config_path": str(config_path),
        "shard_root": _display_path(shard_root),
        "methods": list(methods),
        "target_fprs": list(targets),
        "selected_scorer": selected_scorer,
        "summary": summaries,
        "threshold_details": threshold_details,
        "patch_scores": _display_path(out_dir / "baseline_patch_scores.csv"),
        "event_scores": _display_path(out_dir / "baseline_event_scores.csv"),
        "runtime_seconds": float(time.perf_counter() - start),
    }
    (out_dir / "baseline_report.json").write_text(json.dumps(_json_safe(report), indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run tensor-shard fixed-threshold and naive-smoother event baselines.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-fprs", default="0.01,0.05,0.10")
    parser.add_argument("--methods", default="fixed_threshold_proxy,naive_smoother_alpha065")
    parser.add_argument("--selected-scorer", default="large_component_mass_top3")
    args = parser.parse_args(argv)

    target_fprs = tuple(float(part.strip()) for part in str(args.target_fprs).split(",") if part.strip())
    methods = tuple(part.strip() for part in str(args.methods).split(",") if part.strip())
    report = run_baseline_event_scores(
        config_path=args.config,
        out_dir=args.out_dir,
        target_fprs=target_fprs,
        methods=methods,
        selected_scorer=str(args.selected_scorer),
    )
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
