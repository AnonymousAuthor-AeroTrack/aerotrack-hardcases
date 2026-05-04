from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rvfm_baseline_event_scores import (
    NEGATIVE_CLASSES,
    _display_path,
    _json_safe,
    _load_json,
    _naive_smoother,
    _patch_grid_coordinates,
    _patch_labels_from_truth,
    _patch_scores_from_probability,
    _source_case_ids,
    _summarize_methods,
)
from src.aerotrack.ingest import read_moment_sequence
from src.aerotrack.injection import inject_bioscatter_event
from src.aerotrack.models.rvfm.config import RVFMModelConfig, model_config_from_mapping
from src.aerotrack.models.rvfm.data import find_npz_shards
from src.aerotrack.models.rvfm.event_scoring import (
    apply_event_thresholds,
    patch_event_case_rows,
    source_delta_event_rows,
    threshold_from_scores,
)
from src.aerotrack.models.rvfm.tensorize import load_npz_shard_metadata
from src.aerotrack.schemas import AeroTrackConfig, RadarMomentVolume


METHODS = ("level2_fixed_threshold", "level2_naive_smoother_alpha065")
RADAR_FILE_RE = re.compile(r"(?P<radar>[A-Z0-9]{4})(?P<date>\d{8})_(?P<time>\d{6})")
INJECTION_KWARGS = {
    "morphology",
    "amplitude_dbz",
    "start_azimuth_idx",
    "start_range_idx",
    "delta_azimuth_per_t",
    "delta_range_per_t",
    "azimuth_width_bins",
    "range_width_bins",
    "duration_volumes",
    "start_time_index",
    "velocity_mps",
    "spectrum_width",
    "rhohv",
    "differential_reflectivity",
    "moment_mode",
    "random_seed",
}


def _model_input_shape(raw_config: Mapping[str, Any]) -> tuple[int, int, int, int]:
    input_cfg = raw_config.get("input", {})
    if not isinstance(input_cfg, Mapping):
        input_cfg = {}
    return (
        int(input_cfg.get("T", 6)),
        int(input_cfg.get("S", 1)),
        int(input_cfg.get("A", 128)),
        int(input_cfg.get("R", 128)),
    )


def _crop_pad_t_ar(values: np.ndarray, *, target: tuple[int, int, int], fill_value: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"expected [T,A,R] values, got {arr.shape}")
    t_count, az_count, range_count = (int(v) for v in target)
    out = np.full((t_count, az_count, range_count), float(fill_value), dtype=np.float32)
    src = arr[:t_count, :az_count, :range_count]
    out[: src.shape[0], : src.shape[1], : src.shape[2]] = src
    return out


def _field(volume: RadarMomentVolume, *names: str, default: float) -> np.ndarray:
    lower = {str(key).lower(): str(key) for key in volume.fields.keys()}
    for name in names:
        key = lower.get(str(name).lower())
        if key is not None:
            return np.asarray(volume.fields[key], dtype=np.float32)
    return np.full(volume.shape, float(default), dtype=np.float32)


def _moment_fixed_threshold_probability(volume: RadarMomentVolume, config: AeroTrackConfig) -> np.ndarray:
    reflectivity = _field(volume, "reflectivity", "reflectivity_dbz", default=-30.0)
    rhohv = _field(volume, "cross_correlation_ratio", "rhohv", "rho_hv", default=0.75)
    valid = np.asarray(volume.valid(), dtype=bool) & np.isfinite(reflectivity)
    z = np.nan_to_num(reflectivity, nan=-30.0, posinf=80.0, neginf=-30.0)
    rho = np.clip(np.nan_to_num(rhohv, nan=0.75, posinf=1.0, neginf=0.0), 0.0, 1.0)
    lower = 1.0 / (1.0 + np.exp(-np.clip((z - float(config.min_reflectivity_dbz)) / 2.5, -40.0, 40.0)))
    upper = 1.0 / (
        1.0 + np.exp(-np.clip((float(config.max_bio_reflectivity_dbz) - z) / 4.0, -40.0, 40.0))
    )
    non_weather = 1.0 - 1.0 / (
        1.0 + np.exp(-np.clip((rho - float(config.weather_rhohv_threshold)) / 0.03, -40.0, 40.0))
    )
    p_bio = np.clip(lower * upper * (0.55 + 0.45 * non_weather), 0.0, 1.0)
    return np.where(valid, p_bio, 0.0).astype(np.float32)


def _load_level2_volume(meta: Mapping[str, Any], *, engine: str) -> RadarMomentVolume:
    paths = [ROOT / str(path) for path in (meta.get("local_paths") or [])]
    if not paths:
        raise ValueError(f"case {meta.get('case_id')} has no local_paths")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"case {meta.get('case_id')} missing cached Level-II files: {missing[:3]}")
    return read_moment_sequence(paths, site_id=str(meta.get("radar_id", meta.get("site_id", "UNKNOWN"))), engine=engine)


def _path_sort_key(path: str | Path) -> tuple[str, str]:
    text = str(path)
    match = RADAR_FILE_RE.search(Path(text).name)
    if match:
        return (f"{match.group('date')}{match.group('time')}", text)
    return (text, text)


def _volume_from_paths(paths: Sequence[Path], *, site_id: str, engine: str) -> RadarMomentVolume:
    if not paths:
        raise ValueError("cannot read Level-II volume from empty path list")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing cached Level-II files: {missing[:3]}")
    return read_moment_sequence(paths, site_id=site_id, engine=engine)


def _slice_optional_time_array(values: Any, start: int, stop: int, *, total_time: int) -> Any:
    if values is None:
        return None
    arr = np.asarray(values)
    if arr.shape == (total_time,) or (arr.ndim >= 1 and arr.shape[0] == total_time):
        return arr[start:stop].copy()
    return arr.copy()


def _slice_volume(volume: RadarMomentVolume, *, start: int, count: int) -> RadarMomentVolume:
    stop = min(int(start) + int(count), int(volume.shape[0]))
    if start < 0 or start >= volume.shape[0] or stop <= start:
        raise ValueError(f"invalid slice start={start}, count={count}, shape={volume.shape}")
    fields = {str(key): np.asarray(value)[start:stop].copy() for key, value in volume.fields.items()}
    valid_mask = None if volume.valid_mask is None else np.asarray(volume.valid_mask, dtype=bool)[start:stop].copy()
    metadata = dict(volume.metadata)
    metadata["level2_cache_slice"] = {"start": int(start), "stop": int(stop), "count": int(stop - start)}
    return RadarMomentVolume(
        time_utc=tuple(volume.time_utc[start:stop]),
        site_id=volume.site_id,
        fields=fields,
        range_m=np.asarray(volume.range_m).copy(),
        azimuth_deg=_slice_optional_time_array(volume.azimuth_deg, start, stop, total_time=volume.shape[0]),
        elevation_deg=_slice_optional_time_array(volume.elevation_deg, start, stop, total_time=volume.shape[0]),
        beam_height_m=_slice_optional_time_array(volume.beam_height_m, start, stop, total_time=volume.shape[0]),
        valid_mask=valid_mask,
        metadata=metadata,
    )


def _source_key(meta: Mapping[str, Any]) -> str:
    case_id = str(meta.get("case_id", ""))
    source = str(meta.get("source_case_id", meta.get("derived_from_case_id", case_id)) or case_id)
    return source or case_id


def _case_local_paths(meta: Mapping[str, Any]) -> list[Path]:
    return [ROOT / str(path) for path in (meta.get("local_paths") or [])]


def _cache_path_map(shards: Sequence[Path]) -> dict[str, list[Path]]:
    paths_by_key: dict[str, dict[str, Path]] = {}
    for shard in shards:
        meta = load_npz_shard_metadata(shard)
        case_class = str(meta.get("case_class", "unknown"))
        if case_class not in NEGATIVE_CLASSES and case_class != "H1_SYNTH_INJECTED":
            continue
        key = _source_key(meta)
        paths_by_key.setdefault(key, {})
        for path in _case_local_paths(meta):
            paths_by_key[key][str(path)] = path
    return {
        key: sorted(paths.values(), key=_path_sort_key)
        for key, paths in paths_by_key.items()
    }


def _apply_stressor_if_needed(volume: RadarMomentVolume, meta: Mapping[str, Any]) -> RadarMomentVolume:
    if str(meta.get("case_class")) != "H1_SYNTH_INJECTED":
        return volume
    params = meta.get("stressor_parameters", {})
    if not isinstance(params, Mapping):
        params = {}
    kwargs = {str(key): value for key, value in params.items() if str(key) in INJECTION_KWARGS}
    return inject_bioscatter_event(volume, **kwargs)


def _probability_for_method(
    *,
    volume: RadarMomentVolume,
    method: str,
    config: AeroTrackConfig,
    target_t: int,
    target_a: int,
    target_r: int,
) -> np.ndarray:
    fixed = _moment_fixed_threshold_probability(volume, config)
    if method == "level2_fixed_threshold":
        p_bio = fixed
    elif method == "level2_naive_smoother_alpha065":
        p_bio = _naive_smoother(fixed, alpha=float(config.smoothing_alpha))
    else:
        raise ValueError(f"unknown Level-II baseline method: {method}")
    cropped = _crop_pad_t_ar(p_bio, target=(target_t, target_a, target_r), fill_value=0.0)
    return cropped.reshape(target_t, 1, target_a, target_r).astype(np.float32)


def _truth_for_volume(
    volume: RadarMomentVolume,
    *,
    target_t: int,
    target_a: int,
    target_r: int,
) -> np.ndarray:
    label = volume.metadata.get("label_mask") if isinstance(volume.metadata, Mapping) else None
    if label is None:
        return np.zeros((target_t, 1, target_a, target_r), dtype=bool)
    truth = _crop_pad_t_ar(np.asarray(label, dtype=np.float32), target=(target_t, target_a, target_r), fill_value=0.0)
    return truth.reshape(target_t, 1, target_a, target_r).astype(bool)


def _patch_grid_shape_for_probability(p_bio: np.ndarray, model_config: RVFMModelConfig) -> tuple[int, int, int, int]:
    x = np.asarray(p_bio[:-1])
    pT, pS, pA, pR = model_config.patch.as_tuple()
    if x.shape[0] % pT or x.shape[1] % pS or x.shape[2] % pA or x.shape[3] % pR:
        raise ValueError(f"probability shape {x.shape} not divisible by patch {(pT, pS, pA, pR)}")
    return (x.shape[0] // pT, x.shape[1] // pS, x.shape[2] // pA, x.shape[3] // pR)


def _patch_rows_for_method(
    *,
    shards: Sequence[Path],
    synthetic_source_case_ids: set[str],
    model_config: RVFMModelConfig,
    model_input_shape: tuple[int, int, int, int],
    method: str,
    aerotrack_config: AeroTrackConfig,
    engine: str,
    max_cases: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_t, target_s, target_a, target_r = model_input_shape
    if target_s != 1:
        raise ValueError(f"Level-II moment baseline currently supports S=1, got {target_s}")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    processed = 0
    for shard in shards:
        meta = load_npz_shard_metadata(shard)
        case_class = str(meta.get("case_class", "unknown"))
        is_h0 = case_class in NEGATIVE_CLASSES
        is_injected = case_class == "H1_SYNTH_INJECTED"
        if not is_h0 and not is_injected:
            continue
        if max_cases is not None and processed >= int(max_cases):
            break
        case_id = str(meta.get("case_id", Path(shard).parent.name))
        source_case_id = str(meta.get("source_case_id", meta.get("derived_from_case_id", case_id)))
        try:
            volume = _apply_stressor_if_needed(_load_level2_volume(meta, engine=engine), meta)
            p_bio = _probability_for_method(
                volume=volume,
                method=method,
                config=aerotrack_config,
                target_t=target_t,
                target_a=target_a,
                target_r=target_r,
            )
            patch_scores = _patch_scores_from_probability(p_bio, model_config)
            truth_mask = _truth_for_volume(volume, target_t=target_t, target_a=target_a, target_r=target_r)
            labels = (
                np.zeros((patch_scores.shape[0],), dtype=np.int32)
                if is_h0
                else _patch_labels_from_truth(truth_mask, model_config)
            )
            grid_shape = _patch_grid_shape_for_probability(p_bio, model_config)
            coords = _patch_grid_coordinates(grid_shape)
            if len(coords) != int(patch_scores.shape[0]) or labels.shape[0] != patch_scores.shape[0]:
                raise ValueError(f"patch shape mismatch for {case_id}")
            is_source_control = bool(is_h0 and case_id in synthetic_source_case_ids)
            event_role = (
                "synthetic_source_control"
                if is_source_control
                else ("synthetic_injection" if is_injected else ("ordinary_h0" if is_h0 else "other"))
            )
            for patch_idx, score in enumerate(patch_scores.tolist()):
                rows.append(
                    {
                        "feature_set": method,
                        "path": str(shard),
                        "clip_id": str(meta.get("clip_id", Path(shard).stem)),
                        "clip_index": int(meta.get("clip_index", 0) or 0),
                        "patch_index": int(patch_idx),
                        **coords[patch_idx],
                        "case_id": case_id,
                        "case_class": case_class,
                        "radar_id": str(meta.get("radar_id", meta.get("site_id", "UNKNOWN"))),
                        "split": str(meta.get("split", "unknown")),
                        "source_case_id": source_case_id,
                        "label": int(labels[patch_idx]),
                        "is_source_control": bool(is_source_control),
                        "event_role": event_role,
                        "score": float(score),
                        "reader": str(volume.metadata.get("reader", "unknown")) if isinstance(volume.metadata, Mapping) else "unknown",
                    }
                )
            processed += 1
        except Exception as exc:  # noqa: BLE001 - report per-case failures instead of losing the whole audit.
            failures.append({"case_id": case_id, "path": str(shard), "method": method, "error": repr(exc)})
    return rows, failures


def _patch_rows_for_methods(
    *,
    shards: Sequence[Path],
    synthetic_source_case_ids: set[str],
    model_config: RVFMModelConfig,
    model_input_shape: tuple[int, int, int, int],
    methods: Sequence[str],
    aerotrack_config: AeroTrackConfig,
    engine: str,
    allowed_case_ids: set[str] | None = None,
    volume_cache_size: int = 2,
    case_offset: int = 0,
    max_cases: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_t, target_s, target_a, target_r = model_input_shape
    if target_s != 1:
        raise ValueError(f"Level-II moment baseline currently supports S=1, got {target_s}")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    processed = 0
    eligible_seen = 0
    cache_paths = _cache_path_map(shards)
    volume_cache: OrderedDict[str, RadarMomentVolume] = OrderedDict()
    for shard in shards:
        meta = load_npz_shard_metadata(shard)
        case_class = str(meta.get("case_class", "unknown"))
        case_id = str(meta.get("case_id", Path(shard).parent.name))
        if allowed_case_ids is not None and case_id not in allowed_case_ids:
            continue
        is_h0 = case_class in NEGATIVE_CLASSES
        is_injected = case_class == "H1_SYNTH_INJECTED"
        if not is_h0 and not is_injected:
            continue
        if eligible_seen < int(case_offset):
            eligible_seen += 1
            continue
        eligible_seen += 1
        if max_cases is not None and processed >= int(max_cases):
            break

        source_case_id = str(meta.get("source_case_id", meta.get("derived_from_case_id", case_id)))
        try:
            cache_key = _source_key(meta)
            local_paths = _case_local_paths(meta)
            has_duplicate_local_paths = len({str(path) for path in local_paths}) != len(local_paths)
            if has_duplicate_local_paths:
                volume = _load_level2_volume(meta, engine=engine)
            else:
                if cache_key not in volume_cache:
                    while len(volume_cache) >= max(1, int(volume_cache_size)):
                        volume_cache.popitem(last=False)
                    volume_cache[cache_key] = _volume_from_paths(
                        cache_paths.get(cache_key, local_paths),
                        site_id=str(meta.get("radar_id", meta.get("site_id", "UNKNOWN"))),
                        engine=engine,
                    )
                else:
                    volume_cache.move_to_end(cache_key)
                full_volume = volume_cache[cache_key]
                positions = {str(path): idx for idx, path in enumerate(cache_paths.get(cache_key, local_paths))}
                first_path = str(local_paths[0]) if local_paths else ""
                if first_path not in positions:
                    volume = _load_level2_volume(meta, engine=engine)
                else:
                    volume = _slice_volume(full_volume, start=int(positions[first_path]), count=len(local_paths))
            volume = _apply_stressor_if_needed(volume, meta)
            truth_mask = _truth_for_volume(volume, target_t=target_t, target_a=target_a, target_r=target_r)
            is_source_control = bool(is_h0 and case_id in synthetic_source_case_ids)
            event_role = (
                "synthetic_source_control"
                if is_source_control
                else ("synthetic_injection" if is_injected else ("ordinary_h0" if is_h0 else "other"))
            )
            reader = str(volume.metadata.get("reader", "unknown")) if isinstance(volume.metadata, Mapping) else "unknown"
            for method in methods:
                p_bio = _probability_for_method(
                    volume=volume,
                    method=str(method),
                    config=aerotrack_config,
                    target_t=target_t,
                    target_a=target_a,
                    target_r=target_r,
                )
                patch_scores = _patch_scores_from_probability(p_bio, model_config)
                labels = (
                    np.zeros((patch_scores.shape[0],), dtype=np.int32)
                    if is_h0
                    else _patch_labels_from_truth(truth_mask, model_config)
                )
                grid_shape = _patch_grid_shape_for_probability(p_bio, model_config)
                coords = _patch_grid_coordinates(grid_shape)
                if len(coords) != int(patch_scores.shape[0]) or labels.shape[0] != patch_scores.shape[0]:
                    raise ValueError(f"patch shape mismatch for {case_id}")
                for patch_idx, score in enumerate(patch_scores.tolist()):
                    rows.append(
                        {
                            "feature_set": str(method),
                            "path": str(shard),
                            "clip_id": str(meta.get("clip_id", Path(shard).stem)),
                            "clip_index": int(meta.get("clip_index", 0) or 0),
                            "patch_index": int(patch_idx),
                            **coords[patch_idx],
                            "case_id": case_id,
                            "case_class": case_class,
                            "radar_id": str(meta.get("radar_id", meta.get("site_id", "UNKNOWN"))),
                            "split": str(meta.get("split", "unknown")),
                            "source_case_id": source_case_id,
                            "label": int(labels[patch_idx]),
                            "is_source_control": bool(is_source_control),
                            "event_role": event_role,
                            "score": float(score),
                            "reader": reader,
                        }
                    )
            processed += 1
        except Exception as exc:  # noqa: BLE001 - report per-case failures instead of losing the whole audit.
            failures.append({"case_id": case_id, "path": str(shard), "methods": ",".join(methods), "error": repr(exc)})
    return rows, failures


def _write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(path, index=False)


def run_level2_event_baselines(
    *,
    config_path: Path,
    out_dir: Path,
    target_fprs: Sequence[float] | None = None,
    methods: Sequence[str] = METHODS,
    selected_scorer: str = "large_component_mass_top3",
    engine: str = "auto",
    manifest_jsonl: Path | None = None,
    volume_cache_size: int = 2,
    case_offset: int = 0,
    max_cases: int | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    closeout_config = _load_json(config_path)
    raw_model_config = _load_json(ROOT / str(closeout_config["model_config"]))
    model_config = model_config_from_mapping(raw_model_config)
    model_input_shape = _model_input_shape(raw_model_config)
    shard_root = ROOT / str(closeout_config["shard_root"])
    shards = find_npz_shards(shard_root)
    allowed_case_ids: set[str] | None = None
    if manifest_jsonl is not None:
        allowed_case_ids = {
            str(json.loads(line)["case_id"])
            for line in manifest_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    synthetic_source_case_ids = _source_case_ids(shards)
    aerotrack_config = AeroTrackConfig()
    targets = tuple(float(v) for v in (target_fprs or (0.01, 0.05, 0.10)))
    out_dir.mkdir(parents=True, exist_ok=True)

    all_patch_rows: list[dict[str, Any]] = []
    all_event_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    threshold_details: dict[str, Any] = {}
    all_patch_rows, failures = _patch_rows_for_methods(
        shards=shards,
        synthetic_source_case_ids=synthetic_source_case_ids,
        model_config=model_config,
        model_input_shape=model_input_shape,
        methods=methods,
        aerotrack_config=aerotrack_config,
        engine=engine,
        allowed_case_ids=allowed_case_ids,
        volume_cache_size=volume_cache_size,
        case_offset=case_offset,
        max_cases=max_cases,
    )
    for method in methods:
        patch_rows = [row for row in all_patch_rows if str(row["feature_set"]) == str(method)]
        if not patch_rows:
            continue
        train_h0_scores = [
            float(row["score"])
            for row in patch_rows
            if str(row["split"]) == "train" and int(row["label"]) == 0
        ]
        patch_thresholds = {str(float(target)): threshold_from_scores(train_h0_scores, float(target)) for target in targets}
        event_rows = source_delta_event_rows(patch_event_case_rows(patch_rows, patch_thresholds=patch_thresholds))
        threshold_details[str(method)] = apply_event_thresholds(event_rows)
        all_event_rows.extend(event_rows)

    if not all_event_rows:
        raise ValueError(f"no Level-II baseline event rows were produced; failures={failures[:3]}")
    _write_csv(all_patch_rows, out_dir / "level2_patch_scores.csv")
    _write_csv(all_event_rows, out_dir / "level2_event_scores.csv")
    if failures:
        _write_csv(failures, out_dir / "level2_failures.csv")
    summaries = _summarize_methods(
        all_event_rows,
        target_fpr=float(closeout_config["selected"]["target_fpr"]),
        scorer=selected_scorer,
    )
    _write_csv(summaries, out_dir / "level2_summary.csv")
    report = {
        "config_path": str(config_path),
        "shard_root": _display_path(shard_root),
        "methods": list(methods),
        "target_fprs": list(targets),
        "selected_scorer": selected_scorer,
        "engine": str(engine),
        "manifest_jsonl": _display_path(manifest_jsonl) if manifest_jsonl is not None else None,
        "allowed_case_count": len(allowed_case_ids) if allowed_case_ids is not None else None,
        "volume_cache_size": int(volume_cache_size),
        "case_offset": int(case_offset),
        "max_cases": max_cases,
        "processed_patch_rows": int(len(all_patch_rows)),
        "processed_event_rows": int(len(all_event_rows)),
        "failure_count": int(len(failures)),
        "summary": summaries,
        "threshold_details": threshold_details,
        "patch_scores": _display_path(out_dir / "level2_patch_scores.csv"),
        "event_scores": _display_path(out_dir / "level2_event_scores.csv"),
        "failures": _display_path(out_dir / "level2_failures.csv") if failures else None,
        "runtime_seconds": float(time.perf_counter() - start),
    }
    (out_dir / "level2_report.json").write_text(json.dumps(_json_safe(report), indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run direct Level-II fixed-threshold and naive-smoother event baselines.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-fprs", default="0.01,0.05,0.10")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--selected-scorer", default="large_component_mass_top3")
    parser.add_argument("--engine", default="auto", choices=("auto", "xradar", "pyart"))
    parser.add_argument("--manifest-jsonl", type=Path, default=None)
    parser.add_argument("--volume-cache-size", type=int, default=2)
    parser.add_argument("--case-offset", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args(argv)

    target_fprs = tuple(float(part.strip()) for part in str(args.target_fprs).split(",") if part.strip())
    methods = tuple(part.strip() for part in str(args.methods).split(",") if part.strip())
    report = run_level2_event_baselines(
        config_path=args.config,
        out_dir=args.out_dir,
        target_fprs=target_fprs,
        methods=methods,
        selected_scorer=str(args.selected_scorer),
        engine=str(args.engine),
        manifest_jsonl=args.manifest_jsonl,
        volume_cache_size=max(1, int(args.volume_cache_size)),
        case_offset=max(0, int(args.case_offset)),
        max_cases=args.max_cases,
    )
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
