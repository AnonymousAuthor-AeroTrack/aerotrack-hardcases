from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import io
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.ingest import read_moment_sequence
from src.aerotrack.schemas import RadarMomentVolume
from src.aerotrack.stressors import apply_stressor
from src.aerotrack.models.rvfm import RVFMTensorConfig, load_npz_shard, save_npz_shard, tensorize_volume


def _load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    rows = payload.get("cases", payload if isinstance(payload, list) else [])
    return [dict(row) for row in rows]


def _path_is_usable(path: Path, *, skip_mdm: bool, min_file_size_bytes: int = 0) -> bool:
    if skip_mdm and path.name.endswith("_MDM"):
        return False
    if path.name.endswith(".part"):
        return False
    if not path.exists() or not path.is_file():
        return False
    if (
        int(min_file_size_bytes) > 0
        and path.suffix.lower() != ".npz"
        and path.stat().st_size < int(min_file_size_bytes)
    ):
        return False
    return True


def _sibling_candidates(paths: list[Path], *, radar_id: str, skip_mdm: bool, min_file_size_bytes: int) -> list[Path]:
    out: dict[str, Path] = {}
    radar_prefix = str(radar_id).upper()
    for path in paths:
        parent = path.parent
        if not parent.exists():
            continue
        if path.suffix.lower() == ".npz":
            candidates = sorted(parent.glob("*.npz"))
        else:
            candidates = sorted(
                candidate
                for candidate in parent.iterdir()
                if candidate.is_file() and candidate.name.upper().startswith(radar_prefix)
            )
        for candidate in candidates:
            if _path_is_usable(candidate, skip_mdm=skip_mdm, min_file_size_bytes=min_file_size_bytes):
                out[str(candidate)] = candidate
    return [out[key] for key in sorted(out)]


def _local_paths(
    row: Mapping[str, Any],
    *,
    skip_mdm: bool,
    min_file_size_bytes: int = 0,
    expand_sibling_files: bool = True,
) -> list[Path]:
    radar_id = str(row.get("radar_id", row.get("site_id", "")))
    paths = []
    for value in row.get("local_paths", ()):
        path = Path(str(value))
        if _path_is_usable(path, skip_mdm=skip_mdm, min_file_size_bytes=min_file_size_bytes):
            paths.append(path)
    if expand_sibling_files and paths:
        expanded = _sibling_candidates(
            paths,
            radar_id=radar_id,
            skip_mdm=skip_mdm,
            min_file_size_bytes=min_file_size_bytes,
        )
        if len(expanded) > len(paths):
            return expanded
    return sorted(dict.fromkeys(paths))


def _tensor_config(args: argparse.Namespace) -> RVFMTensorConfig:
    return RVFMTensorConfig(
        target_time=args.target_time,
        target_azimuth=args.target_azimuth,
        target_range=args.target_range,
    )


def _pad_time_repeat_last(volume: RadarMomentVolume, target_time: int | None) -> RadarMomentVolume:
    if target_time is None or volume.shape[0] >= int(target_time):
        return volume
    T, A, R = volume.shape
    added = int(target_time) - T
    if T <= 0:
        return volume

    fields: dict[str, np.ndarray] = {}
    for name, values in volume.fields.items():
        arr = np.asarray(values, dtype=np.float32)
        tail = np.repeat(arr[-1:, :, :], added, axis=0)
        fields[name] = np.concatenate([arr, tail], axis=0)

    valid = volume.valid()
    valid_tail = np.repeat(valid[-1:, :, :], added, axis=0)
    az = np.asarray(volume.azimuth_deg)
    el = np.asarray(volume.elevation_deg)
    if az.shape == (T, A):
        az_out = np.concatenate([az, np.repeat(az[-1:, :], added, axis=0)], axis=0)
    else:
        az_out = az.copy()
    if el.shape == (T, A):
        el_out = np.concatenate([el, np.repeat(el[-1:, :], added, axis=0)], axis=0)
    else:
        el_out = el.copy()
    metadata = dict(volume.metadata)
    metadata["short_clip_padding"] = {
        "policy": "repeat_last",
        "original_time_count": int(T),
        "target_time_count": int(target_time),
        "added_repeated_volumes": int(added),
    }
    time_utc = tuple(volume.time_utc) + tuple(f"{volume.time_utc[-1]}+repeat{idx + 1}" for idx in range(added))
    return RadarMomentVolume(
        time_utc=time_utc,
        site_id=volume.site_id,
        fields=fields,
        range_m=np.asarray(volume.range_m, dtype=np.float32).copy(),
        azimuth_deg=np.asarray(az_out, dtype=np.float32).copy(),
        elevation_deg=np.asarray(el_out, dtype=np.float32).copy(),
        beam_height_m=(None if volume.beam_height_m is None else np.asarray(volume.beam_height_m).copy()),
        valid_mask=np.concatenate([valid, valid_tail], axis=0),
        metadata=metadata,
    )


def _next_target_safe_stressor_params(
    *,
    stressor_type: str,
    params: Mapping[str, Any],
    time_count: int,
    protect_next_target: bool,
) -> dict[str, Any]:
    out = dict(params)
    if not protect_next_target or str(stressor_type) != "dropout" or time_count <= 1:
        return out
    fraction = float(out.get("dropout_fraction", 0.25))
    seed = int(out.get("random_seed", 0))
    protected = sorted({idx for idx in (time_count - 2, time_count - 1) if idx >= 0})
    n = int(np.clip(round(fraction * time_count), 0, max(time_count - len(protected), 0)))
    rng = np.random.default_rng(seed)
    population = np.asarray([idx for idx in range(time_count) if idx not in set(protected)], dtype=int)
    indices = sorted(rng.choice(population, size=n, replace=False).astype(int).tolist()) if n else []
    out["manual_indices"] = indices
    out["protected_target_time_index"] = int(time_count - 1)
    out["protected_persistence_time_index"] = int(time_count - 2) if time_count >= 2 else None
    return out


def _metadata_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return f"<ndarray shape={list(value.shape)} dtype={value.dtype}>"
    if isinstance(value, Mapping):
        return {str(k): _metadata_scalar(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_metadata_scalar(v) for v in value]
    return value


def _apply_row_stressor(
    volume: RadarMomentVolume,
    row: Mapping[str, Any],
    *,
    apply_stressors: bool,
    protect_next_target: bool,
) -> RadarMomentVolume:
    stressor_type = str(row.get("stressor_type", "none") or "none")
    if not apply_stressors or stressor_type == "none":
        return volume
    params = _next_target_safe_stressor_params(
        stressor_type=stressor_type,
        params=dict(row.get("stressor_parameters", {})),
        time_count=volume.shape[0],
        protect_next_target=protect_next_target,
    )
    return apply_stressor(volume, stressor_type=stressor_type, params=params)


def _path_windows(
    paths: list[Path],
    *,
    window_size: int,
    clips_per_case: int,
    window_stride: int,
) -> list[tuple[int, list[Path]]]:
    if not paths:
        return []
    size = max(1, int(window_size))
    limit = max(1, int(clips_per_case))
    if limit <= 1 or len(paths) <= size:
        return [(0, paths[:size])]

    max_start = max(0, len(paths) - size)
    stride = max(1, int(window_stride) if int(window_stride) > 0 else size)
    starts = list(range(0, max_start + 1, stride))
    if starts[-1] != max_start:
        starts.append(max_start)
    if len(starts) > limit:
        indices = np.linspace(0, len(starts) - 1, num=limit)
        starts = [starts[int(round(idx))] for idx in indices]
        starts = list(dict.fromkeys(starts))
    return [(int(start), paths[int(start) : int(start) + size]) for start in starts[:limit]]


def _slice_time_volume(volume: RadarMomentVolume, *, start: int, count: int) -> RadarMomentVolume:
    start = max(0, int(start))
    count = max(0, int(count))
    stop = min(volume.shape[0], start + count)
    if stop <= start:
        raise ValueError(f"empty time slice start={start} count={count} for volume shape={volume.shape}")

    fields = {
        str(name): np.asarray(values, dtype=np.float32)[start:stop, :, :].copy()
        for name, values in volume.fields.items()
    }
    valid = volume.valid()[start:stop, :, :].copy()
    az = np.asarray(volume.azimuth_deg, dtype=np.float32)
    el = np.asarray(volume.elevation_deg, dtype=np.float32)
    beam_height = None
    if volume.beam_height_m is not None:
        bh = np.asarray(volume.beam_height_m, dtype=np.float32)
        beam_height = bh[start:stop, :, :].copy() if bh.shape == volume.shape else bh.copy()
    metadata = dict(volume.metadata)
    metadata["time_slice"] = {"start_index": int(start), "stop_index": int(stop)}
    return RadarMomentVolume(
        time_utc=tuple(volume.time_utc[start:stop]),
        site_id=volume.site_id,
        fields=fields,
        range_m=np.asarray(volume.range_m, dtype=np.float32).copy(),
        azimuth_deg=(az[start:stop, :].copy() if az.shape == volume.shape[:2] else az.copy()),
        elevation_deg=(el[start:stop, :].copy() if el.shape == volume.shape[:2] else el.copy()),
        beam_height_m=beam_height,
        valid_mask=valid,
        metadata=metadata,
    )


def _sequence_path_time_offsets(volume: RadarMomentVolume, paths: list[Path]) -> dict[str, tuple[int, int]]:
    shapes = []
    if isinstance(volume.metadata, Mapping):
        raw_shapes = volume.metadata.get("input_shapes", ())
        if isinstance(raw_shapes, list):
            shapes = raw_shapes
    counts: list[int] = []
    for shape in shapes[: len(paths)]:
        try:
            counts.append(max(1, int(shape[0])))
        except (TypeError, ValueError, IndexError):
            counts.append(1)
    if len(counts) < len(paths):
        counts.extend([1] * (len(paths) - len(counts)))

    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for path, count in zip(paths, counts):
        offsets[str(path)] = (cursor, int(count))
        cursor += int(count)
    return offsets


def _build_case_shards(
    row: Mapping[str, Any],
    *,
    out_dir: str,
    tensor_config: RVFMTensorConfig,
    max_files: int,
    clips_per_case: int,
    window_stride: int,
    skip_mdm: bool,
    engine: str,
    skip_existing: bool,
    min_file_size_bytes: int = 0,
    expand_sibling_files: bool = True,
    window_read_mode: str = "case",
    short_clip_policy: str = "repeat_last",
    apply_stressors_to_rows: bool = True,
    protect_next_target: bool = True,
) -> dict[str, Any]:
    case_id = str(row.get("case_id", "case_unknown"))
    radar_id = str(row.get("radar_id", row.get("site_id", "UNKNOWN")))

    paths = _local_paths(
        row,
        skip_mdm=skip_mdm,
        min_file_size_bytes=min_file_size_bytes,
        expand_sibling_files=expand_sibling_files,
    )
    if not paths:
        return {
            "status": "failed",
            "failure": {"case_id": case_id, "reason": "no existing local_paths"},
        }

    windows = _path_windows(
        paths,
        window_size=max(1, int(max_files)),
        clips_per_case=max(1, int(clips_per_case)),
        window_stride=max(0, int(window_stride)),
    )
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    built = 0
    existing = 0
    pending: list[tuple[int, int, list[Path], Path]] = []

    for clip_index, (window_start, selected) in enumerate(windows):
        out_path = Path(out_dir) / case_id / f"clip_{clip_index:06d}.npz"
        if skip_existing and out_path.exists():
            clip = load_npz_shard(out_path)
            summary = clip.summary_dict()
            summary.update(
                {
                    "case_id": case_id,
                    "clip_index": int(clip_index),
                    "out_path": str(out_path),
                    "status": "existing",
                }
            )
            summaries.append(summary)
            existing += 1
            continue

        if (
            short_clip_policy == "fail"
            and tensor_config.target_time is not None
            and len(selected) < int(tensor_config.target_time)
        ):
            failures.append(
                {
                    "case_id": case_id,
                    "reason": f"clip {clip_index}: short clip: {len(selected)} file(s) < target_time {tensor_config.target_time}",
                }
            )
            continue

        pending.append((int(clip_index), int(window_start), selected, out_path))

    if not pending:
        if summaries:
            return {
                "status": "existing",
                "num_built": int(built),
                "num_existing": int(existing),
                "summaries": summaries,
                "failures": failures,
                "summary": summaries[0],
            }
        return {
            "status": "failed",
            "failure": failures[0] if failures else {"case_id": case_id, "reason": "no clip windows built"},
            "failures": failures,
        }

    case_volume: RadarMomentVolume | None = None
    path_offsets: dict[str, tuple[int, int]] = {}
    read_once_paths: list[Path] = []
    if str(window_read_mode) == "case":
        order = {str(path): idx for idx, path in enumerate(paths)}
        needed = {str(path) for _, _, selected, _ in pending for path in selected}
        read_once_paths = [path for path in paths if str(path) in needed]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                case_volume = read_moment_sequence(read_once_paths, site_id=radar_id, engine=engine)
            path_offsets = _sequence_path_time_offsets(case_volume, read_once_paths)
        except Exception as exc:  # pragma: no cover - exercised by real-data smoke commands
            return {
                "status": "failed",
                "failure": {"case_id": case_id, "reason": f"case read: {type(exc).__name__}: {exc}"},
                "failures": [{"case_id": case_id, "reason": f"case read: {type(exc).__name__}: {exc}"}],
            }
        read_once_paths.sort(key=lambda path: order[str(path)])
    elif str(window_read_mode) != "window":
        return {
            "status": "failed",
            "failure": {"case_id": case_id, "reason": f"unsupported window_read_mode: {window_read_mode}"},
            "failures": [{"case_id": case_id, "reason": f"unsupported window_read_mode: {window_read_mode}"}],
        }

    clip_tensor_config = replace(tensor_config, time_start_index=0)

    for clip_index, window_start, selected, out_path in pending:
        try:
            if case_volume is not None:
                selected_offsets = [path_offsets[str(path)] for path in selected]
                start_offset = selected_offsets[0][0]
                time_count = sum(count for _, count in selected_offsets)
                volume = _slice_time_volume(case_volume, start=start_offset, count=time_count)
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    volume = read_moment_sequence(selected, site_id=radar_id, engine=engine)
            original_time_count = int(volume.shape[0])
            if short_clip_policy == "repeat_last":
                volume = _pad_time_repeat_last(volume, tensor_config.target_time)
            elif short_clip_policy != "allow_invalid_pad":
                raise ValueError(f"unsupported short_clip_policy: {short_clip_policy}")
            volume = _apply_row_stressor(
                volume,
                row,
                apply_stressors=apply_stressors_to_rows,
                protect_next_target=protect_next_target,
            )
            stressor_applied = dict(volume.metadata.get("stressor_applied", {})) if isinstance(volume.metadata, Mapping) else {}
            short_clip_padding = dict(volume.metadata.get("short_clip_padding", {})) if isinstance(volume.metadata, Mapping) else {}
            clip = tensorize_volume(
                volume,
                clip_tensor_config,
                metadata={
                    "case_id": case_id,
                    "clip_id": f"{case_id}_clip_{clip_index:06d}",
                    "clip_index": int(clip_index),
                    "source_window_start_index": int(window_start),
                    "source_window_file_count": int(len(selected)),
                    "source_window_total_file_count": int(len(paths)),
                    "window_read_mode": str(window_read_mode),
                    "radar_id": radar_id,
                    "case_class": row.get("case_class", row.get("category")),
                    "split": row.get("split"),
                    "source_case_id": row.get("source_case_id"),
                    "derived_from_case_id": row.get("derived_from_case_id"),
                    "truth_source": row.get("truth_source"),
                    "stressor_type": row.get("stressor_type", "none"),
                    "stressor_parameters": _metadata_scalar(row.get("stressor_parameters", {})),
                    "stressor_applied": _metadata_scalar(stressor_applied),
                    "short_clip_policy": short_clip_policy,
                    "short_clip_padding": _metadata_scalar(short_clip_padding),
                    "original_time_count": original_time_count,
                    "source_files": list(row.get("source_files", row.get("source_uris", ()))),
                    "local_paths": [str(path) for path in selected],
                },
            )
            save_npz_shard(clip, out_path)
            summary = clip.summary_dict()
            summary.update(
                {
                    "case_id": case_id,
                    "clip_index": int(clip_index),
                    "out_path": str(out_path),
                    "status": "built",
                }
            )
            summaries.append(summary)
            built += 1
        except Exception as exc:  # pragma: no cover - exercised by real-data smoke commands
            failures.append(
                {
                    "case_id": case_id,
                    "reason": f"clip {clip_index}: {type(exc).__name__}: {exc}",
                }
            )

    if summaries:
        status = "existing" if existing and not built else "built"
        return {
            "status": status,
            "num_built": int(built),
            "num_existing": int(existing),
            "summaries": summaries,
            "failures": failures,
            "summary": summaries[0],
        }
    return {
        "status": "failed",
        "failure": failures[0] if failures else {"case_id": case_id, "reason": "no clip windows built"},
        "failures": failures,
    }


def _print_progress(message: str) -> None:
    print(f"[rvfm_build_shards] {message}", file=sys.stderr, flush=True)


def build_shards(
    rows: Iterable[Mapping[str, Any]],
    *,
    out_dir: Path,
    tensor_config: RVFMTensorConfig,
    limit: int | None,
    max_files: int,
    clips_per_case: int,
    window_stride: int,
    skip_mdm: bool,
    engine: str,
    workers: int = 1,
    skip_existing: bool = False,
    min_file_size_bytes: int = 0,
    expand_sibling_files: bool = True,
    window_read_mode: str = "case",
    short_clip_policy: str = "repeat_last",
    apply_stressors_to_rows: bool = True,
    protect_next_target: bool = True,
) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    row_list = list(rows)
    if limit is not None:
        row_list = row_list[: max(0, int(limit))]
    total_rows = len(row_list)
    built = 0
    existing = 0

    if int(workers) > 1:
        _print_progress(f"parallel start rows={total_rows} workers={int(workers)} out_dir={out_dir}")
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futures = {
                pool.submit(
                    _build_case_shards,
                    dict(row),
                    out_dir=str(out_dir),
                    tensor_config=tensor_config,
                    max_files=max_files,
                    clips_per_case=clips_per_case,
                    window_stride=window_stride,
                    skip_mdm=skip_mdm,
                    engine=engine,
                    skip_existing=skip_existing,
                    min_file_size_bytes=min_file_size_bytes,
                    expand_sibling_files=expand_sibling_files,
                    window_read_mode=window_read_mode,
                    short_clip_policy=short_clip_policy,
                    apply_stressors_to_rows=apply_stressors_to_rows,
                    protect_next_target=protect_next_target,
                ): row
                for row in row_list
            }
            for done_count, future in enumerate(as_completed(futures), start=1):
                row = futures[future]
                case_id = str(row.get("case_id", "case_unknown"))
                result = future.result()
                status = str(result.get("status"))
                if status in {"built", "existing"}:
                    case_summaries = [dict(summary) for summary in result.get("summaries", [result["summary"]])]
                    summaries.extend(case_summaries)
                    built += int(result.get("num_built", 1 if status == "built" else 0))
                    existing += int(result.get("num_existing", 1 if status == "existing" else 0))
                    if result.get("failures"):
                        failures.extend(dict(failure) for failure in result.get("failures", ()))
                    _print_progress(
                        f"{done_count}/{total_rows} {status} case_id={case_id} clips={len(case_summaries)}"
                    )
                else:
                    case_failures = [dict(failure) for failure in result.get("failures", [result["failure"]])]
                    failures.extend(case_failures)
                    failure = case_failures[0]
                    _print_progress(f"{done_count}/{total_rows} failed case_id={case_id} reason={failure['reason']}")
        return {
            "out_dir": str(out_dir),
            "num_built": int(built),
            "num_existing": int(existing),
            "num_failed_or_skipped": len(failures),
            "summaries": summaries,
            "failures": failures,
        }

    for row_index, row in enumerate(row_list, start=1):
        case_id = str(row.get("case_id", f"case_{built:05d}"))
        radar_id = str(row.get("radar_id", row.get("site_id", "UNKNOWN")))
        _print_progress(f"{row_index}/{total_rows} start case_id={case_id} radar_id={radar_id}")
        result = _build_case_shards(
            row,
            out_dir=str(out_dir),
            tensor_config=tensor_config,
            max_files=max_files,
            clips_per_case=clips_per_case,
            window_stride=window_stride,
            skip_mdm=skip_mdm,
            engine=engine,
            skip_existing=skip_existing,
            min_file_size_bytes=min_file_size_bytes,
            expand_sibling_files=expand_sibling_files,
            window_read_mode=window_read_mode,
            short_clip_policy=short_clip_policy,
            apply_stressors_to_rows=apply_stressors_to_rows,
            protect_next_target=protect_next_target,
        )
        status = str(result.get("status"))
        if status in {"built", "existing"}:
            case_summaries = [dict(summary) for summary in result.get("summaries", [result["summary"]])]
            summaries.extend(case_summaries)
            built += int(result.get("num_built", 1 if status == "built" else 0))
            existing += int(result.get("num_existing", 1 if status == "existing" else 0))
            if result.get("failures"):
                failures.extend(dict(failure) for failure in result.get("failures", ()))
            _print_progress(f"{row_index}/{total_rows} {status} case_id={case_id} clips={len(case_summaries)}")
        else:
            case_failures = [dict(failure) for failure in result.get("failures", [result["failure"]])]
            failures.extend(case_failures)
            failure = case_failures[0]
            _print_progress(f"{row_index}/{total_rows} failed case_id={case_id} reason={failure['reason']}")
    return {
        "out_dir": str(out_dir),
        "num_built": int(built),
        "num_existing": int(existing),
        "num_failed_or_skipped": len(failures),
        "summaries": summaries,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RVFM bootstrap NPZ shards from local AeroTrack case files.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/cases_v0.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/rvfm_shards"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-files", type=int, default=6)
    parser.add_argument("--clips-per-case", type=int, default=1)
    parser.add_argument("--window-stride", type=int, default=0)
    parser.add_argument("--engine", default="auto")
    parser.add_argument("--include-mdm", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--min-file-size-bytes", type=int, default=4096)
    parser.add_argument("--target-time", type=int, default=6)
    parser.add_argument("--target-azimuth", type=int, default=256)
    parser.add_argument("--target-range", type=int, default=256)
    parser.add_argument("--no-expand-sibling-files", action="store_true")
    parser.add_argument("--window-read-mode", choices=("case", "window"), default="case")
    parser.add_argument(
        "--short-clip-policy",
        choices=("repeat_last", "fail", "allow_invalid_pad"),
        default="repeat_last",
    )
    parser.add_argument("--no-apply-stressors", action="store_true")
    parser.add_argument("--no-protect-next-target", action="store_true")
    args = parser.parse_args()

    result = build_shards(
        _load_rows(args.manifest),
        out_dir=args.out_dir,
        tensor_config=_tensor_config(args),
        limit=args.limit,
        max_files=args.max_files,
        clips_per_case=max(1, int(args.clips_per_case)),
        window_stride=max(0, int(args.window_stride)),
        skip_mdm=not args.include_mdm,
        engine=args.engine,
        workers=max(1, int(args.workers)),
        skip_existing=bool(args.skip_existing),
        min_file_size_bytes=max(0, int(args.min_file_size_bytes)),
        expand_sibling_files=not bool(args.no_expand_sibling_files),
        window_read_mode=str(args.window_read_mode),
        short_clip_policy=str(args.short_clip_policy),
        apply_stressors_to_rows=not bool(args.no_apply_stressors),
        protect_next_target=not bool(args.no_protect_next_target),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
