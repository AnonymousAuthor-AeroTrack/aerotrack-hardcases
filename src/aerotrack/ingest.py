from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .schemas import AeroTrackCase, AeroTrackConfig, RadarMomentVolume

_NEXRAD_STEM_TIME_RE = re.compile(r"([A-Z0-9]{4})(\d{8})_(\d{6})")

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "reflectivity": ("DBZH", "DBZ", "REF", "TH", "reflectivity"),
    "radial_velocity": ("VRADH", "VRAD", "VEL", "VEL2", "velocity", "radial_velocity"),
    "spectrum_width": ("WRADH", "WIDTH", "SW", "SW2", "spectrum_width"),
    "differential_reflectivity": ("ZDR", "ZDRH", "differential_reflectivity"),
    "cross_correlation_ratio": ("RHOHV", "RHOHVH", "RHO", "CCORH", "rhohv", "cross_correlation_ratio"),
    "differential_phase": ("PHIDP", "PHIDPH", "PhiDP", "differential_phase"),
}

_FIELD_FILL_VALUES: dict[str, float] = {
    "reflectivity": -10.0,
    "cross_correlation_ratio": 0.75,
    "differential_reflectivity": 0.0,
    "differential_phase": 0.0,
}


def load_config(path: str | Path | Mapping[str, Any] | None) -> AeroTrackConfig:
    if path is None or isinstance(path, Mapping):
        return AeroTrackConfig.from_mapping(path)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return AeroTrackConfig.from_mapping(data)


def load_cases_manifest(path: str | Path) -> list[AeroTrackCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("cases", data if isinstance(data, list) else [])
    return [AeroTrackCase.from_mapping(row) for row in rows]


def _npz_to_volume(path: Path, *, site_id: str | None = None) -> RadarMomentVolume:
    with np.load(path, allow_pickle=False) as payload:
        def opt_array(name: str, default: np.ndarray) -> np.ndarray:
            return np.asarray(payload[name] if name in payload.files else default)

        fields: dict[str, np.ndarray] = {}
        for key in payload.files:
            if key.startswith("field_"):
                fields[key.removeprefix("field_")] = np.asarray(payload[key], dtype=np.float32)
        if not fields:
            raise ValueError(f"{path} contains no field_* arrays")
        shape = next(iter(fields.values())).shape
        T, A, R = map(int, shape)
        time_utc = tuple(
            str(v)
            for v in opt_array(
                "time_utc",
                np.asarray([f"synthetic-t{idx:03d}" for idx in range(T)], dtype="U32"),
            ).tolist()
        )
        metadata: dict[str, Any] = {"source_path": str(path)}
        if "label_mask" in payload:
            metadata["label_mask"] = np.asarray(payload["label_mask"], dtype=bool)
        return RadarMomentVolume(
            time_utc=time_utc,
            site_id=str(site_id or (str(payload["site_id"].item()) if "site_id" in payload.files else "UNKNOWN")),
            fields=fields,
            range_m=np.asarray(opt_array("range_m", np.arange(R, dtype=np.float32)), dtype=np.float32),
            azimuth_deg=np.asarray(opt_array("azimuth_deg", np.arange(A, dtype=np.float32)), dtype=np.float32),
            elevation_deg=np.asarray(opt_array("elevation_deg", np.zeros((A,), dtype=np.float32)), dtype=np.float32),
            beam_height_m=(
                np.asarray(payload["beam_height_m"], dtype=np.float32)
                if "beam_height_m" in payload
                else None
            ),
            valid_mask=(
                np.asarray(payload["valid_mask"], dtype=bool) if "valid_mask" in payload else None
            ),
            metadata=metadata,
        )


def _time_from_nexrad_path(path: Path) -> str:
    match = _NEXRAD_STEM_TIME_RE.search(path.name)
    if not match:
        return path.stem
    _, ymd, hms = match.groups()
    parsed = dt.datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
    return parsed.isoformat().replace("+00:00", "Z")


def _xradar_fixed_angle(ds: Any, fallback: float) -> float:
    if "sweep_fixed_angle" not in ds:
        return float(fallback)
    try:
        return float(np.asarray(ds["sweep_fixed_angle"].values).reshape(-1)[0])
    except Exception:
        return float(fallback)


def _canonical_fields_present(data_vars: Iterable[str]) -> set[str]:
    variables = set(data_vars)
    return {canonical for canonical, aliases in _FIELD_ALIASES.items() if any(alias in variables for alias in aliases)}


def _sanitize_xradar_field(canonical: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if canonical in {"radial_velocity", "spectrum_width"}:
        arr = np.where(arr <= -63.0, np.nan, arr).astype(np.float32)
    if canonical == "spectrum_width":
        arr = np.where(arr < 0.0, np.nan, arr).astype(np.float32)
    return arr


def _circular_nearest_indices(source_deg: np.ndarray, target_deg: np.ndarray) -> np.ndarray:
    source = np.asarray(source_deg, dtype=np.float32).reshape(-1)
    target = np.asarray(target_deg, dtype=np.float32).reshape(-1)
    if source.size == 0:
        return np.zeros((target.size,), dtype=int)
    diff = np.abs(((target[:, None] - source[None, :] + 180.0) % 360.0) - 180.0)
    return np.argmin(diff, axis=1).astype(int)


def _pyart_sweep_bounds(radar: Any, sweep: int) -> tuple[int, int]:
    start = int(radar.sweep_start_ray_index["data"][int(sweep)])
    end = int(radar.sweep_end_ray_index["data"][int(sweep)]) + 1
    return start, end


def _pyart_field_slice(radar: Any, *, canonical: str, alias: str, sweep: int) -> np.ndarray:
    start, end = _pyart_sweep_bounds(radar, sweep)
    raw = radar.fields[alias]["data"][start:end]
    arr = np.ma.filled(raw, np.nan).astype(np.float32)
    return _sanitize_xradar_field(canonical, arr)


def _pyart_sweep_infos(radar: Any, field_aliases: Mapping[str, tuple[str, ...]]) -> tuple[dict[str, Any], ...]:
    fixed_angles = np.asarray(radar.fixed_angle["data"], dtype=np.float32)
    infos: list[dict[str, Any]] = []
    for sweep in range(int(radar.nsweeps)):
        start, end = _pyart_sweep_bounds(radar, sweep)
        fields: set[str] = set()
        finite_counts: dict[str, int] = {}
        for canonical, aliases in field_aliases.items():
            for alias in aliases:
                if alias not in radar.fields:
                    continue
                arr = _pyart_field_slice(radar, canonical=canonical, alias=alias, sweep=sweep)
                count = int(np.isfinite(arr).sum())
                if count > 0:
                    fields.add(canonical)
                    finite_counts[canonical] = count
                break
        infos.append(
            {
                "idx": int(sweep),
                "fields": fields,
                "finite_counts": finite_counts,
                "fixed_angle": float(fixed_angles[sweep]),
                "azimuth": int(end - start),
                "range": int(np.asarray(radar.range["data"]).reshape(-1).size),
            }
        )
    return tuple(infos)


def _select_pyart_sweeps(radar: Any, field_aliases: Mapping[str, tuple[str, ...]]) -> tuple[int, ...]:
    infos = _pyart_sweep_infos(radar, field_aliases)
    if not infos:
        return (0,)

    candidates: list[tuple[tuple[int, float, int, int], tuple[int, ...]]] = []
    for info in infos:
        score = (
            len(info["fields"]),
            -float(info["fixed_angle"]),
            int(info["azimuth"]),
            int(info["range"]),
        )
        candidates.append((score, (int(info["idx"]),)))

    by_angle: dict[float, list[dict[str, Any]]] = {}
    for info in infos:
        by_angle.setdefault(round(float(info["fixed_angle"]), 3), []).append(info)
    for same_angle in by_angle.values():
        if len(same_angle) < 2:
            continue
        same_angle.sort(key=lambda row: int(row["idx"]))
        union_fields: set[str] = set()
        finite_total = 0
        for info in same_angle:
            union_fields.update(info["fields"])
            finite_total += sum(int(v) for v in info["finite_counts"].values())
        score = (
            len(union_fields),
            -float(same_angle[0]["fixed_angle"]),
            min(int(info["azimuth"]) for info in same_angle),
            finite_total,
        )
        candidates.append((score, tuple(int(info["idx"]) for info in same_angle)))

    candidates.sort(key=lambda row: row[0], reverse=True)
    return candidates[0][1]


def _xradar_sweep_infos(path: Path, *, max_sweeps: int = 32) -> tuple[dict[str, Any], ...]:
    import xarray as xr  # type: ignore

    infos: list[dict[str, Any]] = []
    for idx in range(max_sweeps):
        group = f"sweep_{idx}"
        try:
            ds = xr.open_dataset(path, group=group, engine="nexradlevel2")
        except Exception:
            if infos:
                break
            continue
        try:
            fields = _canonical_fields_present(ds.data_vars)
            if fields:
                infos.append(
                    {
                        "group": group,
                        "idx": idx,
                        "fields": fields,
                        "fixed_angle": _xradar_fixed_angle(ds, float(idx)),
                        "azimuth": int(ds.sizes.get("azimuth", 0)),
                        "range": int(ds.sizes.get("range", 0)),
                    }
                )
        finally:
            ds.close()
    return tuple(infos)


def _select_xradar_groups(path: Path, group: str) -> tuple[str, ...]:
    if group != "auto":
        return (group,)

    infos = _xradar_sweep_infos(path)
    if not infos:
        return ("sweep_0",)

    candidates: list[tuple[tuple[int, float, int, int], tuple[str, ...]]] = []
    for info in infos:
        score = (
            len(info["fields"]),
            -float(info["fixed_angle"]),
            int(info["azimuth"]),
            int(info["range"]),
        )
        candidates.append((score, (str(info["group"]),)))

    by_angle: dict[float, list[dict[str, Any]]] = {}
    for info in infos:
        by_angle.setdefault(round(float(info["fixed_angle"]), 3), []).append(info)
    for same_angle in by_angle.values():
        if len(same_angle) < 2:
            continue
        same_angle.sort(key=lambda row: int(row["idx"]))
        union_fields: set[str] = set()
        for info in same_angle:
            union_fields.update(info["fields"])
        score = (
            len(union_fields),
            -float(same_angle[0]["fixed_angle"]),
            min(int(info["azimuth"]) for info in same_angle),
            min(int(info["range"]) for info in same_angle),
        )
        candidates.append((score, tuple(str(info["group"]) for info in same_angle)))

    candidates.sort(key=lambda row: row[0], reverse=True)
    return candidates[0][1]


def _xradar_to_volume(path: Path, *, site_id: str | None = None, group: str = "auto") -> RadarMomentVolume:
    try:
        import xarray as xr  # type: ignore
        import xradar  # noqa: F401  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise ImportError("xradar/xarray are required to read NEXRAD Level-II files") from exc

    groups = _select_xradar_groups(path, group)
    datasets: list[Any] = []
    try:
        datasets = [xr.open_dataset(path, group=selected_group, engine="nexradlevel2") for selected_group in groups]
        raw_fields: dict[str, np.ndarray] = {}
        field_sources: dict[str, str] = {}
        for canonical, aliases in _FIELD_ALIASES.items():
            for ds_idx, ds in enumerate(datasets):
                for alias in aliases:
                    if alias in ds:
                        raw_fields[canonical] = _sanitize_xradar_field(canonical, ds[alias].values)
                        field_sources[canonical] = f"{groups[ds_idx]}:{alias}"
                        break
                if canonical in raw_fields:
                    break
        if not raw_fields:
            raise ValueError(f"{path} did not expose known NEXRAD moment fields")

        min_a = min(int(arr.shape[-2]) for arr in raw_fields.values())
        min_r = min(int(arr.shape[-1]) for arr in raw_fields.values())
        fields = {
            canonical: np.asarray(arr[:min_a, :min_r], dtype=np.float32).reshape(1, min_a, min_r)
            for canonical, arr in raw_fields.items()
        }
        first_ds = datasets[0]
        time_start = str(first_ds.attrs.get("time_coverage_start") or _time_from_nexrad_path(path))
        range_m = np.asarray(
            first_ds["range"].values[:min_r] if "range" in first_ds else np.arange(min_r),
            dtype=np.float32,
        )
        azimuth_deg = np.asarray(
            first_ds["azimuth"].values[:min_a] if "azimuth" in first_ds else np.arange(min_a),
            dtype=np.float32,
        )
        elevation_deg = np.asarray(
            first_ds["elevation"].values[:min_a] if "elevation" in first_ds else np.zeros((min_a,)),
            dtype=np.float32,
        )
        fixed_angles = tuple(_xradar_fixed_angle(ds, float(idx)) for idx, ds in enumerate(datasets))
    finally:
        for ds in datasets:
            ds.close()

    first = next(iter(fields.values()))
    valid = np.isfinite(fields.get("reflectivity", first))
    metadata = {
        "source_path": str(path),
        "reader": "xradar",
        "xradar_groups": list(groups),
        "xradar_fixed_angles": list(fixed_angles),
        "field_sources": field_sources,
    }
    if len(groups) > 1:
        metadata["shape_policy"] = "same_fixed_angle_crop"
        metadata["warnings"] = [
            "xradar auto reader merged same-fixed-angle sweep groups and cropped moments to the shared grid"
        ]
    return RadarMomentVolume(
        time_utc=(time_start,),
        site_id=str(site_id or first_ds.attrs.get("instrument_name", "UNKNOWN")),
        fields=fields,
        range_m=range_m,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        valid_mask=valid,
        metadata=metadata,
    )


def _pyart_to_volume(path: Path, *, site_id: str | None = None) -> RadarMomentVolume:
    try:
        import pyart  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise ImportError("Py-ART is required for pyart NEXRAD reads") from exc

    radar = pyart.io.read_nexrad_archive(str(path))
    field_aliases = {
        "reflectivity": ("reflectivity",),
        "radial_velocity": ("velocity",),
        "spectrum_width": ("spectrum_width",),
        "differential_reflectivity": ("differential_reflectivity",),
        "cross_correlation_ratio": ("cross_correlation_ratio",),
        "differential_phase": ("differential_phase",),
    }
    selected_sweeps = _select_pyart_sweeps(radar, field_aliases)
    sweep_scores = _pyart_sweep_infos(radar, field_aliases)
    sweep_info = {int(info["idx"]): info for info in sweep_scores}
    reference_sweep = max(
        selected_sweeps,
        key=lambda idx: (
            len(sweep_info.get(int(idx), {}).get("fields", ())),
            sum(int(v) for v in sweep_info.get(int(idx), {}).get("finite_counts", {}).values()),
            -int(idx),
        ),
    )
    ref_start, ref_end = _pyart_sweep_bounds(radar, int(reference_sweep))
    ref_azimuth = np.asarray(radar.azimuth["data"][ref_start:ref_end], dtype=np.float32)
    ref_elevation = np.asarray(radar.elevation["data"][ref_start:ref_end], dtype=np.float32)

    fields: dict[str, np.ndarray] = {}
    field_sources: dict[str, str] = {}
    for canonical, aliases in field_aliases.items():
        best: tuple[int, str, np.ndarray] | None = None
        for sweep in selected_sweeps:
            start, end = _pyart_sweep_bounds(radar, int(sweep))
            source_azimuth = np.asarray(radar.azimuth["data"][start:end], dtype=np.float32)
            for alias in aliases:
                if alias not in radar.fields:
                    continue
                arr = _pyart_field_slice(radar, canonical=canonical, alias=alias, sweep=int(sweep))
                finite_count = int(np.isfinite(arr).sum())
                if finite_count <= 0:
                    continue
                if arr.shape[0] != ref_azimuth.size or not np.allclose(source_azimuth, ref_azimuth, atol=0.05):
                    indices = _circular_nearest_indices(source_azimuth, ref_azimuth)
                    arr = arr[indices, :]
                if best is None or finite_count > best[0]:
                    best = (finite_count, f"sweep_{int(sweep)}:{alias}", arr)
                break
        if best is not None:
            field_sources[canonical] = best[1]
            fields[canonical] = best[2].reshape(1, *best[2].shape)
    if not fields:
        raise ValueError(f"{path} did not expose known Py-ART moment fields")
    A, R = next(iter(fields.values())).shape[1:]
    min_a = min(int(arr.shape[1]) for arr in fields.values())
    min_r = min(int(arr.shape[2]) for arr in fields.values())
    fields = {name: np.asarray(arr[:, :min_a, :min_r], dtype=np.float32) for name, arr in fields.items()}
    return RadarMomentVolume(
        time_utc=(str(path.stem),),
        site_id=str(site_id or radar.metadata.get("instrument_name", "UNKNOWN")),
        fields=fields,
        range_m=np.asarray(radar.range["data"][:min_r], dtype=np.float32),
        azimuth_deg=np.asarray(ref_azimuth[:min_a], dtype=np.float32),
        elevation_deg=np.asarray(ref_elevation[:min_a], dtype=np.float32),
        valid_mask=np.isfinite(next(iter(fields.values()))),
        metadata={
            "source_path": str(path),
            "reader": "pyart",
            "pyart_sweeps": [int(sweep) for sweep in selected_sweeps],
            "pyart_reference_sweep": int(reference_sweep),
            "field_sources": field_sources,
        },
    )


def read_moment_volume(
    path: str | Path,
    *,
    site_id: str | None = None,
    engine: str = "auto",
) -> RadarMomentVolume:
    path = Path(path)
    if path.suffix.lower() == ".npz":
        return _npz_to_volume(path, site_id=site_id)
    if engine in {"auto", "xradar"}:
        try:
            return _xradar_to_volume(path, site_id=site_id)
        except ImportError:
            if engine == "xradar":
                raise
        except Exception:
            if engine == "xradar":
                raise
    if engine in {"auto", "pyart"}:
        return _pyart_to_volume(path, site_id=site_id)
    raise ValueError(f"unsupported reader engine: {engine}")


def _field_default(name: str) -> float:
    return float(_FIELD_FILL_VALUES.get(str(name), np.nan))


def _crop_time_azimuth(values: np.ndarray, *, T: int, A: int, default: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape == ():
        return np.full((T, A), float(arr), dtype=np.float32)
    if arr.ndim == 1:
        return np.tile(arr[:A].reshape(1, A), (T, 1)).astype(np.float32)
    if arr.ndim == 2:
        return arr[:T, :A].astype(np.float32)
    return np.full((T, A), float(default), dtype=np.float32)


def read_moment_sequence(
    paths: Iterable[str | Path],
    *,
    site_id: str | None = None,
    engine: str = "auto",
    shape_policy: str = "crop",
) -> RadarMomentVolume:
    path_list = [Path(path) for path in paths]
    if not path_list:
        raise ValueError("read_moment_sequence requires at least one path")

    volumes = [read_moment_volume(path, site_id=site_id, engine=engine) for path in path_list]
    min_a = min(volume.shape[1] for volume in volumes)
    min_r = min(volume.shape[2] for volume in volumes)
    input_shapes = [list(volume.shape) for volume in volumes]
    if len({(shape[1], shape[2]) for shape in input_shapes}) > 1 and shape_policy != "crop":
        raise ValueError(f"sequence volumes have mismatched grids: {input_shapes}")

    field_names: list[str] = []
    for volume in volumes:
        for name in volume.field_names:
            if name not in field_names:
                field_names.append(name)

    fields: dict[str, np.ndarray] = {}
    fill_values: dict[str, float] = {}
    for name in field_names:
        parts: list[np.ndarray] = []
        for volume in volumes:
            if name in volume.fields:
                arr = np.asarray(volume.fields[name], dtype=np.float32)[:, :min_a, :min_r]
            else:
                fill = _field_default(name)
                fill_values[name] = fill
                arr = np.full((volume.shape[0], min_a, min_r), fill, dtype=np.float32)
            parts.append(arr)
        fields[name] = np.concatenate(parts, axis=0)

    time_utc: list[str] = []
    valid_parts: list[np.ndarray] = []
    azimuth_parts: list[np.ndarray] = []
    elevation_parts: list[np.ndarray] = []
    source_paths: list[str] = []
    member_readers: list[str] = []
    warnings: list[str] = []
    for volume in volumes:
        T = volume.shape[0]
        time_utc.extend(volume.time_utc)
        valid_parts.append(volume.valid()[:, :min_a, :min_r])
        azimuth_parts.append(_crop_time_azimuth(volume.azimuth_deg, T=T, A=min_a))
        elevation_parts.append(_crop_time_azimuth(volume.elevation_deg, T=T, A=min_a))
        source_paths.append(str(volume.metadata.get("source_path", "")) if isinstance(volume.metadata, Mapping) else "")
        member_readers.append(str(volume.metadata.get("reader", "unknown")) if isinstance(volume.metadata, Mapping) else "unknown")
        if isinstance(volume.metadata, Mapping):
            warnings.extend(str(value) for value in volume.metadata.get("warnings", ()))

    if len({(shape[1], shape[2]) for shape in input_shapes}) > 1:
        warnings.append("sequence reader cropped input volumes to the smallest shared azimuth/range grid")
    if fill_values:
        warnings.append("sequence reader filled fields missing from one or more volumes")

    metadata = {
        "reader": "sequence",
        "source_paths": source_paths,
        "member_readers": member_readers,
        "input_shapes": input_shapes,
        "shape_policy": shape_policy,
        "stacked_files": len(volumes),
        "field_fill_values": {
            name: (None if np.isnan(fill) else float(fill)) for name, fill in fill_values.items()
        },
    }
    if warnings:
        metadata["warnings"] = warnings

    first = volumes[0]
    return RadarMomentVolume(
        time_utc=tuple(time_utc),
        site_id=str(site_id or first.site_id),
        fields=fields,
        range_m=np.asarray(first.range_m[:min_r], dtype=np.float32),
        azimuth_deg=np.concatenate(azimuth_parts, axis=0),
        elevation_deg=np.concatenate(elevation_parts, axis=0),
        beam_height_m=None,
        valid_mask=np.concatenate(valid_parts, axis=0),
        metadata=metadata,
    )


def build_synthetic_volume(
    *,
    site_id: str = "SYN",
    T: int = 8,
    A: int = 12,
    R: int = 24,
    include_signal: bool = True,
    weak: bool = True,
    seed: int = 123,
) -> RadarMomentVolume:
    rng = np.random.default_rng(seed)
    reflectivity = rng.normal(-6.0, 1.0, size=(T, A, R)).astype(np.float32)
    velocity = rng.normal(0.0, 1.2, size=(T, A, R)).astype(np.float32)
    spectrum_width = rng.normal(0.7, 0.15, size=(T, A, R)).astype(np.float32)
    rhohv = np.clip(rng.normal(0.98, 0.01, size=(T, A, R)), 0.0, 1.0).astype(np.float32)
    zdr = rng.normal(0.0, 0.2, size=(T, A, R)).astype(np.float32)
    label_mask = np.zeros((T, A, R), dtype=bool)

    if include_signal:
        amp = 8.0 if weak else 15.0
        for t in range(T):
            a = min(A - 1, 2 + t // 2)
            r = min(R - 2, 5 + t)
            reflectivity[t, a, r] = amp + rng.normal(0.0, 0.5)
            reflectivity[t, max(0, a - 1) : min(A, a + 2), max(0, r - 1) : min(R, r + 2)] += amp * 0.35
            velocity[t, a, r] = 8.0 + 0.4 * t
            spectrum_width[t, a, r] = 2.2
            rhohv[t, a, r] = 0.58
            zdr[t, a, r] = 1.5
            label_mask[t, a, r] = True

    return RadarMomentVolume(
        time_utc=tuple(f"2026-04-23T00:{idx:02d}:00Z" for idx in range(T)),
        site_id=site_id,
        fields={
            "reflectivity": reflectivity,
            "radial_velocity": velocity,
            "spectrum_width": spectrum_width,
            "cross_correlation_ratio": rhohv,
            "differential_reflectivity": zdr,
        },
        range_m=np.arange(R, dtype=np.float32) * 250.0,
        azimuth_deg=np.linspace(0.0, 360.0, A, endpoint=False, dtype=np.float32),
        elevation_deg=np.full((A,), 0.5, dtype=np.float32),
        valid_mask=np.ones((T, A, R), dtype=bool),
        metadata={"label_mask": label_mask, "synthetic": True},
    )
