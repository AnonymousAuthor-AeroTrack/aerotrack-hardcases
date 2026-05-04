from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...schemas import RadarMomentVolume
from .normalization import (
    RVFMNormalizationConfig,
    fill_invalid,
    finite_mask,
    normalize_reflectivity_dbz,
    normalize_spectrum_width,
    normalize_zdr,
    phase_sin_cos,
    transform_rhohv,
    velocity_sin_cos,
)

DATA_CHANNELS: tuple[str, ...] = (
    "reflectivity_dbz",
    "velocity_sin",
    "velocity_cos",
    "spectrum_width_log",
    "zdr_db",
    "rhohv_logit",
    "phidp_sin",
    "phidp_cos",
    "valid_mask",
)

AUX_CHANNELS: tuple[str, ...] = (
    "range_norm",
    "range_log",
    "azimuth_sin",
    "azimuth_cos",
    "elevation_sin",
    "elevation_cos",
    "beam_height_norm",
    "local_time_sin",
    "local_time_cos",
    "nyquist_norm",
)


@dataclass(frozen=True)
class RVFMTensorConfig:
    normalization: RVFMNormalizationConfig = field(default_factory=RVFMNormalizationConfig)
    sweep_count: int = 1
    target_time: int | None = None
    target_azimuth: int | None = None
    target_range: int | None = None
    time_start_index: int = 0
    azimuth_start_index: int = 0
    range_start_index: int = 0
    range_max_m: float = 150_000.0
    beam_height_max_m: float = 5_000.0
    nyquist_norm_scale_mps: float = 100.0
    radar_alt_m: float = 0.0


@dataclass(frozen=True)
class RVFMClipTensor:
    x_data: np.ndarray
    x_aux: np.ndarray
    valid_mask: np.ndarray
    missing_mask: np.ndarray
    data_channels: tuple[str, ...]
    aux_channels: tuple[str, ...]
    time_utc: tuple[str, ...]
    range_m: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    truth_mask: np.ndarray | None = None
    truth_source: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return tuple(map(int, self.x_data.shape))  # type: ignore[return-value]

    def summary_dict(self) -> dict[str, Any]:
        truth_fraction = None
        truth_shape = None
        if self.truth_mask is not None:
            truth = np.asarray(self.truth_mask, dtype=bool)
            truth_shape = list(truth.shape)
            truth_fraction = float(truth.mean()) if truth.size else 0.0
        return {
            "shape": list(self.shape),
            "x_aux_shape": list(self.x_aux.shape),
            "truth_mask_shape": truth_shape,
            "truth_fraction": truth_fraction,
            "truth_source": self.truth_source,
            "data_channels": list(self.data_channels),
            "aux_channels": list(self.aux_channels),
            "time_start_utc": self.time_utc[0] if self.time_utc else None,
            "time_end_utc": self.time_utc[-1] if self.time_utc else None,
            "metadata": dict(self.metadata),
        }


def _extract_nyquist_velocity(volume: RadarMomentVolume, config: RVFMTensorConfig) -> float:
    metadata = dict(volume.metadata)
    for key in ("nyquist_velocity_mps", "nyquist_velocity", "nyquist"):
        value = metadata.get(key)
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(parsed) and parsed > 0.0:
            return parsed
    return float(config.normalization.nyquist_velocity_mps)


def _parse_utc(value: str) -> dt.datetime | None:
    text = str(value)
    try:
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _time_features(time_utc: tuple[str, ...], shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    T, A, R = shape
    hours = np.zeros((T,), dtype=np.float32)
    for idx, value in enumerate(time_utc[:T]):
        parsed = _parse_utc(value)
        if parsed is None:
            hours[idx] = 0.0
            continue
        hours[idx] = parsed.hour + parsed.minute / 60.0 + parsed.second / 3600.0
    phase = 2.0 * np.pi * (hours / 24.0)
    sin_t = np.sin(phase).reshape(T, 1, 1)
    cos_t = np.cos(phase).reshape(T, 1, 1)
    return (
        np.broadcast_to(sin_t, (T, A, R)).astype(np.float32),
        np.broadcast_to(cos_t, (T, A, R)).astype(np.float32),
    )


def _time_azimuth(values: np.ndarray, *, T: int, A: int, fill_value: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape == ():
        return np.full((T, A), float(arr), dtype=np.float32)
    if arr.ndim == 1:
        out = np.full((T, A), float(fill_value), dtype=np.float32)
        n = min(A, arr.size)
        out[:, :n] = arr[:n].reshape(1, n)
        return out
    if arr.ndim == 2:
        out = np.full((T, A), float(fill_value), dtype=np.float32)
        t = min(T, arr.shape[0])
        a = min(A, arr.shape[1])
        out[:t, :a] = arr[:t, :a]
        return out
    return np.full((T, A), float(fill_value), dtype=np.float32)


def _crop_pad_t_ar(
    values: np.ndarray,
    config: RVFMTensorConfig,
    *,
    fill_value: float,
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 3:
        raise ValueError(f"expected (T,A,R) array, got {arr.shape}")
    t0 = max(0, int(config.time_start_index))
    a0 = max(0, int(config.azimuth_start_index))
    r0 = max(0, int(config.range_start_index))
    requested_t = config.target_time or max(0, arr.shape[0] - t0)
    requested_a = config.target_azimuth or max(0, arr.shape[1] - a0)
    requested_r = config.target_range or max(0, arr.shape[2] - r0)
    out_shape = (int(requested_t), int(requested_a), int(requested_r))
    out = np.full(out_shape, fill_value, dtype=arr.dtype)
    src = arr[t0 : t0 + out_shape[0], a0 : a0 + out_shape[1], r0 : r0 + out_shape[2]]
    out[: src.shape[0], : src.shape[1], : src.shape[2]] = src
    return out


def _crop_pad_1d(values: np.ndarray, *, start: int, size: int | None, fill_value: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    start = max(0, int(start))
    if size is None:
        return arr[start:].astype(np.float32)
    out = np.full((int(size),), float(fill_value), dtype=np.float32)
    src = arr[start : start + int(size)]
    out[: src.shape[0]] = src
    return out


def _field_or_missing(
    volume: RadarMomentVolume,
    names: tuple[str, ...],
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    lower_to_key = {str(key).lower(): str(key) for key in volume.fields.keys()}
    for name in names:
        key = lower_to_key.get(name.lower())
        if key is not None:
            arr = np.asarray(volume.fields[key], dtype=np.float32)
            return arr, np.zeros(shape, dtype=bool)
    return np.full(shape, np.nan, dtype=np.float32), np.ones(shape, dtype=bool)


def _stack_data_channel(
    transformed: np.ndarray,
    *,
    valid: np.ndarray,
    missing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return fill_invalid(transformed), np.asarray(valid, dtype=bool), np.asarray(missing, dtype=bool)


def _beam_height(
    volume: RadarMomentVolume,
    *,
    elevation_deg: np.ndarray,
    range_m: np.ndarray,
    config: RVFMTensorConfig,
) -> np.ndarray:
    T, A = elevation_deg.shape
    R = range_m.size
    if volume.beam_height_m is not None:
        raw = np.asarray(volume.beam_height_m, dtype=np.float32)
        if raw.shape == (R,):
            return np.broadcast_to(raw.reshape(1, 1, R), (T, A, R)).astype(np.float32)
        if raw.shape == (A, R):
            return np.broadcast_to(raw.reshape(1, A, R), (T, A, R)).astype(np.float32)
        if raw.shape == (T, A, R):
            return raw.astype(np.float32)

    effective_radius_m = 6_371_000.0 * (4.0 / 3.0)
    elev_rad = np.deg2rad(elevation_deg).reshape(T, A, 1)
    ranges = range_m.reshape(1, 1, R)
    heights = np.sqrt(
        ranges**2
        + effective_radius_m**2
        + 2.0 * ranges * effective_radius_m * np.sin(elev_rad)
    ) - effective_radius_m
    return (heights + float(config.radar_alt_m)).astype(np.float32)


def _make_aux_channels(
    volume: RadarMomentVolume,
    *,
    shape: tuple[int, int, int],
    range_m: np.ndarray,
    azimuth_deg: np.ndarray,
    elevation_deg: np.ndarray,
    nyquist_velocity_mps: float,
    config: RVFMTensorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, A, R = shape
    range_norm = np.broadcast_to(
        (range_m / max(float(config.range_max_m), 1.0)).reshape(1, 1, R),
        shape,
    ).astype(np.float32)
    range_log = np.broadcast_to(
        (np.log1p(np.maximum(range_m, 0.0)) / np.log1p(max(float(config.range_max_m), 1.0))).reshape(1, 1, R),
        shape,
    ).astype(np.float32)
    az_rad = np.deg2rad(azimuth_deg).reshape(T, A, 1)
    el_rad = np.deg2rad(elevation_deg).reshape(T, A, 1)
    beam_height = _beam_height(volume, elevation_deg=elevation_deg, range_m=range_m, config=config)
    local_sin, local_cos = _time_features(tuple(volume.time_utc[:T]), shape)
    nyquist_norm = np.full(
        shape,
        float(nyquist_velocity_mps) / max(float(config.nyquist_norm_scale_mps), 1.0),
        dtype=np.float32,
    )
    channels = (
        range_norm,
        range_log,
        np.broadcast_to(np.sin(az_rad), shape).astype(np.float32),
        np.broadcast_to(np.cos(az_rad), shape).astype(np.float32),
        np.broadcast_to(np.sin(el_rad), shape).astype(np.float32),
        np.broadcast_to(np.cos(el_rad), shape).astype(np.float32),
        np.clip(beam_height / max(float(config.beam_height_max_m), 1.0), 0.0, None).astype(np.float32),
        local_sin,
        local_cos,
        nyquist_norm,
    )
    return np.stack(channels, axis=-1), azimuth_deg, elevation_deg


def tensorize_volume(
    volume: RadarMomentVolume,
    config: RVFMTensorConfig | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> RVFMClipTensor:
    config = config or RVFMTensorConfig()
    volume_metadata = dict(volume.metadata) if isinstance(volume.metadata, Mapping) else {}
    base_shape = volume.shape
    base_valid = np.asarray(volume.valid(), dtype=bool)
    base_valid = _crop_pad_t_ar(base_valid, config, fill_value=False).astype(bool)
    shape = base_valid.shape
    T, A, R = shape
    nyquist = _extract_nyquist_velocity(volume, config)

    raw_ref, miss_ref = _field_or_missing(volume, ("reflectivity", "reflectivity_dbz"), base_shape)
    raw_vel, miss_vel = _field_or_missing(volume, ("radial_velocity", "velocity"), base_shape)
    raw_sw, miss_sw = _field_or_missing(volume, ("spectrum_width",), base_shape)
    raw_zdr, miss_zdr = _field_or_missing(volume, ("differential_reflectivity", "zdr", "zdr_db"), base_shape)
    raw_rho, miss_rho = _field_or_missing(
        volume,
        ("cross_correlation_ratio", "rhohv", "rho_hv"),
        base_shape,
    )
    raw_phi, miss_phi = _field_or_missing(volume, ("differential_phase", "phidp"), base_shape)

    raw_ref = _crop_pad_t_ar(raw_ref, config, fill_value=np.nan)
    raw_vel = _crop_pad_t_ar(raw_vel, config, fill_value=np.nan)
    raw_sw = _crop_pad_t_ar(raw_sw, config, fill_value=np.nan)
    raw_zdr = _crop_pad_t_ar(raw_zdr, config, fill_value=np.nan)
    raw_rho = _crop_pad_t_ar(raw_rho, config, fill_value=np.nan)
    raw_phi = _crop_pad_t_ar(raw_phi, config, fill_value=np.nan)
    miss_ref = _crop_pad_t_ar(miss_ref, config, fill_value=True).astype(bool)
    miss_vel = _crop_pad_t_ar(miss_vel, config, fill_value=True).astype(bool)
    miss_sw = _crop_pad_t_ar(miss_sw, config, fill_value=True).astype(bool)
    miss_zdr = _crop_pad_t_ar(miss_zdr, config, fill_value=True).astype(bool)
    miss_rho = _crop_pad_t_ar(miss_rho, config, fill_value=True).astype(bool)
    miss_phi = _crop_pad_t_ar(miss_phi, config, fill_value=True).astype(bool)

    vel_sin, vel_cos = velocity_sin_cos(raw_vel, nyquist_velocity_mps=nyquist)
    phi_sin, phi_cos = phase_sin_cos(raw_phi)
    channel_specs = (
        _stack_data_channel(
            normalize_reflectivity_dbz(raw_ref, config.normalization),
            valid=base_valid & finite_mask(raw_ref),
            missing=miss_ref | ~finite_mask(raw_ref),
        ),
        _stack_data_channel(vel_sin, valid=base_valid & finite_mask(raw_vel), missing=miss_vel | ~finite_mask(raw_vel)),
        _stack_data_channel(vel_cos, valid=base_valid & finite_mask(raw_vel), missing=miss_vel | ~finite_mask(raw_vel)),
        _stack_data_channel(
            normalize_spectrum_width(raw_sw, config.normalization),
            valid=base_valid & finite_mask(raw_sw),
            missing=miss_sw | ~finite_mask(raw_sw),
        ),
        _stack_data_channel(
            normalize_zdr(raw_zdr, config.normalization),
            valid=base_valid & finite_mask(raw_zdr),
            missing=miss_zdr | ~finite_mask(raw_zdr),
        ),
        _stack_data_channel(
            transform_rhohv(raw_rho, config.normalization),
            valid=base_valid & finite_mask(raw_rho),
            missing=miss_rho | ~finite_mask(raw_rho),
        ),
        _stack_data_channel(phi_sin, valid=base_valid & finite_mask(raw_phi), missing=miss_phi | ~finite_mask(raw_phi)),
        _stack_data_channel(phi_cos, valid=base_valid & finite_mask(raw_phi), missing=miss_phi | ~finite_mask(raw_phi)),
        (
            base_valid.astype(np.float32),
            np.ones(shape, dtype=bool),
            np.zeros(shape, dtype=bool),
        ),
    )

    x_data = np.stack([spec[0] for spec in channel_specs], axis=-1).reshape(T, 1, A, R, len(DATA_CHANNELS))
    valid_mask = np.stack([spec[1] for spec in channel_specs], axis=-1).reshape(T, 1, A, R, len(DATA_CHANNELS))
    missing_mask = np.stack([spec[2] for spec in channel_specs], axis=-1).reshape(T, 1, A, R, len(DATA_CHANNELS))

    range_m = _crop_pad_1d(volume.range_m, start=config.range_start_index, size=config.target_range)
    azimuth = _time_azimuth(volume.azimuth_deg, T=volume.shape[0], A=volume.shape[1])
    elevation = _time_azimuth(volume.elevation_deg, T=volume.shape[0], A=volume.shape[1])
    azimuth = _crop_pad_t_ar(azimuth[:, :, None], config, fill_value=0.0)[:, :, 0]
    elevation = _crop_pad_t_ar(elevation[:, :, None], config, fill_value=0.0)[:, :, 0]
    x_aux, azimuth, elevation = _make_aux_channels(
        volume,
        shape=shape,
        range_m=range_m,
        azimuth_deg=azimuth,
        elevation_deg=elevation,
        nyquist_velocity_mps=nyquist,
        config=config,
    )
    x_aux = x_aux.reshape(T, 1, A, R, len(AUX_CHANNELS))

    truth_mask = None
    raw_truth = volume_metadata.get("label_mask")
    if raw_truth is not None:
        raw_truth_arr = np.asarray(raw_truth, dtype=bool)
        if raw_truth_arr.shape == base_shape:
            truth_mask = _crop_pad_t_ar(raw_truth_arr, config, fill_value=False).astype(bool).reshape(T, 1, A, R)

    time_utc = tuple(volume.time_utc[config.time_start_index : config.time_start_index + T])
    if len(time_utc) < T:
        time_utc = time_utc + tuple(f"missing-t{idx:03d}" for idx in range(len(time_utc), T))

    meta = {
        "tensorizer": "rvfm_v0",
        "source_schema": "RadarMomentVolume",
        "site_id": volume.site_id,
        "nyquist_velocity_mps": nyquist,
        "sweep_count": 1,
        "input_shape": list(volume.shape),
        "crop": {
            "time_start_index": config.time_start_index,
            "azimuth_start_index": config.azimuth_start_index,
            "range_start_index": config.range_start_index,
        },
    }
    meta.update(dict(metadata or {}))
    return RVFMClipTensor(
        x_data=x_data.astype(np.float32),
        x_aux=x_aux.astype(np.float32),
        valid_mask=valid_mask,
        missing_mask=missing_mask,
        data_channels=DATA_CHANNELS,
        aux_channels=AUX_CHANNELS,
        time_utc=time_utc,
        range_m=range_m.astype(np.float32),
        azimuth_deg=azimuth.astype(np.float32),
        elevation_deg=elevation.astype(np.float32),
        truth_mask=truth_mask,
        truth_source=None if volume_metadata.get("truth_source") is None else str(volume_metadata.get("truth_source")),
        metadata=meta,
    )


def save_npz_shard(clip: RVFMClipTensor, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "x_data": clip.x_data,
        "x_aux": clip.x_aux,
        "valid_mask": clip.valid_mask,
        "missing_mask": clip.missing_mask,
        "data_channels": np.asarray(clip.data_channels, dtype="U64"),
        "aux_channels": np.asarray(clip.aux_channels, dtype="U64"),
        "time_utc": np.asarray(clip.time_utc, dtype="U64"),
        "range_m": clip.range_m,
        "azimuth_deg": clip.azimuth_deg,
        "elevation_deg": clip.elevation_deg,
        "metadata_json": np.asarray(json.dumps(dict(clip.metadata), sort_keys=True)),
    }
    if clip.truth_mask is not None:
        arrays["truth_mask"] = np.asarray(clip.truth_mask, dtype=bool)
        arrays["truth_source"] = np.asarray("" if clip.truth_source is None else str(clip.truth_source), dtype="U128")
    np.savez_compressed(out, **arrays)
    return out


def load_npz_shard(path: str | Path) -> RVFMClipTensor:
    with np.load(path, allow_pickle=False) as payload:
        metadata_json = str(payload["metadata_json"].item()) if "metadata_json" in payload.files else "{}"
        truth_mask = np.asarray(payload["truth_mask"], dtype=bool) if "truth_mask" in payload.files else None
        truth_source = str(payload["truth_source"].item()) if "truth_source" in payload.files else None
        if truth_source == "":
            truth_source = None
        return RVFMClipTensor(
            x_data=np.asarray(payload["x_data"], dtype=np.float32),
            x_aux=np.asarray(payload["x_aux"], dtype=np.float32),
            valid_mask=np.asarray(payload["valid_mask"], dtype=bool),
            missing_mask=np.asarray(payload["missing_mask"], dtype=bool),
            data_channels=tuple(str(v) for v in payload["data_channels"].tolist()),
            aux_channels=tuple(str(v) for v in payload["aux_channels"].tolist()),
            time_utc=tuple(str(v) for v in payload["time_utc"].tolist()),
            range_m=np.asarray(payload["range_m"], dtype=np.float32),
            azimuth_deg=np.asarray(payload["azimuth_deg"], dtype=np.float32),
            elevation_deg=np.asarray(payload["elevation_deg"], dtype=np.float32),
            truth_mask=truth_mask,
            truth_source=truth_source,
            metadata=json.loads(metadata_json),
        )


def load_npz_shard_metadata(path: str | Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as payload:
        metadata_json = str(payload["metadata_json"].item()) if "metadata_json" in payload.files else "{}"
    return dict(json.loads(metadata_json))
