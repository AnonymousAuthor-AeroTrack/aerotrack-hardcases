from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .baseline import fixed_threshold_bioscatter
from .injection import inject_bioscatter_event, inject_bioscatter_path
from .schemas import AeroTrackConfig, RadarMomentVolume


def _copy_volume(volume: RadarMomentVolume, *, metadata_extra: Mapping[str, Any] | None = None) -> RadarMomentVolume:
    metadata = dict(volume.metadata)
    metadata.update(dict(metadata_extra or {}))
    return RadarMomentVolume(
        time_utc=tuple(volume.time_utc),
        site_id=volume.site_id,
        fields={str(k): np.asarray(v, dtype=np.float32).copy() for k, v in volume.fields.items()},
        range_m=np.asarray(volume.range_m, dtype=np.float32).copy(),
        azimuth_deg=np.asarray(volume.azimuth_deg, dtype=np.float32).copy(),
        elevation_deg=np.asarray(volume.elevation_deg, dtype=np.float32).copy(),
        beam_height_m=(None if volume.beam_height_m is None else np.asarray(volume.beam_height_m).copy()),
        valid_mask=(None if volume.valid_mask is None else np.asarray(volume.valid_mask, dtype=bool).copy()),
        metadata=metadata,
    )


def proxy_truth_mask(volume: RadarMomentVolume, *, config: AeroTrackConfig | None = None, threshold: float = 0.55) -> np.ndarray:
    if "label_mask" in volume.metadata:
        mask = np.asarray(volume.metadata["label_mask"], dtype=bool)
        if mask.shape == volume.shape:
            return mask.copy()
    posterior = fixed_threshold_bioscatter(volume, config or AeroTrackConfig())
    return np.asarray(posterior.p_bio >= float(threshold), dtype=bool)


def _set_label_mask(volume: RadarMomentVolume, label_mask: np.ndarray, *, truth_source: str) -> RadarMomentVolume:
    metadata = dict(volume.metadata)
    metadata["label_mask"] = np.asarray(label_mask, dtype=bool).copy()
    metadata["truth_source"] = truth_source
    return RadarMomentVolume(
        time_utc=volume.time_utc,
        site_id=volume.site_id,
        fields=volume.fields,
        range_m=volume.range_m,
        azimuth_deg=volume.azimuth_deg,
        elevation_deg=volume.elevation_deg,
        beam_height_m=volume.beam_height_m,
        valid_mask=volume.valid_mask,
        metadata=metadata,
    )


def _dbz_to_linear(dbz: np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(dbz, dtype=np.float32) / 10.0)


def _linear_to_dbz(values: np.ndarray) -> np.ndarray:
    return (10.0 * np.log10(np.maximum(np.asarray(values, dtype=np.float32), 1e-12))).astype(np.float32)


def apply_temporal_dropout(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    out = _copy_volume(volume)
    T = out.shape[0]
    fraction = float(params.get("dropout_fraction", 0.25))
    seed = int(params.get("random_seed", 0))
    rng = np.random.default_rng(seed)
    n = int(np.clip(round(fraction * T), 0, T))
    indices = sorted(rng.choice(np.arange(T), size=n, replace=False).tolist()) if n else []
    fields = {name: arr.copy() for name, arr in out.fields.items()}
    for name, arr in fields.items():
        if name == "reflectivity":
            arr[indices, :, :] = -10.0
        elif name == "cross_correlation_ratio":
            arr[indices, :, :] = 0.98
        else:
            arr[indices, :, :] = 0.0
    valid = out.valid()
    valid[indices, :, :] = False
    truth = proxy_truth_mask(volume)
    return RadarMomentVolume(
        time_utc=out.time_utc,
        site_id=out.site_id,
        fields=fields,
        range_m=out.range_m,
        azimuth_deg=out.azimuth_deg,
        elevation_deg=out.elevation_deg,
        beam_height_m=out.beam_height_m,
        valid_mask=valid,
        metadata={
            **dict(out.metadata),
            "label_mask": truth,
            "truth_source": "pre_dropout_proxy_or_label",
            "stressor_applied": {"type": "dropout", "dropout_time_indices": indices, **dict(params)},
        },
    )


def apply_attenuation(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    out = _copy_volume(volume)
    factor = float(params.get("attenuation_factor", 0.5))
    truth = proxy_truth_mask(volume)
    fields = {name: arr.copy() for name, arr in out.fields.items()}
    if "reflectivity" in fields:
        z = _dbz_to_linear(fields["reflectivity"])
        z[truth] *= max(0.0, factor)
        fields["reflectivity"] = _linear_to_dbz(z)
    return RadarMomentVolume(
        time_utc=out.time_utc,
        site_id=out.site_id,
        fields=fields,
        range_m=out.range_m,
        azimuth_deg=out.azimuth_deg,
        elevation_deg=out.elevation_deg,
        beam_height_m=out.beam_height_m,
        valid_mask=out.valid_mask,
        metadata={
            **dict(out.metadata),
            "label_mask": truth,
            "truth_source": "pre_attenuation_proxy_or_label",
            "stressor_applied": {"type": "attenuation", **dict(params)},
        },
    )


def apply_sector_mask(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    out = _copy_volume(volume)
    bounds = params.get("masked_azimuth_deg", [80, 130])
    lo, hi = float(bounds[0]), float(bounds[1])
    az = np.asarray(out.azimuth_deg, dtype=np.float32)
    if az.ndim == 2:
        az_base = az[0]
    else:
        az_base = az.reshape(-1)
    if lo <= hi:
        a_mask = (az_base >= lo) & (az_base <= hi)
    else:
        a_mask = (az_base >= lo) | (az_base <= hi)
    fields = {name: arr.copy() for name, arr in out.fields.items()}
    for name, arr in fields.items():
        if name == "reflectivity":
            arr[:, a_mask, :] = -10.0
        elif name == "cross_correlation_ratio":
            arr[:, a_mask, :] = 0.98
        else:
            arr[:, a_mask, :] = 0.0
    valid = out.valid()
    valid[:, a_mask, :] = False
    truth = proxy_truth_mask(volume)
    return RadarMomentVolume(
        time_utc=out.time_utc,
        site_id=out.site_id,
        fields=fields,
        range_m=out.range_m,
        azimuth_deg=out.azimuth_deg,
        elevation_deg=out.elevation_deg,
        beam_height_m=out.beam_height_m,
        valid_mask=valid,
        metadata={
            **dict(out.metadata),
            "label_mask": truth,
            "truth_source": "pre_sector_mask_proxy_or_label",
            "stressor_applied": {"type": "sector_mask", "masked_azimuth_count": int(a_mask.sum()), **dict(params)},
        },
    )


def apply_range_degradation(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    out = _copy_volume(volume)
    noise_dbz = float(params.get("noise_dbz_at_max_range", 1.5))
    seed = int(params.get("random_seed", 0))
    rng = np.random.default_rng(seed)
    R = out.shape[2]
    weights = np.linspace(0.0, 1.0, R, dtype=np.float32).reshape(1, 1, R)
    fields = {name: arr.copy() for name, arr in out.fields.items()}
    if "reflectivity" in fields:
        noise = rng.normal(0.0, noise_dbz, size=fields["reflectivity"].shape).astype(np.float32) * weights
        shifted = 0.15 * np.roll(fields["reflectivity"], 1, axis=1) + 0.70 * fields["reflectivity"] + 0.15 * np.roll(fields["reflectivity"], -1, axis=1)
        fields["reflectivity"] = ((1.0 - weights) * fields["reflectivity"] + weights * shifted + noise).astype(np.float32)
    truth = proxy_truth_mask(volume)
    return RadarMomentVolume(
        time_utc=out.time_utc,
        site_id=out.site_id,
        fields=fields,
        range_m=out.range_m,
        azimuth_deg=out.azimuth_deg,
        elevation_deg=out.elevation_deg,
        beam_height_m=out.beam_height_m,
        valid_mask=out.valid_mask,
        metadata={
            **dict(out.metadata),
            "label_mask": truth,
            "truth_source": "pre_range_degradation_proxy_or_label",
            "stressor_applied": {"type": "range_degradation", **dict(params)},
        },
    )


def apply_velocity_perturbation(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    out = _copy_volume(volume)
    sigma = float(params.get("velocity_noise_mps", 2.0))
    nyquist = params.get("nyquist_mps")
    seed = int(params.get("random_seed", 0))
    rng = np.random.default_rng(seed)
    fields = {name: arr.copy() for name, arr in out.fields.items()}
    if "radial_velocity" in fields:
        vel = fields["radial_velocity"] + rng.normal(0.0, sigma, size=fields["radial_velocity"].shape).astype(np.float32)
        if nyquist is not None:
            n = float(nyquist)
            vel = ((vel + n) % (2.0 * n)) - n
        fields["radial_velocity"] = vel.astype(np.float32)
    truth = proxy_truth_mask(volume)
    return RadarMomentVolume(
        time_utc=out.time_utc,
        site_id=out.site_id,
        fields=fields,
        range_m=out.range_m,
        azimuth_deg=out.azimuth_deg,
        elevation_deg=out.elevation_deg,
        beam_height_m=out.beam_height_m,
        valid_mask=out.valid_mask,
        metadata={
            **dict(out.metadata),
            "label_mask": truth,
            "truth_source": "pre_velocity_perturbation_proxy_or_label",
            "stressor_applied": {"type": "velocity_perturbation", **dict(params)},
        },
    )


def apply_reduced_cadence(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    stride = int(max(1, params.get("stride", 2)))
    sel = slice(0, volume.shape[0], stride)
    fields = {name: np.asarray(arr, dtype=np.float32)[sel].copy() for name, arr in volume.fields.items()}
    truth = proxy_truth_mask(volume)[sel].copy()
    valid = None if volume.valid_mask is None else np.asarray(volume.valid_mask, dtype=bool)[sel].copy()
    az = np.asarray(volume.azimuth_deg)
    el = np.asarray(volume.elevation_deg)
    return RadarMomentVolume(
        time_utc=tuple(volume.time_utc[sel]),
        site_id=volume.site_id,
        fields=fields,
        range_m=np.asarray(volume.range_m).copy(),
        azimuth_deg=(az[sel].copy() if az.shape == volume.shape[:2] else az.copy()),
        elevation_deg=(el[sel].copy() if el.shape == volume.shape[:2] else el.copy()),
        beam_height_m=(None if volume.beam_height_m is None else np.asarray(volume.beam_height_m).copy()),
        valid_mask=valid,
        metadata={
            **dict(volume.metadata),
            "label_mask": truth,
            "truth_source": "pre_reduced_cadence_proxy_or_label",
            "stressor_applied": {"type": "reduced_cadence", **dict(params)},
        },
    )


def apply_partial_occlusion(volume: RadarMomentVolume, params: Mapping[str, Any]) -> RadarMomentVolume:
    T = volume.shape[0]
    start_frac = float(params.get("start_fraction", 0.35))
    duration_frac = float(params.get("duration_fraction", 0.25))
    start = int(np.clip(round(start_frac * T), 0, max(T - 1, 0)))
    stop = int(np.clip(start + round(duration_frac * T), start + 1, T))
    out = _copy_volume(volume)
    indices = list(range(start, stop))
    fields = {name: arr.copy() for name, arr in out.fields.items()}
    for name, arr in fields.items():
        if name == "reflectivity":
            arr[indices, :, :] = -10.0
        elif name == "cross_correlation_ratio":
            arr[indices, :, :] = 0.98
        else:
            arr[indices, :, :] = 0.0
    valid = out.valid()
    valid[indices, :, :] = False
    truth = proxy_truth_mask(volume)
    return RadarMomentVolume(
        time_utc=out.time_utc,
        site_id=out.site_id,
        fields=fields,
        range_m=out.range_m,
        azimuth_deg=out.azimuth_deg,
        elevation_deg=out.elevation_deg,
        beam_height_m=out.beam_height_m,
        valid_mask=valid,
        metadata={
            **dict(out.metadata),
            "label_mask": truth,
            "truth_source": "pre_partial_occlusion_proxy_or_label",
            "stressor_applied": {"type": "partial_occlusion", "occluded_time_indices": indices, **dict(params)},
        },
    )


def apply_stressor(
    volume: RadarMomentVolume,
    *,
    stressor_type: str,
    params: Mapping[str, Any] | None = None,
    config: AeroTrackConfig | None = None,
) -> RadarMomentVolume:
    p = dict(params or {})
    stype = str(stressor_type or "none")
    if stype == "none":
        truth = proxy_truth_mask(volume, config=config)
        return _set_label_mask(_copy_volume(volume, metadata_extra={"stressor_applied": {"type": "none"}}), truth, truth_source="existing_or_proxy")
    if stype == "injection":
        use_event_injection = bool(
            p.get("event_scale", False)
            or str(p.get("mode", "")).lower() == "event"
            or "morphology" in p
            or "azimuth_width_bins" in p
            or "range_width_bins" in p
            or "duration_volumes" in p
        )
        if use_event_injection:
            injected = inject_bioscatter_event(
                volume,
                morphology=str(p.get("morphology", "localized_plume")),
                amplitude_dbz=float(p.get("amplitude_dbz", -5.0)),
                start_azimuth_idx=(None if "start_azimuth_idx" not in p else int(p["start_azimuth_idx"])),
                start_range_idx=(None if "start_range_idx" not in p else int(p["start_range_idx"])),
                delta_azimuth_per_t=float(p.get("delta_azimuth_per_t", 0.5)),
                delta_range_per_t=float(p.get("delta_range_per_t", 1.0)),
                azimuth_width_bins=int(p.get("azimuth_width_bins", 12)),
                range_width_bins=int(p.get("range_width_bins", 12)),
                duration_volumes=(None if "duration_volumes" not in p else int(p["duration_volumes"])),
                start_time_index=int(p.get("start_time_index", 0)),
                velocity_mps=float(p.get("velocity_mps", 8.0)),
                spectrum_width=float(p.get("spectrum_width", 2.0)),
                rhohv=float(p.get("rhohv", 0.58)),
                differential_reflectivity=float(p.get("differential_reflectivity", 1.4)),
                random_seed=(None if "random_seed" not in p else int(p["random_seed"])),
            )
        else:
            injected = inject_bioscatter_path(
                volume,
                amplitude_dbz=float(p.get("amplitude_dbz", 4.0)),
                start_azimuth_idx=int(p.get("start_azimuth_idx", 2)),
                start_range_idx=int(p.get("start_range_idx", 5)),
                delta_azimuth_per_t=float(p.get("delta_azimuth_per_t", 0.5)),
                delta_range_per_t=float(p.get("delta_range_per_t", 1.0)),
                velocity_mps=float(p.get("velocity_mps", 8.0)),
                spectrum_width=float(p.get("spectrum_width", 2.0)),
                rhohv=float(p.get("rhohv", 0.58)),
                differential_reflectivity=float(p.get("differential_reflectivity", 1.4)),
                neighborhood_radius=int(p.get("neighborhood_radius", 1)),
            )
        metadata = dict(injected.metadata)
        metadata["truth_source"] = "synthetic_injection"
        metadata["stressor_applied"] = {"type": "injection", **p}
        return RadarMomentVolume(
            time_utc=injected.time_utc,
            site_id=injected.site_id,
            fields=injected.fields,
            range_m=injected.range_m,
            azimuth_deg=injected.azimuth_deg,
            elevation_deg=injected.elevation_deg,
            beam_height_m=injected.beam_height_m,
            valid_mask=injected.valid_mask,
            metadata=metadata,
        )
    if stype == "dropout":
        if "manual_indices" in p:
            manual = {int(v) for v in p["manual_indices"]}
            out = apply_temporal_dropout(volume, {**p, "dropout_fraction": 0.0})
            fields = {name: arr.copy() for name, arr in out.fields.items()}
            for name, arr in fields.items():
                indices = sorted(idx for idx in manual if 0 <= idx < arr.shape[0])
                if name == "reflectivity":
                    arr[indices, :, :] = -10.0
                elif name == "cross_correlation_ratio":
                    arr[indices, :, :] = 0.98
                else:
                    arr[indices, :, :] = 0.0
            valid = out.valid()
            valid[sorted(idx for idx in manual if 0 <= idx < out.shape[0]), :, :] = False
            return RadarMomentVolume(
                time_utc=out.time_utc,
                site_id=out.site_id,
                fields=fields,
                range_m=out.range_m,
                azimuth_deg=out.azimuth_deg,
                elevation_deg=out.elevation_deg,
                beam_height_m=out.beam_height_m,
                valid_mask=valid,
                metadata={**dict(out.metadata), "stressor_applied": {"type": "dropout", **p}},
            )
        return apply_temporal_dropout(volume, p)
    if stype == "attenuation":
        return apply_attenuation(volume, p)
    if stype == "range_degradation":
        return apply_range_degradation(volume, p)
    if stype in {"sector_mask", "mixed_weather_mask"}:
        return apply_sector_mask(volume, p)
    if stype == "velocity_perturbation":
        return apply_velocity_perturbation(volume, p)
    if stype == "reduced_cadence":
        return apply_reduced_cadence(volume, p)
    if stype == "partial_occlusion":
        return apply_partial_occlusion(volume, p)
    raise ValueError(f"unsupported stressor_type: {stressor_type}")
