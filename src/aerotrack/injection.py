from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .baseline import fixed_threshold_bioscatter, naive_temporal_smoother
from .calibration import false_dropout_rate
from .pipeline import run_case
from .schemas import AeroTrackCase, AeroTrackConfig, RadarMomentVolume


def _dbz_to_linear(dbz: np.ndarray | float) -> np.ndarray:
    return np.power(10.0, np.asarray(dbz, dtype=np.float32) / 10.0).astype(np.float32)


def _linear_to_dbz(values: np.ndarray | float) -> np.ndarray:
    return (10.0 * np.log10(np.maximum(np.asarray(values, dtype=np.float32), 1e-12))).astype(np.float32)


def inject_bioscatter_path(
    volume: RadarMomentVolume,
    *,
    amplitude_dbz: float = 10.0,
    start_azimuth_idx: int = 2,
    start_range_idx: int = 5,
    delta_azimuth_per_t: float = 0.5,
    delta_range_per_t: float = 1.0,
    velocity_mps: float = 8.0,
    spectrum_width: float = 2.0,
    rhohv: float = 0.58,
    differential_reflectivity: float = 1.4,
    neighborhood_radius: int = 1,
) -> RadarMomentVolume:
    """Inject a known biological-like path into an existing moment volume.

    This gives AeroTrack a validation ladder rung with true labels while still
    using real or synthetic radar backgrounds.
    """

    fields = {str(k): np.asarray(v, dtype=np.float32).copy() for k, v in volume.fields.items()}
    shape = volume.shape
    T, A, R = shape

    reflectivity = fields.setdefault("reflectivity", np.full(shape, -10.0, dtype=np.float32))
    velocity = fields.setdefault("radial_velocity", np.zeros(shape, dtype=np.float32))
    width = fields.setdefault("spectrum_width", np.full(shape, 0.7, dtype=np.float32))
    corr = fields.setdefault("cross_correlation_ratio", np.full(shape, 0.98, dtype=np.float32))
    zdr = fields.setdefault("differential_reflectivity", np.zeros(shape, dtype=np.float32))
    label_mask = np.zeros(shape, dtype=bool)

    radius = int(max(0, neighborhood_radius))
    for t in range(T):
        a_center = int(round(float(start_azimuth_idx) + float(delta_azimuth_per_t) * t))
        r_center = int(round(float(start_range_idx) + float(delta_range_per_t) * t))
        if not (0 <= a_center < A and 0 <= r_center < R):
            continue
        a0, a1 = max(0, a_center - radius), min(A, a_center + radius + 1)
        r0, r1 = max(0, r_center - radius), min(R, r_center + radius + 1)
        reflectivity[t, a0:a1, r0:r1] = np.maximum(reflectivity[t, a0:a1, r0:r1], float(amplitude_dbz) * 0.35)
        reflectivity[t, a_center, r_center] = float(amplitude_dbz)
        velocity[t, a_center, r_center] = float(velocity_mps) + 0.15 * t
        width[t, a_center, r_center] = float(spectrum_width)
        corr[t, a_center, r_center] = float(rhohv)
        zdr[t, a_center, r_center] = float(differential_reflectivity)
        label_mask[t, a_center, r_center] = True

    metadata = dict(volume.metadata)
    metadata["label_mask"] = label_mask
    metadata["injection"] = {
        "amplitude_dbz": float(amplitude_dbz),
        "start_azimuth_idx": int(start_azimuth_idx),
        "start_range_idx": int(start_range_idx),
        "delta_azimuth_per_t": float(delta_azimuth_per_t),
        "delta_range_per_t": float(delta_range_per_t),
        "velocity_mps": float(velocity_mps),
        "spectrum_width": float(spectrum_width),
        "rhohv": float(rhohv),
    }
    return RadarMomentVolume(
        time_utc=volume.time_utc,
        site_id=volume.site_id,
        fields=fields,
        range_m=volume.range_m.copy(),
        azimuth_deg=volume.azimuth_deg.copy(),
        elevation_deg=volume.elevation_deg.copy(),
        beam_height_m=volume.beam_height_m.copy() if volume.beam_height_m is not None else None,
        valid_mask=volume.valid_mask.copy() if volume.valid_mask is not None else None,
        metadata=metadata,
    )


def _event_field(
    *,
    morphology: str,
    shape: tuple[int, int, int],
    start_time_index: int,
    duration_volumes: int,
    start_azimuth_idx: int,
    start_range_idx: int,
    delta_azimuth_per_t: float,
    delta_range_per_t: float,
    azimuth_width_bins: int,
    range_width_bins: int,
    amplitude_dbz: float,
) -> tuple[np.ndarray, np.ndarray]:
    T, A, R = shape
    bio_linear = np.zeros(shape, dtype=np.float32)
    label_mask = np.zeros(shape, dtype=bool)
    morphology = str(morphology or "localized_plume")
    t0 = int(np.clip(start_time_index, 0, max(T - 1, 0)))
    dur = int(np.clip(duration_volumes, 1, max(T - t0, 1)))
    az_width = max(1, int(round(azimuth_width_bins)))
    range_width = max(1, int(round(range_width_bins)))
    peak = _dbz_to_linear(float(amplitude_dbz)).astype(np.float32)

    az_idx = np.arange(A, dtype=np.float32).reshape(A, 1)
    range_idx = np.arange(R, dtype=np.float32).reshape(1, R)

    for t in range(t0, min(T, t0 + dur)):
        rel_t = float(t - t0)
        a_center = float(start_azimuth_idx) + float(delta_azimuth_per_t) * rel_t
        r_center = float(start_range_idx) + float(delta_range_per_t) * rel_t

        if morphology == "broad_front":
            curve = 0.35 * float(range_width) * np.sin(2.0 * np.pi * (az_idx / max(A, 1)) + 0.35 * rel_t)
            front_center = np.clip(r_center + curve, 0.0, float(max(R - 1, 0)))
            dr = (range_idx - front_center) / max(float(range_width), 1.0)
            footprint = np.abs(dr) <= 1.0
            weights = np.exp(-2.0 * np.square(dr)).astype(np.float32)
            weights *= (0.85 + 0.15 * np.cos(2.0 * np.pi * (az_idx / max(A, 1)) - 0.2 * rel_t)).astype(np.float32)
        elif morphology == "diffuse_layer":
            da = np.minimum(np.abs(az_idx - a_center), float(A) - np.abs(az_idx - a_center)) / max(float(az_width) * 2.5, 1.0)
            dr = (range_idx - np.clip(r_center, 0.0, float(max(R - 1, 0)))) / max(float(range_width), 1.0)
            dist2 = np.square(da) + np.square(dr)
            footprint = (da <= 1.0) & (np.abs(dr) <= 1.0)
            weights = np.exp(-1.1 * dist2).astype(np.float32)
        else:
            da = np.minimum(np.abs(az_idx - a_center), float(A) - np.abs(az_idx - a_center)) / max(float(az_width), 1.0)
            dr = (range_idx - np.clip(r_center, 0.0, float(max(R - 1, 0)))) / max(float(range_width), 1.0)
            dist2 = np.square(da) + np.square(dr)
            footprint = dist2 <= 1.0
            weights = np.exp(-2.0 * dist2).astype(np.float32)

        valid = footprint & np.isfinite(weights) & (weights > 0.05)
        bio_linear[t] = np.where(valid, peak * np.maximum(weights, 0.0), 0.0).astype(np.float32)
        label_mask[t] = valid

    return bio_linear, label_mask


def inject_bioscatter_event(
    volume: RadarMomentVolume,
    *,
    morphology: str = "localized_plume",
    amplitude_dbz: float = -5.0,
    start_azimuth_idx: int | None = None,
    start_range_idx: int | None = None,
    delta_azimuth_per_t: float = 0.5,
    delta_range_per_t: float = 1.0,
    azimuth_width_bins: int = 12,
    range_width_bins: int = 12,
    duration_volumes: int | None = None,
    start_time_index: int = 0,
    velocity_mps: float = 8.0,
    spectrum_width: float = 2.0,
    rhohv: float = 0.58,
    differential_reflectivity: float = 1.4,
    moment_mode: str = "full",
    random_seed: int | None = None,
) -> RadarMomentVolume:
    """Inject an event-scale biological echo into an existing moment volume.

    The injected field is additive in linear reflectivity. Doppler velocity and
    spectrum width are mixed by reflectivity contribution, while dual-pol fields
    are nudged conservatively toward biological-like values only inside the
    injected footprint. The returned ``label_mask`` covers the full injected
    event footprint, not just a centerline.
    """

    fields = {str(k): np.asarray(v, dtype=np.float32).copy() for k, v in volume.fields.items()}
    shape = volume.shape
    T, A, R = shape
    mode_aliases = {
        "full": "full",
        "full_current": "full",
        "current": "full",
        "reflectivity_velocity": "reflectivity_velocity",
        "reflectivity+velocity": "reflectivity_velocity",
        "reflectivity_velocity_only": "reflectivity_velocity",
        "reflectivity_only": "reflectivity_only",
        "reflectivity": "reflectivity_only",
    }
    normalized_mode = mode_aliases.get(str(moment_mode).strip().lower())
    if normalized_mode is None:
        raise ValueError(
            "moment_mode must be one of: full, full_current, "
            "reflectivity_velocity, reflectivity_only"
        )
    rng = np.random.default_rng(0 if random_seed is None else int(random_seed))
    start_az = int(start_azimuth_idx if start_azimuth_idx is not None else rng.integers(max(1, A // 4), max(2, 3 * A // 4)))
    start_range = int(start_range_idx if start_range_idx is not None else rng.integers(max(1, R // 5), max(2, 3 * R // 5)))
    duration = int(duration_volumes if duration_volumes is not None else max(1, T - int(start_time_index)))

    reflectivity = fields.setdefault("reflectivity", np.full(shape, -10.0, dtype=np.float32))

    z_bg = _dbz_to_linear(np.nan_to_num(reflectivity, nan=-30.0, posinf=60.0, neginf=-30.0))
    z_bio, label_mask = _event_field(
        morphology=morphology,
        shape=shape,
        start_time_index=int(start_time_index),
        duration_volumes=duration,
        start_azimuth_idx=int(np.clip(start_az, 0, max(A - 1, 0))),
        start_range_idx=int(np.clip(start_range, 0, max(R - 1, 0))),
        delta_azimuth_per_t=float(delta_azimuth_per_t),
        delta_range_per_t=float(delta_range_per_t),
        azimuth_width_bins=int(azimuth_width_bins),
        range_width_bins=int(range_width_bins),
        amplitude_dbz=float(amplitude_dbz),
    )
    z_total = z_bg + z_bio
    bio_weight = np.divide(z_bio, z_total, out=np.zeros_like(z_bio, dtype=np.float32), where=z_total > 0.0)

    fields["reflectivity"] = _linear_to_dbz(z_total)
    if normalized_mode in {"reflectivity_velocity", "full"}:
        velocity = fields.setdefault("radial_velocity", np.zeros(shape, dtype=np.float32))
        v_bio = float(velocity_mps)
        fields["radial_velocity"] = np.divide(
            z_bg * velocity + z_bio * v_bio,
            z_total,
            out=velocity.copy(),
            where=z_total > 0.0,
        ).astype(np.float32)

    if normalized_mode == "full":
        velocity = fields.setdefault("radial_velocity", np.zeros(shape, dtype=np.float32))
        width = fields.setdefault("spectrum_width", np.full(shape, 0.7, dtype=np.float32))
        corr = fields.setdefault("cross_correlation_ratio", np.full(shape, 0.98, dtype=np.float32))
        zdr = fields.setdefault("differential_reflectivity", np.zeros(shape, dtype=np.float32))
        v_bio = float(velocity_mps)
        v_total = fields["radial_velocity"]
        w_bio = float(spectrum_width)
        width_var = np.divide(
            z_bg * (np.square(width) + np.square(velocity - v_total))
            + z_bio * (w_bio**2 + np.square(v_bio - v_total)),
            z_total,
            out=np.square(width).astype(np.float32),
            where=z_total > 0.0,
        )
        fields["spectrum_width"] = np.sqrt(np.maximum(width_var, 0.0)).astype(np.float32)
        fields["cross_correlation_ratio"] = ((1.0 - bio_weight) * corr + bio_weight * float(rhohv)).astype(np.float32)
        fields["differential_reflectivity"] = (
            (1.0 - bio_weight) * zdr + bio_weight * float(differential_reflectivity)
        ).astype(np.float32)

    metadata = dict(volume.metadata)
    metadata["label_mask"] = label_mask
    metadata["injection"] = {
        "mode": "event",
        "morphology": str(morphology),
        "amplitude_dbz": float(amplitude_dbz),
        "start_time_index": int(start_time_index),
        "duration_volumes": int(duration),
        "start_azimuth_idx": int(start_az),
        "start_range_idx": int(start_range),
        "delta_azimuth_per_t": float(delta_azimuth_per_t),
        "delta_range_per_t": float(delta_range_per_t),
        "azimuth_width_bins": int(azimuth_width_bins),
        "range_width_bins": int(range_width_bins),
        "velocity_mps": float(velocity_mps),
        "spectrum_width": float(spectrum_width),
        "rhohv": float(rhohv),
        "differential_reflectivity": float(differential_reflectivity),
        "moment_mode": normalized_mode,
        "truth_cell_count": int(label_mask.sum()),
    }
    return RadarMomentVolume(
        time_utc=volume.time_utc,
        site_id=volume.site_id,
        fields=fields,
        range_m=volume.range_m.copy(),
        azimuth_deg=volume.azimuth_deg.copy(),
        elevation_deg=volume.elevation_deg.copy(),
        beam_height_m=volume.beam_height_m.copy() if volume.beam_height_m is not None else None,
        valid_mask=volume.valid_mask.copy() if volume.valid_mask is not None else None,
        metadata=metadata,
    )


def _cell_metrics(p_bio: np.ndarray, label_mask: np.ndarray, *, threshold: float) -> dict[str, Any]:
    y = np.asarray(label_mask, dtype=bool)
    p = np.asarray(p_bio, dtype=np.float32)
    if p.shape != y.shape:
        raise ValueError("p_bio and label_mask must have matching shape")
    pos = p[y]
    neg = p[~y]
    return {
        "pd_cell": float(np.mean(pos >= float(threshold))) if pos.size else 0.0,
        "false_event_rate_cell": float(np.mean(neg >= float(threshold))) if neg.size else 0.0,
        "false_dropout_rate": false_dropout_rate(p, y, threshold=threshold),
        "max_score": float(np.max(p)) if p.size else 0.0,
        "mean_score": float(np.mean(p)) if p.size else 0.0,
    }


def evaluate_injection_methods(
    volume: RadarMomentVolume,
    *,
    config: AeroTrackConfig | None = None,
    case: AeroTrackCase | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or AeroTrackConfig()
    label_mask = np.asarray(volume.metadata.get("label_mask"), dtype=bool)
    if label_mask.shape != volume.shape:
        raise ValueError("volume metadata must include a label_mask matching the volume shape")

    baseline = fixed_threshold_bioscatter(volume, config)
    smoothed = naive_temporal_smoother(baseline.p_bio, alpha=config.smoothing_alpha)
    case_obj = (
        case
        if isinstance(case, AeroTrackCase)
        else AeroTrackCase.from_mapping(
            case
            or {
                "case_id": "injection_smoke",
                "site_id": volume.site_id,
                "category": "synthetic_injection",
                "label_policy": "synthetic_cell_mask",
            }
        )
    )
    temporal = run_case(case_obj, config, volume=volume)

    return {
        "case": case_obj.as_dict(),
        "config_hash": config.stable_hash(),
        "threshold": float(config.bio_threshold),
        "methods": {
            "fixed_threshold": _cell_metrics(baseline.p_bio, label_mask, threshold=config.bio_threshold),
            "naive_smoother": _cell_metrics(smoothed, label_mask, threshold=config.bio_threshold),
            "aerotrack_temporal": _cell_metrics(
                temporal.posterior.p_bio,
                label_mask,
                threshold=config.bio_threshold,
            ),
        },
        "temporal_summary": temporal.as_dict(),
    }
