from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable, Mapping

import numpy as np

from .baseline import fixed_threshold_bioscatter, naive_temporal_smoother
from .calibration import false_dropout_rate, threshold_at_false_event_rate
from .injection import inject_bioscatter_path
from .pipeline import run_case
from .schemas import AeroTrackCase, AeroTrackConfig, RadarMomentVolume


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"array_shape": list(value.shape), "array_dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def limit_volume_grid(
    volume: RadarMomentVolume,
    *,
    max_times: int | None = None,
    max_azimuth: int | None = None,
    max_range: int | None = None,
    azimuth_stride: int = 1,
    range_stride: int = 1,
) -> RadarMomentVolume:
    """Return a deterministic bounded grid view for smoke benchmarks."""

    T, A, R = volume.shape
    t_stop = T if max_times is None else min(T, int(max(1, max_times)))
    a_stop = A if max_azimuth is None else min(A, int(max(1, max_azimuth)))
    r_stop = R if max_range is None else min(R, int(max(1, max_range)))
    a_stride = int(max(1, azimuth_stride))
    r_stride = int(max(1, range_stride))
    t_sel = slice(0, t_stop)
    a_sel = slice(0, a_stop, a_stride)
    r_sel = slice(0, r_stop, r_stride)

    fields = {
        str(name): np.asarray(values, dtype=np.float32)[t_sel, a_sel, r_sel].copy()
        for name, values in volume.fields.items()
    }
    range_m = np.asarray(volume.range_m, dtype=np.float32)[r_sel].copy()

    azimuth = np.asarray(volume.azimuth_deg, dtype=np.float32)
    if azimuth.shape == (A,):
        azimuth_deg = azimuth[a_sel].copy()
    elif azimuth.shape == (T, A):
        azimuth_deg = azimuth[t_sel, a_sel].copy()
    else:
        azimuth_deg = azimuth.copy()

    elevation = np.asarray(volume.elevation_deg, dtype=np.float32)
    if elevation.shape == ():
        elevation_deg = elevation.copy()
    elif elevation.shape == (A,):
        elevation_deg = elevation[a_sel].copy()
    elif elevation.shape == (T, A):
        elevation_deg = elevation[t_sel, a_sel].copy()
    else:
        elevation_deg = elevation.copy()

    beam_height = None
    if volume.beam_height_m is not None:
        bh = np.asarray(volume.beam_height_m, dtype=np.float32)
        if bh.shape == (R,):
            beam_height = bh[r_sel].copy()
        elif bh.shape == (A, R):
            beam_height = bh[a_sel, r_sel].copy()
        elif bh.shape == volume.shape:
            beam_height = bh[t_sel, a_sel, r_sel].copy()

    valid_mask = None
    if volume.valid_mask is not None:
        valid_mask = np.asarray(volume.valid_mask, dtype=bool)[t_sel, a_sel, r_sel].copy()

    metadata = dict(volume.metadata)
    if "label_mask" in metadata:
        metadata["label_mask"] = np.asarray(metadata["label_mask"], dtype=bool)[t_sel, a_sel, r_sel].copy()
    metadata["grid_limit"] = {
        "original_shape": list(volume.shape),
        "limited_shape": list(next(iter(fields.values())).shape),
        "max_times": max_times,
        "max_azimuth": max_azimuth,
        "max_range": max_range,
        "azimuth_stride": a_stride,
        "range_stride": r_stride,
    }
    return RadarMomentVolume(
        time_utc=volume.time_utc[t_sel],
        site_id=volume.site_id,
        fields=fields,
        range_m=range_m,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        beam_height_m=beam_height,
        valid_mask=valid_mask,
        metadata=metadata,
    )


def method_probability_maps(
    volume: RadarMomentVolume,
    *,
    config: AeroTrackConfig | None = None,
    case: AeroTrackCase | Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cfg = config or AeroTrackConfig()
    baseline = fixed_threshold_bioscatter(volume, cfg)
    smoothed = naive_temporal_smoother(baseline.p_bio, alpha=cfg.smoothing_alpha)
    case_obj = (
        case
        if isinstance(case, AeroTrackCase)
        else AeroTrackCase.from_mapping(
            case
            or {
                "case_id": "validation_volume",
                "site_id": volume.site_id,
                "category": "validation",
                "label_policy": "unlabeled",
            }
        )
    )
    temporal = run_case(case_obj, cfg, volume=volume)
    bio_mass = float(np.sum(temporal.posterior.p_bio))
    denom = max(bio_mass, 1e-9)
    maps = {
        "fixed_threshold": baseline.p_bio,
        "naive_smoother": smoothed,
        "aerotrack_temporal": temporal.posterior.p_bio,
    }
    return maps, {
        "temporal_summary": temporal.as_dict(),
        "class_mass_summary": {
            "bio_mass": bio_mass,
            "bird_mass_fraction_of_bio": float(np.sum(temporal.posterior.p_bird) / denom),
            "insect_mass_fraction_of_bio": float(np.sum(temporal.posterior.p_insect) / denom),
            "uncertain_mass_fraction_of_bio": float(np.sum(temporal.posterior.p_uncertain) / denom),
            "weather_mean": float(np.mean(temporal.posterior.p_weather_or_clutter)),
        },
    }


def calibrate_thresholds_from_background(
    method_maps: Mapping[str, np.ndarray],
    *,
    false_event_rates: Iterable[float],
) -> dict[str, dict[str, float]]:
    thresholds: dict[str, dict[str, float]] = {}
    for method, scores in method_maps.items():
        thresholds[str(method)] = {}
        flat = np.asarray(scores, dtype=np.float32).reshape(-1)
        for target in false_event_rates:
            thresholds[str(method)][str(float(target))] = threshold_at_false_event_rate(flat, float(target))
    return thresholds


def metrics_for_scores(
    scores: np.ndarray,
    label_mask: np.ndarray,
    *,
    threshold: float,
    background_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    p = np.asarray(scores, dtype=np.float32)
    y = np.asarray(label_mask, dtype=bool)
    if p.shape != y.shape:
        raise ValueError("scores and label_mask must have matching shape")
    pos = p[y]
    injected_neg = p[~y]
    bg = np.asarray(background_scores, dtype=np.float32).reshape(-1) if background_scores is not None else injected_neg
    tau = float(threshold)
    return {
        "threshold": tau,
        "num_positive_cells": int(pos.size),
        "num_injected_negative_cells": int(injected_neg.size),
        "num_background_cells": int(bg.size),
        "pd_cell": float(np.mean(pos >= tau)) if pos.size else 0.0,
        "false_event_rate_injected_non_label": float(np.mean(injected_neg >= tau)) if injected_neg.size else 0.0,
        "false_event_rate_background": float(np.mean(bg >= tau)) if bg.size else 0.0,
        "false_dropout_rate": false_dropout_rate(p, y, threshold=tau),
        "positive_mean_score": float(np.mean(pos)) if pos.size else 0.0,
        "background_mean_score": float(np.mean(bg)) if bg.size else 0.0,
        "max_score": float(np.max(p)) if p.size else 0.0,
    }


def run_injection_amplitude_sweep(
    background: RadarMomentVolume,
    *,
    amplitudes_dbz: Iterable[float],
    config: AeroTrackConfig | None = None,
    case: AeroTrackCase | Mapping[str, Any] | None = None,
    calibration_background: RadarMomentVolume | None = None,
    calibration_case: AeroTrackCase | Mapping[str, Any] | None = None,
    false_event_rates: Iterable[float] = (0.01, 0.05, 0.10),
    start_azimuth_idx: int = 2,
    start_range_idx: int = 5,
    delta_azimuth_per_t: float = 0.5,
    delta_range_per_t: float = 1.0,
) -> dict[str, Any]:
    cfg = config or AeroTrackConfig()
    amplitudes = tuple(float(value) for value in amplitudes_dbz)
    case_obj = (
        case
        if isinstance(case, AeroTrackCase)
        else AeroTrackCase.from_mapping(
            case
            or {
                "case_id": "amplitude_sweep",
                "site_id": background.site_id,
                "category": "validation_sweep",
                "label_policy": "synthetic_cell_mask_on_background",
            }
        )
    )
    calibration_volume = calibration_background if calibration_background is not None else background
    if calibration_case is None and calibration_background is None:
        calibration_case_obj = case_obj
    elif isinstance(calibration_case, AeroTrackCase):
        calibration_case_obj = calibration_case
    else:
        calibration_case_obj = AeroTrackCase.from_mapping(
            calibration_case
            or {
                **case_obj.as_dict(),
                "case_id": f"{case_obj.case_id}_calibration_background",
                "label_policy": "unlabeled_h0_calibration",
            }
        )
    calibration_maps, calibration_debug = method_probability_maps(
        calibration_volume,
        config=cfg,
        case=calibration_case_obj,
    )
    target_maps, target_debug = (
        method_probability_maps(background, config=cfg, case=case_obj)
        if calibration_background is not None
        else (calibration_maps, calibration_debug)
    )
    targets = tuple(float(rate) for rate in false_event_rates)
    calibrated_thresholds = calibrate_thresholds_from_background(calibration_maps, false_event_rates=targets)

    calibration_rows: list[dict[str, Any]] = []
    for method, scores in calibration_maps.items():
        flat = np.asarray(scores, dtype=np.float32).reshape(-1)
        for target in targets:
            tau = calibrated_thresholds[method][str(float(target))]
            calibration_rows.append(
                {
                    "method": method,
                    "target_false_event_rate": float(target),
                    "threshold": float(tau),
                    "observed_false_event_rate": float(np.mean(flat >= float(tau))) if flat.size else 0.0,
                    "mean_score": float(np.mean(flat)) if flat.size else 0.0,
                    "max_score": float(np.max(flat)) if flat.size else 0.0,
                }
            )

    target_background_rows: list[dict[str, Any]] = []
    for method, scores in target_maps.items():
        flat = np.asarray(scores, dtype=np.float32).reshape(-1)
        for target in targets:
            tau = calibrated_thresholds[method][str(float(target))]
            target_background_rows.append(
                {
                    "method": method,
                    "target_false_event_rate": float(target),
                    "threshold": float(tau),
                    "observed_target_background_rate": float(np.mean(flat >= float(tau))) if flat.size else 0.0,
                    "mean_score": float(np.mean(flat)) if flat.size else 0.0,
                    "max_score": float(np.max(flat)) if flat.size else 0.0,
                }
            )

    sweep_rows: list[dict[str, Any]] = []
    for amplitude in amplitudes:
        injected = inject_bioscatter_path(
            background,
            amplitude_dbz=float(amplitude),
            start_azimuth_idx=start_azimuth_idx,
            start_range_idx=start_range_idx,
            delta_azimuth_per_t=delta_azimuth_per_t,
            delta_range_per_t=delta_range_per_t,
        )
        label_mask = np.asarray(injected.metadata["label_mask"], dtype=bool)
        injection_case = replace(
            case_obj,
            category=f"{case_obj.category}_amplitude_sweep",
            label_policy="synthetic_cell_mask_on_background",
        )
        injected_maps, _ = method_probability_maps(injected, config=cfg, case=injection_case)
        for method, scores in injected_maps.items():
            for target in targets:
                tau = calibrated_thresholds[method][str(float(target))]
                metrics = metrics_for_scores(
                    scores,
                    label_mask,
                    threshold=tau,
                    background_scores=calibration_maps[method],
                )
                sweep_rows.append(
                    {
                        "amplitude_dbz": float(amplitude),
                        "method": method,
                        "target_false_event_rate": float(target),
                        **metrics,
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    for amplitude in amplitudes:
        for target in targets:
            keyed = {
                row["method"]: row
                for row in sweep_rows
                if row["amplitude_dbz"] == float(amplitude) and row["target_false_event_rate"] == float(target)
            }
            temporal = keyed.get("aerotrack_temporal")
            fixed = keyed.get("fixed_threshold")
            naive = keyed.get("naive_smoother")
            if temporal is None:
                continue
            summary_rows.append(
                {
                    "amplitude_dbz": float(amplitude),
                    "target_false_event_rate": float(target),
                    "temporal_pd_cell": float(temporal["pd_cell"]),
                    "fixed_pd_cell": float(fixed["pd_cell"]) if fixed else None,
                    "naive_pd_cell": float(naive["pd_cell"]) if naive else None,
                    "temporal_pd_lift_vs_fixed": (
                        float(temporal["pd_cell"]) - float(fixed["pd_cell"]) if fixed else None
                    ),
                    "temporal_dropout_reduction_vs_fixed": (
                        float(fixed["false_dropout_rate"]) - float(temporal["false_dropout_rate"]) if fixed else None
                    ),
                    "temporal_false_event_rate_background": float(temporal["false_event_rate_background"]),
                }
            )

    return {
        "case": case_obj.as_dict(),
        "config_hash": cfg.stable_hash(),
        "background_summary": background.summary_dict(),
        "background_metadata": _json_safe(dict(background.metadata)),
        "calibration_case": calibration_case_obj.as_dict(),
        "calibration_background_summary": calibration_volume.summary_dict(),
        "calibration_background_metadata": _json_safe(dict(calibration_volume.metadata)),
        "calibration_targets": list(targets),
        "calibrated_thresholds": calibrated_thresholds,
        "background_rows": calibration_rows,
        "calibration_rows": calibration_rows,
        "target_background_rows": target_background_rows,
        "sweep_rows": sweep_rows,
        "summary_rows": summary_rows,
        "background_debug": calibration_debug,
        "calibration_debug": calibration_debug,
        "target_background_debug": target_debug,
    }
