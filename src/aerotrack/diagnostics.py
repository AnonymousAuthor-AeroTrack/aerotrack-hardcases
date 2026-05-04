from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from .schemas import AeroTrackCase, AeroTrackConfig, RadarMomentVolume
from .validation import (
    _json_safe,
    calibrate_thresholds_from_background,
    method_probability_maps,
)


def _case_obj(case: AeroTrackCase | Mapping[str, Any] | None, volume: RadarMomentVolume, case_id: str) -> AeroTrackCase:
    if isinstance(case, AeroTrackCase):
        return case
    return AeroTrackCase.from_mapping(
        case
        or {
            "case_id": case_id,
            "site_id": volume.site_id,
            "category": "diagnostic",
            "label_policy": "unlabeled",
        }
    )


def _finite(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    return arr[np.isfinite(arr)]


def distribution_summary(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    finite = arr[np.isfinite(arr)]
    row: dict[str, Any] = {
        "num_cells": int(arr.size),
        "num_finite": int(finite.size),
        "finite_fraction": float(finite.size / arr.size) if arr.size else 0.0,
    }
    if finite.size == 0:
        row.update(
            {
                "min": None,
                "q01": None,
                "q05": None,
                "q25": None,
                "q50": None,
                "q75": None,
                "q95": None,
                "q99": None,
                "max": None,
                "mean": None,
                "std": None,
            }
        )
        return row
    q = np.quantile(finite, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    row.update(
        {
            "min": float(q[0]),
            "q01": float(q[1]),
            "q05": float(q[2]),
            "q25": float(q[3]),
            "q50": float(q[4]),
            "q75": float(q[5]),
            "q95": float(q[6]),
            "q99": float(q[7]),
            "max": float(q[8]),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
        }
    )
    return row


def moment_summary_rows(volume: RadarMomentVolume, *, role: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in volume.field_names:
        rows.append({"role": role, "field": field, **distribution_summary(volume.field(field))})
    return rows


def score_summary_rows(method_maps: Mapping[str, np.ndarray], *, role: str) -> list[dict[str, Any]]:
    return [
        {"role": role, "method": method, **distribution_summary(scores)}
        for method, scores in method_maps.items()
    ]


def score_histogram_rows(
    method_maps: Mapping[str, np.ndarray],
    *,
    role: str,
    bins: int = 20,
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, int(max(1, bins)) + 1)
    rows: list[dict[str, Any]] = []
    for method, scores in method_maps.items():
        finite = np.clip(_finite(scores), 0.0, 1.0)
        counts, _ = np.histogram(finite, bins=edges)
        total = int(finite.size)
        for idx, count in enumerate(counts):
            rows.append(
                {
                    "role": role,
                    "method": method,
                    "bin_lower": float(edges[idx]),
                    "bin_upper": float(edges[idx + 1]),
                    "count": int(count),
                    "fraction": float(count / total) if total else 0.0,
                }
            )
    return rows


def threshold_exceedance_rows(
    *,
    target_maps: Mapping[str, np.ndarray],
    calibration_maps: Mapping[str, np.ndarray],
    calibrated_thresholds: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, target_scores in target_maps.items():
        target_flat = np.asarray(target_scores, dtype=np.float32).reshape(-1)
        calibration_flat = np.asarray(calibration_maps[method], dtype=np.float32).reshape(-1)
        for target_rate, threshold in calibrated_thresholds[method].items():
            tau = float(threshold)
            calibration_rate = float(np.mean(calibration_flat >= tau)) if calibration_flat.size else 0.0
            target_observed = float(np.mean(target_flat >= tau)) if target_flat.size else 0.0
            rows.append(
                {
                    "method": method,
                    "target_false_event_rate": float(target_rate),
                    "threshold": tau,
                    "calibration_observed_rate": calibration_rate,
                    "target_observed_rate": target_observed,
                    "target_to_calibration_rate_ratio": (
                        float(target_observed / calibration_rate) if calibration_rate > 0.0 else None
                    ),
                }
            )
    return rows


def _first_row(rows: Iterable[Mapping[str, Any]], **matches: Any) -> Mapping[str, Any] | None:
    for row in rows:
        if all(row.get(key) == value for key, value in matches.items()):
            return row
    return None


def _rows(rows: Iterable[Mapping[str, Any]], **matches: Any) -> list[Mapping[str, Any]]:
    return [row for row in rows if all(row.get(key) == value for key, value in matches.items())]


def _mean(values: Iterable[float]) -> float:
    vals = [float(value) for value in values]
    return float(np.mean(vals)) if vals else 0.0


def _min(values: Iterable[float]) -> float:
    vals = [float(value) for value in values]
    return float(np.min(vals)) if vals else 0.0


def assess_case_diagnostics(report: Mapping[str, Any], *, method: str = "aerotrack_temporal") -> dict[str, Any]:
    """Convert diagnostics tables into a conservative case-level decision."""

    targets = tuple(float(value) for value in report.get("calibration_targets", (0.01,)))
    primary_target = min(targets) if targets else 0.01
    exceedance = _first_row(
        report.get("threshold_exceedance_rows", ()),
        method=method,
        target_false_event_rate=primary_target,
    )
    if exceedance is None:
        return {
            "decision": "insufficient_diagnostics",
            "confidence": "low",
            "taxon_hint": "unknown",
            "primary_method": method,
            "primary_target_false_event_rate": primary_target,
            "evidence": [{"name": "missing_exceedance_row", "value": True}],
            "recommended_next_step": "rerun diagnostics with threshold exceedance rows enabled",
        }

    target_rate = float(exceedance.get("target_observed_rate", 0.0))
    calibration_rate = float(exceedance.get("calibration_observed_rate", 0.0))
    ratio_value = exceedance.get("target_to_calibration_rate_ratio")
    ratio = float(ratio_value) if ratio_value is not None else 0.0

    alert_rows = report.get("alert_moment_summary_rows", ())
    rhohv = _first_row(
        alert_rows,
        role="target",
        method=method,
        population="alert",
        field="cross_correlation_ratio",
        target_false_event_rate=primary_target,
    )
    reflectivity = _first_row(
        alert_rows,
        role="target",
        method=method,
        population="alert",
        field="reflectivity",
        target_false_event_rate=primary_target,
    )
    spectrum_width = _first_row(
        alert_rows,
        role="target",
        method=method,
        population="alert",
        field="spectrum_width",
        target_false_event_rate=primary_target,
    )
    zdr = _first_row(
        alert_rows,
        role="target",
        method=method,
        population="alert",
        field="differential_reflectivity",
        target_false_event_rate=primary_target,
    )

    rhohv_median = float(rhohv.get("q50", 1.0)) if rhohv else 1.0
    rhohv_q75 = float(rhohv.get("q75", 1.0)) if rhohv else 1.0
    reflectivity_median = float(reflectivity.get("q50", -99.0)) if reflectivity else -99.0
    reflectivity_q95 = float(reflectivity.get("q95", -99.0)) if reflectivity else -99.0
    spectrum_width_median = float(spectrum_width.get("q50", 0.0)) if spectrum_width else 0.0
    zdr_median = float(zdr.get("q50", 0.0)) if zdr else 0.0

    time_alerts = _rows(
        report.get("alert_time_rows", ()),
        role="target",
        method=method,
        target_false_event_rate=primary_target,
    )
    azimuth_alerts = _rows(
        report.get("alert_azimuth_rows", ()),
        role="target",
        method=method,
        target_false_event_rate=primary_target,
    )
    range_alerts = _rows(
        report.get("alert_range_rows", ()),
        role="target",
        method=method,
        target_false_event_rate=primary_target,
    )
    time_min_alert = _min(row["alert_fraction"] for row in time_alerts)
    azimuth_mean_alert = _mean(row["alert_fraction"] for row in azimuth_alerts)
    range_mean_alert = _mean(row["alert_fraction"] for row in range_alerts)
    broad_signal = time_min_alert >= 0.20 and azimuth_mean_alert >= 0.30 and range_mean_alert >= 0.30

    class_summary = dict(report.get("target_debug", {}).get("class_mass_summary", {}))
    bird_ratio = float(class_summary.get("bird_mass_fraction_of_bio", 0.0))
    insect_ratio = float(class_summary.get("insect_mass_fraction_of_bio", 0.0))
    uncertain_ratio = float(class_summary.get("uncertain_mass_fraction_of_bio", 1.0))
    weather_mean = float(class_summary.get("weather_mean", 0.0))

    strong_target_shift = target_rate >= max(0.20, calibration_rate * 5.0) and ratio >= 5.0
    weather_like = rhohv_median >= 0.90 and rhohv_q75 >= 0.95 and reflectivity_median >= 15.0
    bio_like_moments = rhohv_median <= 0.85 and 0.0 <= reflectivity_median <= 25.0 and weather_mean < 0.25
    range_artifact_like = target_rate >= 0.20 and range_mean_alert < 0.20 and azimuth_mean_alert >= 0.30
    target_control_like = target_rate < max(0.05, calibration_rate * 3.0) or ratio < 3.0

    if strong_target_shift and bio_like_moments and broad_signal:
        decision = "probable_broad_bioscatter_event"
        confidence = "medium_high"
        next_step = "treat this case as a positive biological candidate; do not use it as H0 calibration"
    elif strong_target_shift and weather_like:
        decision = "likely_weather_contamination"
        confidence = "medium"
        next_step = "tighten weather masking and verify against meteorological products"
    elif range_artifact_like:
        decision = "likely_range_or_geometry_artifact"
        confidence = "medium"
        next_step = "add range and beam-height reliability penalties before using this case"
    elif target_control_like:
        decision = "control_like_or_no_strong_event"
        confidence = "medium"
        next_step = "keep this case in the H0/control pool unless external evidence suggests otherwise"
    elif strong_target_shift and bio_like_moments:
        decision = "probable_localized_bioscatter_event"
        confidence = "medium"
        next_step = "inspect spatial structure and event tracks before using as a benchmark positive"
    else:
        decision = "mixed_or_uncertain_review_required"
        confidence = "low"
        next_step = "review plots and add external weather/biology context before labeling"

    if bird_ratio >= 0.50 and bird_ratio > insect_ratio and uncertain_ratio < 0.50:
        taxon_hint = "bird_leaning_not_species_level"
    elif insect_ratio >= 0.50 and insect_ratio > bird_ratio and uncertain_ratio < 0.50:
        taxon_hint = "insect_leaning_not_species_level"
    else:
        taxon_hint = "taxon_ambiguous"

    evidence = [
        {
            "name": "target_exceedance_at_calibrated_operating_point",
            "value": target_rate,
            "interpretation": "target fraction above H0-calibrated threshold",
        },
        {
            "name": "target_to_calibration_exceedance_ratio",
            "value": ratio,
            "interpretation": "how different the target is from the control background",
        },
        {
            "name": "alert_rhohv_median",
            "value": rhohv_median,
            "interpretation": "lower values are less precipitation-like",
        },
        {
            "name": "alert_reflectivity_median_dbz",
            "value": reflectivity_median,
            "interpretation": "moderate values with low rhoHV are bioscatter-compatible",
        },
        {
            "name": "alert_reflectivity_q95_dbz",
            "value": reflectivity_q95,
            "interpretation": "high values would increase weather/clutter concern",
        },
        {
            "name": "alert_spectrum_width_median",
            "value": spectrum_width_median,
            "interpretation": "velocity spread context for biological ambiguity",
        },
        {
            "name": "alert_zdr_median",
            "value": zdr_median,
            "interpretation": "shape/polarimetric context, not a species identifier",
        },
        {
            "name": "min_time_alert_fraction",
            "value": time_min_alert,
            "interpretation": "temporal persistence across volumes",
        },
        {
            "name": "mean_azimuth_band_alert_fraction",
            "value": azimuth_mean_alert,
            "interpretation": "azimuthal breadth; broad values argue against a narrow clutter artifact",
        },
        {
            "name": "mean_range_band_alert_fraction",
            "value": range_mean_alert,
            "interpretation": "range breadth; broad values argue against a single range artifact",
        },
        {
            "name": "bird_mass_fraction_of_bio",
            "value": bird_ratio,
            "interpretation": "GMM prior only; not species-level evidence",
        },
        {
            "name": "insect_mass_fraction_of_bio",
            "value": insect_ratio,
            "interpretation": "GMM prior only; not species-level evidence",
        },
        {
            "name": "uncertain_mass_fraction_of_bio",
            "value": uncertain_ratio,
            "interpretation": "taxon ambiguity remaining in the current mixture model",
        },
    ]

    return {
        "decision": decision,
        "confidence": confidence,
        "taxon_hint": taxon_hint,
        "primary_method": method,
        "primary_target_false_event_rate": primary_target,
        "recommended_next_step": next_step,
        "scores": {
            "target_observed_rate": target_rate,
            "calibration_observed_rate": calibration_rate,
            "target_to_calibration_rate_ratio": ratio,
            "alert_rhohv_median": rhohv_median,
            "alert_reflectivity_median_dbz": reflectivity_median,
            "alert_reflectivity_q95_dbz": reflectivity_q95,
            "alert_spectrum_width_median": spectrum_width_median,
            "alert_zdr_median": zdr_median,
            "min_time_alert_fraction": time_min_alert,
            "mean_azimuth_band_alert_fraction": azimuth_mean_alert,
            "mean_range_band_alert_fraction": range_mean_alert,
            "bird_mass_fraction_of_bio": bird_ratio,
            "insect_mass_fraction_of_bio": insect_ratio,
            "uncertain_mass_fraction_of_bio": uncertain_ratio,
            "weather_mean": weather_mean,
        },
        "evidence": evidence,
    }


def alert_time_rows(
    volume: RadarMomentVolume,
    method_maps: Mapping[str, np.ndarray],
    calibrated_thresholds: Mapping[str, Mapping[str, float]],
    *,
    role: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, scores in method_maps.items():
        arr = np.asarray(scores, dtype=np.float32)
        for target_rate, threshold in calibrated_thresholds[method].items():
            mask = arr >= float(threshold)
            for time_idx in range(arr.shape[0]):
                frame = arr[time_idx]
                frame_mask = mask[time_idx]
                rows.append(
                    {
                        "role": role,
                        "method": method,
                        "target_false_event_rate": float(target_rate),
                        "threshold": float(threshold),
                        "time_index": int(time_idx),
                        "time_utc": volume.time_utc[time_idx],
                        "alert_fraction": float(np.mean(frame_mask)) if frame_mask.size else 0.0,
                        "mean_score": float(np.mean(frame)) if frame.size else 0.0,
                        "max_score": float(np.max(frame)) if frame.size else 0.0,
                    }
                )
    return rows


def _band_rows(
    *,
    scores: np.ndarray,
    mask: np.ndarray,
    axis: int,
    band_bins: int,
) -> list[dict[str, Any]]:
    length = scores.shape[axis]
    width = int(max(1, band_bins))
    rows: list[dict[str, Any]] = []
    for start in range(0, length, width):
        end = min(length, start + width)
        slicer = [slice(None)] * scores.ndim
        slicer[axis] = slice(start, end)
        band_scores = scores[tuple(slicer)]
        band_mask = mask[tuple(slicer)]
        rows.append(
            {
                "band_start_index": int(start),
                "band_end_index": int(end - 1),
                "alert_fraction": float(np.mean(band_mask)) if band_mask.size else 0.0,
                "mean_score": float(np.mean(band_scores)) if band_scores.size else 0.0,
                "max_score": float(np.max(band_scores)) if band_scores.size else 0.0,
            }
        )
    return rows


def alert_band_rows(
    method_maps: Mapping[str, np.ndarray],
    calibrated_thresholds: Mapping[str, Mapping[str, float]],
    *,
    role: str,
    dimension: str,
    band_bins: int,
) -> list[dict[str, Any]]:
    if dimension == "azimuth":
        axis = 1
    elif dimension == "range":
        axis = 2
    else:
        raise ValueError("dimension must be 'azimuth' or 'range'")

    rows: list[dict[str, Any]] = []
    for method, scores in method_maps.items():
        arr = np.asarray(scores, dtype=np.float32)
        for target_rate, threshold in calibrated_thresholds[method].items():
            mask = arr >= float(threshold)
            for row in _band_rows(scores=arr, mask=mask, axis=axis, band_bins=band_bins):
                rows.append(
                    {
                        "role": role,
                        "method": method,
                        "dimension": dimension,
                        "target_false_event_rate": float(target_rate),
                        "threshold": float(threshold),
                        **row,
                    }
                )
    return rows


def alert_moment_summary_rows(
    volume: RadarMomentVolume,
    method_maps: Mapping[str, np.ndarray],
    calibrated_thresholds: Mapping[str, Mapping[str, float]],
    *,
    role: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, scores in method_maps.items():
        arr = np.asarray(scores, dtype=np.float32)
        for target_rate, threshold in calibrated_thresholds[method].items():
            mask = arr >= float(threshold)
            for field in volume.field_names:
                values = volume.field(field)
                alert_values = values[mask]
                nonalert_values = values[~mask]
                rows.append(
                    {
                        "role": role,
                        "method": method,
                        "field": field,
                        "population": "alert",
                        "target_false_event_rate": float(target_rate),
                        "threshold": float(threshold),
                        **distribution_summary(alert_values),
                    }
                )
                rows.append(
                    {
                        "role": role,
                        "method": method,
                        "field": field,
                        "population": "nonalert",
                        "target_false_event_rate": float(target_rate),
                        "threshold": float(threshold),
                        **distribution_summary(nonalert_values),
                    }
                )
    return rows


def build_case_diagnostics(
    target_volume: RadarMomentVolume,
    *,
    calibration_volume: RadarMomentVolume | None = None,
    config: AeroTrackConfig | None = None,
    target_case: AeroTrackCase | Mapping[str, Any] | None = None,
    calibration_case: AeroTrackCase | Mapping[str, Any] | None = None,
    false_event_rates: Iterable[float] = (0.01, 0.05),
    histogram_bins: int = 20,
    azimuth_band_bins: int = 30,
    range_band_bins: int = 50,
) -> dict[str, Any]:
    cfg = config or AeroTrackConfig()
    target_case_obj = _case_obj(target_case, target_volume, "diagnostic_target")
    calibration_case_obj = _case_obj(
        calibration_case,
        calibration_volume if calibration_volume is not None else target_volume,
        "diagnostic_calibration",
    )
    calibration_volume = calibration_volume or target_volume

    target_maps, target_debug = method_probability_maps(target_volume, config=cfg, case=target_case_obj)
    calibration_maps, calibration_debug = (
        method_probability_maps(calibration_volume, config=cfg, case=calibration_case_obj)
        if calibration_volume is not target_volume
        else (target_maps, target_debug)
    )
    targets = tuple(float(rate) for rate in false_event_rates)
    thresholds = calibrate_thresholds_from_background(calibration_maps, false_event_rates=targets)

    moment_rows = moment_summary_rows(target_volume, role="target")
    moment_rows.extend(moment_summary_rows(calibration_volume, role="calibration"))

    score_rows = score_summary_rows(target_maps, role="target")
    score_rows.extend(score_summary_rows(calibration_maps, role="calibration"))

    histogram_rows = score_histogram_rows(target_maps, role="target", bins=histogram_bins)
    histogram_rows.extend(score_histogram_rows(calibration_maps, role="calibration", bins=histogram_bins))

    time_rows = alert_time_rows(target_volume, target_maps, thresholds, role="target")
    time_rows.extend(alert_time_rows(calibration_volume, calibration_maps, thresholds, role="calibration"))

    azimuth_rows = alert_band_rows(
        target_maps,
        thresholds,
        role="target",
        dimension="azimuth",
        band_bins=azimuth_band_bins,
    )
    azimuth_rows.extend(
        alert_band_rows(
            calibration_maps,
            thresholds,
            role="calibration",
            dimension="azimuth",
            band_bins=azimuth_band_bins,
        )
    )

    range_rows = alert_band_rows(
        target_maps,
        thresholds,
        role="target",
        dimension="range",
        band_bins=range_band_bins,
    )
    range_rows.extend(
        alert_band_rows(
            calibration_maps,
            thresholds,
            role="calibration",
            dimension="range",
            band_bins=range_band_bins,
        )
    )

    alert_moment_rows = alert_moment_summary_rows(target_volume, target_maps, thresholds, role="target")
    alert_moment_rows.extend(
        alert_moment_summary_rows(calibration_volume, calibration_maps, thresholds, role="calibration")
    )

    report = {
        "target_case": target_case_obj.as_dict(),
        "calibration_case": calibration_case_obj.as_dict(),
        "config_hash": cfg.stable_hash(),
        "target_summary": target_volume.summary_dict(),
        "target_metadata": _json_safe(dict(target_volume.metadata)),
        "calibration_summary": calibration_volume.summary_dict(),
        "calibration_metadata": _json_safe(dict(calibration_volume.metadata)),
        "calibration_targets": list(targets),
        "calibrated_thresholds": thresholds,
        "moment_summary_rows": moment_rows,
        "score_summary_rows": score_rows,
        "score_histogram_rows": histogram_rows,
        "threshold_exceedance_rows": threshold_exceedance_rows(
            target_maps=target_maps,
            calibration_maps=calibration_maps,
            calibrated_thresholds=thresholds,
        ),
        "alert_time_rows": time_rows,
        "alert_azimuth_rows": azimuth_rows,
        "alert_range_rows": range_rows,
        "alert_moment_summary_rows": alert_moment_rows,
        "target_debug": target_debug,
        "calibration_debug": calibration_debug,
    }
    report["case_assessment"] = assess_case_diagnostics(report)
    return report
