from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .calibration import brier_score, false_dropout_rate, reliability_bins, threshold_at_false_event_rate
from .ingest import read_moment_sequence
from .schemas import AeroTrackCase, AeroTrackConfig, RadarMomentVolume
from .stress_manifest import StressBenchmarkCase, validate_stress_cases
from .stressors import apply_stressor
from .validation import limit_volume_grid, method_probability_maps


def _case_event_score(scores: np.ndarray, *, alert_fraction: float = 0.01) -> float:
    flat = np.asarray(scores, dtype=np.float32).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 0.0
    frac = float(np.clip(alert_fraction, 1.0 / max(flat.size, 1), 1.0))
    return float(np.quantile(flat, 1.0 - frac))


def _event_threshold_at_case_fpr(negative_event_scores: np.ndarray, false_event_rate: float) -> float:
    scores = np.asarray(negative_event_scores, dtype=np.float64).reshape(-1)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        raise ValueError("negative_event_scores must contain at least one finite value")
    target = float(np.clip(false_event_rate, 0.0, 1.0))
    allowed = int(np.floor(target * scores.size))
    ordered = np.sort(scores)
    if allowed <= 0:
        return float(np.nextafter(ordered[-1], np.inf))
    if allowed >= scores.size:
        return float(ordered[0])
    return float(ordered[-allowed])


def _truth_mask(volume: RadarMomentVolume) -> np.ndarray | None:
    mask = volume.metadata.get("label_mask") if isinstance(volume.metadata, Mapping) else None
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool)
    return arr if arr.shape == volume.shape else None


def _is_h1(case: StressBenchmarkCase) -> bool:
    return case.case_class.startswith("H1") and case.usable_for_detection_metrics


def _is_h0(case: StressBenchmarkCase) -> bool:
    return case.case_class.startswith("H0") and case.usable_for_detection_metrics


def _train_calibration_h0(cases: list[StressBenchmarkCase]) -> list[StressBenchmarkCase]:
    return [case for case in cases if case.split == "train" and case.case_class.startswith("H0") and case.usable_for_calibration]


def load_stress_volume(
    case: StressBenchmarkCase,
    *,
    max_files: int | None = None,
    max_times: int | None = None,
    max_azimuth: int | None = None,
    max_range: int | None = None,
    azimuth_stride: int = 1,
    range_stride: int = 1,
) -> RadarMomentVolume:
    aero_case = case.to_aerotrack_case()
    if max_files is not None:
        aero_case = replace(aero_case, local_paths=aero_case.local_paths[: max(1, int(max_files))])
    if not aero_case.local_paths:
        raise ValueError(f"stress case {case.case_id!r} has no local_paths")
    volume = read_moment_sequence(aero_case.local_paths, site_id=aero_case.site_id)
    return limit_volume_grid(
        volume,
        max_times=max_times,
        max_azimuth=max_azimuth,
        max_range=max_range,
        azimuth_stride=azimuth_stride,
        range_stride=range_stride,
    )


def materialize_stressed_volumes(
    cases: list[StressBenchmarkCase],
    *,
    config: AeroTrackConfig | None = None,
    max_files: int | None = None,
    max_times: int | None = None,
    max_azimuth: int | None = None,
    max_range: int | None = None,
    azimuth_stride: int = 1,
    range_stride: int = 1,
) -> dict[str, RadarMomentVolume]:
    volumes: dict[str, RadarMomentVolume] = {}
    base_cache: dict[tuple[Any, ...], RadarMomentVolume] = {}
    for case in cases:
        paths = case.local_paths[: max(1, int(max_files))] if max_files is not None else case.local_paths
        cache_key = (
            tuple(paths),
            max_times,
            max_azimuth,
            max_range,
            int(azimuth_stride),
            int(range_stride),
        )
        if cache_key not in base_cache:
            base_cache[cache_key] = load_stress_volume(
                case,
                max_files=max_files,
                max_times=max_times,
                max_azimuth=max_azimuth,
                max_range=max_range,
                azimuth_stride=azimuth_stride,
                range_stride=range_stride,
            )
        base = base_cache[cache_key]
        volumes[case.case_id] = apply_stressor(
            base,
            stressor_type=case.stressor_type,
            params=case.stressor_parameters,
            config=config,
        )
    return volumes


def stress_method_probability_maps(
    cases: list[StressBenchmarkCase],
    volumes: Mapping[str, RadarMomentVolume],
    *,
    config: AeroTrackConfig | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cfg = config or AeroTrackConfig()
    scores: dict[str, dict[str, np.ndarray]] = {}
    debug: dict[str, Any] = {}
    for case in cases:
        volume = volumes[case.case_id]
        maps, case_debug = method_probability_maps(volume, config=cfg, case=case.to_aerotrack_case())
        maps = dict(maps)
        maps.setdefault("scan_local", maps["fixed_threshold"])
        scores[case.case_id] = maps
        debug[case.case_id] = {
            **case_debug,
            "stress_case": case.as_dict(),
            "volume_metadata": {
                key: value
                for key, value in dict(volume.metadata).items()
                if key not in {"label_mask"}
            },
        }
    return scores, debug


def calibrate_stress_thresholds(
    cases: list[StressBenchmarkCase],
    score_maps: Mapping[str, Mapping[str, np.ndarray]],
    *,
    false_event_rates: tuple[float, ...],
    event_alert_fraction: float = 0.01,
) -> dict[str, Any]:
    h0 = _train_calibration_h0(cases)
    if not h0:
        raise ValueError("stress benchmark requires at least one train H0 calibration case")
    methods = tuple(next(iter(score_maps.values())).keys())
    event_thresholds: dict[str, dict[str, float]] = {method: {} for method in methods}
    cell_thresholds: dict[str, dict[str, float]] = {method: {} for method in methods}
    event_scores_by_method: dict[str, list[float]] = {method: [] for method in methods}
    for method in methods:
        cell_parts: list[np.ndarray] = []
        for case in h0:
            scores = np.asarray(score_maps[case.case_id][method], dtype=np.float32)
            event_scores_by_method[method].append(_case_event_score(scores, alert_fraction=event_alert_fraction))
            cell_parts.append(scores.reshape(-1))
        cells = np.concatenate(cell_parts, axis=0)
        for target in false_event_rates:
            key = str(float(target))
            event_thresholds[method][key] = _event_threshold_at_case_fpr(
                np.asarray(event_scores_by_method[method], dtype=np.float64),
                float(target),
            )
            cell_thresholds[method][key] = threshold_at_false_event_rate(cells, float(target))
    return {
        "event_thresholds": event_thresholds,
        "cell_thresholds": cell_thresholds,
        "calibration_case_ids": [case.case_id for case in h0],
        "event_scores_by_method": event_scores_by_method,
    }


def operating_point_rows(thresholds: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    event_thresholds = dict(thresholds["event_thresholds"])
    cell_thresholds = dict(thresholds["cell_thresholds"])
    for method, targets in event_thresholds.items():
        for target, event_threshold in targets.items():
            rows.append(
                {
                    "method": method,
                    "target_false_event_rate": float(target),
                    "event_threshold": float(event_threshold),
                    "cell_threshold": float(cell_thresholds[method][target]),
                    "calibration_pool": "train_h0_event_scores",
                    "calibration_case_ids": ";".join(thresholds["calibration_case_ids"]),
                    "num_calibration_cases": len(thresholds["calibration_case_ids"]),
                }
            )
    return rows


def evaluate_stress_case_scores(
    cases: list[StressBenchmarkCase],
    volumes: Mapping[str, RadarMomentVolume],
    score_maps: Mapping[str, Mapping[str, np.ndarray]],
    thresholds: Mapping[str, Any],
    *,
    event_alert_fraction: float = 0.01,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    event_thresholds = dict(thresholds["event_thresholds"])
    cell_thresholds = dict(thresholds["cell_thresholds"])
    for case in cases:
        volume = volumes[case.case_id]
        truth = _truth_mask(volume)
        for method, targets in event_thresholds.items():
            scores = np.asarray(score_maps[case.case_id][method], dtype=np.float32)
            event_score = _case_event_score(scores, alert_fraction=event_alert_fraction)
            for target, event_threshold in targets.items():
                cell_tau = float(cell_thresholds[method][target])
                event_tau = float(event_threshold)
                alert_mask = scores >= cell_tau
                event_alert = bool(event_score >= event_tau)
                row: dict[str, Any] = {
                    "case_id": case.case_id,
                    "radar_id": case.radar_id,
                    "split": case.split,
                    "case_class": case.case_class,
                    "label_policy": case.label_policy,
                    "label_confidence": case.label_confidence,
                    "expected_signal_type": case.expected_signal_type,
                    "weather_risk": case.weather_risk,
                    "insect_risk": case.insect_risk,
                    "clutter_risk": case.clutter_risk,
                    "beam_geometry_risk": case.beam_geometry_risk,
                    "stressor_type": case.stressor_type,
                    "truth_source": case.truth_source,
                    "method": method,
                    "target_false_event_rate": float(target),
                    "event_threshold": event_tau,
                    "cell_threshold": cell_tau,
                    "event_score": float(event_score),
                    "event_alert": event_alert,
                    "cell_alert_rate": float(np.mean(alert_mask)) if alert_mask.size else 0.0,
                    "detected_positive": bool(event_alert) if _is_h1(case) else None,
                    "false_event": bool(event_alert) if _is_h0(case) else None,
                    "max_score": float(np.nanmax(scores)) if scores.size else 0.0,
                    "mean_score": float(np.nanmean(scores)) if scores.size else 0.0,
                    "num_truth_cells": int(truth.sum()) if truth is not None else None,
                    "brier_score": None,
                    "false_dropout_rate": None,
                    "cell_pd": None,
                    "cell_false_positive_rate": None,
                }
                if truth is not None and case.usable_for_calibration_metrics:
                    row["brier_score"] = brier_score(scores, truth)
                    row["false_dropout_rate"] = false_dropout_rate(scores, truth, threshold=cell_tau)
                    row["cell_pd"] = float(np.mean(scores[truth] >= cell_tau)) if bool(truth.any()) else 0.0
                    row["cell_false_positive_rate"] = (
                        float(np.mean(scores[~truth] >= cell_tau)) if bool((~truth).any()) else 0.0
                    )
                rows.append(row)
    return rows


def _mean(values: list[Any]) -> float | None:
    floats = [float(v) for v in values if v is not None]
    return float(np.mean(floats)) if floats else None


def _mean_bool(values: list[Any]) -> float | None:
    bools = [bool(v) for v in values if v is not None]
    return float(np.mean(bools)) if bools else None


def aggregate_stress_method_metrics(case_rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted(
        {
            (
                str(row["method"]),
                float(row["target_false_event_rate"]),
                str(row["split"]),
                str(row["case_class"]),
            )
            for row in case_rows
        }
    )
    metrics: list[dict[str, Any]] = []
    for method, target, split, case_class in keys:
        subset = [
            row
            for row in case_rows
            if str(row["method"]) == method
            and float(row["target_false_event_rate"]) == target
            and str(row["split"]) == split
            and str(row["case_class"]) == case_class
        ]
        metrics.append(
            {
                "method": method,
                "target_false_event_rate": target,
                "split": split,
                "case_class": case_class,
                "num_cases": len(subset),
                "positive_detection_rate": _mean_bool([row.get("detected_positive") for row in subset]),
                "h0_false_event_rate_case": _mean_bool([row.get("false_event") for row in subset]),
                "mean_cell_alert_rate": _mean([row.get("cell_alert_rate") for row in subset]),
                "mean_brier_score": _mean([row.get("brier_score") for row in subset]),
                "mean_false_dropout_rate": _mean([row.get("false_dropout_rate") for row in subset]),
                "mean_cell_pd": _mean([row.get("cell_pd") for row in subset]),
                "mean_cell_false_positive_rate": _mean([row.get("cell_false_positive_rate") for row in subset]),
            }
        )
    return metrics


def _method_split_rows(
    rows: list[Mapping[str, Any]],
    *,
    method: str,
    target: float,
    case_prefix: str | None = None,
    splits: tuple[str, ...] = ("validation", "test"),
) -> list[Mapping[str, Any]]:
    out = [
        row
        for row in rows
        if str(row["method"]) == method
        and abs(float(row["target_false_event_rate"]) - float(target)) < 1e-12
        and str(row["split"]) in splits
    ]
    if case_prefix is not None:
        out = [row for row in out if str(row["case_class"]).startswith(case_prefix)]
    return out


def go_no_go_summary(case_rows: list[Mapping[str, Any]], *, target: float = 0.05) -> dict[str, Any]:
    temporal_h1 = _method_split_rows(case_rows, method="aerotrack_temporal", target=target, case_prefix="H1")
    fixed_h1 = _method_split_rows(case_rows, method="fixed_threshold", target=target, case_prefix="H1")
    naive_h1 = _method_split_rows(case_rows, method="naive_smoother", target=target, case_prefix="H1")
    scan_h1 = _method_split_rows(case_rows, method="scan_local", target=target, case_prefix="H1")
    temporal_h0 = _method_split_rows(case_rows, method="aerotrack_temporal", target=target, case_prefix="H0")
    naive_h0 = _method_split_rows(case_rows, method="naive_smoother", target=target, case_prefix="H0")

    temporal_pd = _mean_bool([row.get("detected_positive") for row in temporal_h1])
    fixed_pd = _mean_bool([row.get("detected_positive") for row in fixed_h1])
    naive_pd = _mean_bool([row.get("detected_positive") for row in naive_h1])
    scan_dropout = _mean([row.get("false_dropout_rate") for row in scan_h1])
    naive_dropout = _mean([row.get("false_dropout_rate") for row in naive_h1])
    temporal_dropout = _mean([row.get("false_dropout_rate") for row in temporal_h1])
    temporal_fpr = _mean_bool([row.get("false_event") for row in temporal_h0])
    naive_fpr = _mean_bool([row.get("false_event") for row in naive_h0])
    temporal_brier = _mean([row.get("brier_score") for row in temporal_h1])
    scan_brier = _mean([row.get("brier_score") for row in scan_h1])

    def verdict(ok: bool | None) -> str:
        if ok is None:
            return "insufficient_data"
        return "pass" if ok else "fail"

    low_snr_ok = None
    if temporal_pd is not None and fixed_pd is not None and naive_pd is not None:
        low_snr_ok = (temporal_pd - fixed_pd >= 0.15) and (temporal_pd - naive_pd >= 0.08)

    dropout_ok = None
    if temporal_dropout is not None and scan_dropout not in {None, 0.0} and naive_dropout not in {None, 0.0}:
        dropout_ok = (
            (scan_dropout - temporal_dropout) / max(scan_dropout, 1e-9) >= 0.25
            and (naive_dropout - temporal_dropout) / max(naive_dropout, 1e-9) >= 0.15
        )

    fpr_ok = None
    if temporal_fpr is not None:
        fpr_ok = temporal_fpr <= float(target) and (
            naive_fpr is None or temporal_fpr <= max(naive_fpr, 1e-9) * 1.25
        )

    calibration_ok = None
    if temporal_brier is not None and scan_brier not in {None, 0.0}:
        calibration_ok = (scan_brier - temporal_brier) / max(scan_brier, 1e-9) >= 0.10

    criteria = {
        "low_snr_recovery": {
            "verdict": verdict(low_snr_ok),
            "temporal_pd": temporal_pd,
            "fixed_pd": fixed_pd,
            "naive_pd": naive_pd,
            "required_lift_vs_fixed": 0.15,
            "required_lift_vs_naive": 0.08,
        },
        "dropout_reduction": {
            "verdict": verdict(dropout_ok),
            "temporal_dropout": temporal_dropout,
            "scan_local_dropout": scan_dropout,
            "naive_dropout": naive_dropout,
        },
        "false_positive_resistance": {
            "verdict": verdict(fpr_ok),
            "temporal_h0_fpr": temporal_fpr,
            "naive_h0_fpr": naive_fpr,
            "target_false_event_rate": float(target),
        },
        "calibration": {
            "verdict": verdict(calibration_ok),
            "temporal_brier": temporal_brier,
            "scan_local_brier": scan_brier,
        },
    }
    hard = [value["verdict"] for value in criteria.values()]
    if any(v == "fail" for v in hard):
        overall = "fail"
    elif all(v == "pass" for v in hard):
        overall = "pass"
    else:
        overall = "insufficient_data"
    return {"target_false_event_rate": float(target), "overall": overall, "criteria": criteria}


def stress_benchmark_summary(cases: list[StressBenchmarkCase], case_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {"case_class": {}, "split": {}, "stressor_type": {}}
    for case in cases:
        for key, value in (
            ("case_class", case.case_class),
            ("split", case.split),
            ("stressor_type", case.stressor_type),
        ):
            counts[key][value] = counts[key].get(value, 0) + 1
    return {
        "num_cases": len(cases),
        "counts_by_case_class": dict(sorted(counts["case_class"].items())),
        "counts_by_split": dict(sorted(counts["split"].items())),
        "counts_by_stressor_type": dict(sorted(counts["stressor_type"].items())),
        "num_case_metric_rows": len(case_rows),
    }


def evaluate_stress_benchmark(
    cases: list[StressBenchmarkCase],
    volumes: Mapping[str, RadarMomentVolume],
    *,
    config: AeroTrackConfig | None = None,
    false_event_rates: tuple[float, ...] = (0.01, 0.05, 0.10),
    event_alert_fraction: float = 0.01,
) -> dict[str, Any]:
    validate_stress_cases(cases)
    cfg = config or AeroTrackConfig()
    scores, debug = stress_method_probability_maps(cases, volumes, config=cfg)
    thresholds = calibrate_stress_thresholds(
        cases,
        scores,
        false_event_rates=tuple(float(v) for v in false_event_rates),
        event_alert_fraction=event_alert_fraction,
    )
    case_rows = evaluate_stress_case_scores(
        cases,
        volumes,
        scores,
        thresholds,
        event_alert_fraction=event_alert_fraction,
    )
    method_rows = aggregate_stress_method_metrics(case_rows)
    op_rows = operating_point_rows(thresholds)
    go_no_go = {
        str(float(target)): go_no_go_summary(case_rows, target=float(target))
        for target in false_event_rates
    }
    return {
        "summary": stress_benchmark_summary(cases, case_rows),
        "thresholds": thresholds,
        "operating_point_rows": op_rows,
        "case_metrics": case_rows,
        "method_metrics": method_rows,
        "go_no_go": go_no_go,
        "debug": debug,
    }


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_stress_benchmark_artifacts(report: Mapping[str, Any], out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "benchmark_metrics_json": out / "benchmark_metrics.json",
        "method_metrics_csv": out / "method_metrics.csv",
        "case_metrics_csv": out / "case_metrics.csv",
        "operating_points_csv": out / "operating_points.csv",
        "go_no_go_json": out / "go_no_go.json",
    }
    report_with_paths = {**dict(report), "artifact_paths": {k: str(v) for k, v in paths.items()}}
    paths["benchmark_metrics_json"].write_text(json.dumps(report_with_paths, indent=2, sort_keys=True), encoding="utf-8")
    paths["go_no_go_json"].write_text(json.dumps(report["go_no_go"], indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(paths["method_metrics_csv"], list(report["method_metrics"]))
    _write_csv(paths["case_metrics_csv"], list(report["case_metrics"]))
    _write_csv(paths["operating_points_csv"], list(report["operating_point_rows"]))
    return {key: str(value) for key, value in paths.items()}


def reliability_diagram_rows(
    scores: np.ndarray,
    truth: np.ndarray,
    *,
    method: str,
    case_id: str,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    return [
        {"case_id": case_id, "method": method, **dict(row)}
        for row in reliability_bins(scores, truth, n_bins=n_bins)
    ]
