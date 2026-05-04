from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .calibration import threshold_at_false_event_rate
from .schemas import AeroTrackCase, AeroTrackConfig, RadarMomentVolume
from .validation import method_probability_maps


def _case_obj(row: Mapping[str, Any], fallback: AeroTrackCase | None = None) -> AeroTrackCase:
    if fallback is not None:
        return fallback
    return AeroTrackCase(
        case_id=str(row["case_id"]),
        site_id=str(row.get("site_id", "UNKNOWN")),
        start_utc=row.get("start_utc"),
        end_utc=row.get("end_utc"),
        category=str(row.get("source_category", row.get("curated_label", "curated"))),
        label_policy=str(row.get("label_policy", "unlabeled")),
    )


def score_curated_cases(
    curated_rows: list[Mapping[str, Any]],
    volumes: Mapping[str, RadarMomentVolume],
    *,
    config: AeroTrackConfig | None = None,
    cases: Mapping[str, AeroTrackCase] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cfg = config or AeroTrackConfig()
    scores: dict[str, dict[str, np.ndarray]] = {}
    debug: dict[str, Any] = {}
    for row in curated_rows:
        case_id = str(row["case_id"])
        if case_id not in volumes:
            raise ValueError(f"missing volume for curated case {case_id!r}")
        case = _case_obj(row, fallback=cases.get(case_id) if cases else None)
        maps, case_debug = method_probability_maps(volumes[case_id], config=cfg, case=case)
        scores[case_id] = maps
        debug[case_id] = case_debug
    return scores, debug


def train_h0_case_ids(curated_rows: list[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(
        str(row["case_id"])
        for row in curated_rows
        if str(row.get("label_policy")) == "h0_control_candidate" and str(row.get("split")) == "train"
    )


def calibrate_thresholds_from_train_h0(
    curated_rows: list[Mapping[str, Any]],
    score_maps: Mapping[str, Mapping[str, np.ndarray]],
    *,
    false_event_rates: tuple[float, ...],
) -> dict[str, dict[str, float]]:
    h0_ids = train_h0_case_ids(curated_rows)
    if not h0_ids:
        raise ValueError("curated benchmark requires at least one train h0_control_candidate")

    methods = tuple(next(iter(score_maps.values())).keys())
    thresholds: dict[str, dict[str, float]] = {method: {} for method in methods}
    for method in methods:
        parts = [np.asarray(score_maps[case_id][method], dtype=np.float32).reshape(-1) for case_id in h0_ids]
        scores = np.concatenate(parts, axis=0)
        for target in false_event_rates:
            thresholds[method][str(float(target))] = threshold_at_false_event_rate(scores, float(target))
    return thresholds


def operating_point_rows(
    thresholds: Mapping[str, Mapping[str, float]],
    *,
    train_h0_ids: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, targets in thresholds.items():
        for target, threshold in targets.items():
            rows.append(
                {
                    "method": method,
                    "target_false_event_rate": float(target),
                    "threshold": float(threshold),
                    "calibration_pool": "train_h0_controls",
                    "num_calibration_cases": len(train_h0_ids),
                    "calibration_case_ids": ";".join(train_h0_ids),
                }
            )
    return rows


def evaluate_case_scores(
    curated_rows: list[Mapping[str, Any]],
    score_maps: Mapping[str, Mapping[str, np.ndarray]],
    thresholds: Mapping[str, Mapping[str, float]],
    *,
    min_event_alert_fraction: float = 0.05,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in curated_rows:
        case_id = str(row["case_id"])
        label_policy = str(row.get("label_policy", ""))
        is_positive = label_policy == "positive_candidate"
        is_h0 = label_policy == "h0_control_candidate"
        for method, targets in thresholds.items():
            scores = np.asarray(score_maps[case_id][method], dtype=np.float32)
            for target, threshold in targets.items():
                tau = float(threshold)
                mask = scores >= tau
                cell_alert_rate = float(np.mean(mask)) if mask.size else 0.0
                event_alert = bool(cell_alert_rate >= float(min_event_alert_fraction))
                rows.append(
                    {
                        "case_id": case_id,
                        "site_id": row.get("site_id"),
                        "split": row.get("split"),
                        "curated_label": row.get("curated_label"),
                        "label_policy": label_policy,
                        "label_confidence": row.get("label_confidence"),
                        "taxon_hint": row.get("taxon_hint"),
                        "method": method,
                        "target_false_event_rate": float(target),
                        "threshold": tau,
                        "cell_alert_rate": cell_alert_rate,
                        "event_alert": event_alert,
                        "detected_positive": bool(event_alert) if is_positive else None,
                        "false_event": bool(event_alert) if is_h0 else None,
                        "max_score": float(np.max(scores)) if scores.size else 0.0,
                        "mean_score": float(np.mean(scores)) if scores.size else 0.0,
                        "min_event_alert_fraction": float(min_event_alert_fraction),
                    }
                )
    return rows


def _mean_bool(values: list[Any]) -> float | None:
    bools = [bool(value) for value in values if value is not None]
    if not bools:
        return None
    return float(np.mean(bools))


def _mean_float(values: list[Any]) -> float | None:
    floats = [float(value) for value in values if value is not None]
    if not floats:
        return None
    return float(np.mean(floats))


def aggregate_method_metrics(case_rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted(
        {
            (str(row["method"]), float(row["target_false_event_rate"]), str(row["split"]))
            for row in case_rows
        }
    )
    metrics: list[dict[str, Any]] = []
    for method, target, split in keys:
        subset = [
            row
            for row in case_rows
            if str(row["method"]) == method
            and float(row["target_false_event_rate"]) == target
            and str(row["split"]) == split
        ]
        positives = [row for row in subset if row.get("label_policy") == "positive_candidate"]
        h0 = [row for row in subset if row.get("label_policy") == "h0_control_candidate"]
        metrics.append(
            {
                "method": method,
                "target_false_event_rate": target,
                "split": split,
                "num_cases": len(subset),
                "num_positive_cases": len(positives),
                "num_h0_cases": len(h0),
                "positive_detection_rate": _mean_bool([row.get("detected_positive") for row in positives]),
                "h0_false_event_rate_case": _mean_bool([row.get("false_event") for row in h0]),
                "mean_positive_cell_alert_rate": _mean_float(
                    [row.get("cell_alert_rate") for row in positives]
                ),
                "mean_h0_cell_alert_rate": _mean_float([row.get("cell_alert_rate") for row in h0]),
            }
        )
    return metrics


def benchmark_summary(
    *,
    curated_rows: list[Mapping[str, Any]],
    case_rows: list[Mapping[str, Any]],
    method_rows: list[Mapping[str, Any]],
) -> dict[str, Any]:
    label_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for row in curated_rows:
        label = str(row.get("label_policy"))
        split = str(row.get("split"))
        label_counts[label] = label_counts.get(label, 0) + 1
        split_counts[split] = split_counts.get(split, 0) + 1
    return {
        "num_curated_cases": len(curated_rows),
        "counts_by_label_policy": dict(sorted(label_counts.items())),
        "counts_by_split": dict(sorted(split_counts.items())),
        "num_case_metric_rows": len(case_rows),
        "num_method_metric_rows": len(method_rows),
    }


def evaluate_curated_benchmark(
    curated_rows: list[Mapping[str, Any]],
    volumes: Mapping[str, RadarMomentVolume],
    *,
    config: AeroTrackConfig | None = None,
    cases: Mapping[str, AeroTrackCase] | None = None,
    false_event_rates: tuple[float, ...] = (0.01, 0.05),
    min_event_alert_fraction: float = 0.05,
) -> dict[str, Any]:
    scores, debug = score_curated_cases(curated_rows, volumes, config=config, cases=cases)
    thresholds = calibrate_thresholds_from_train_h0(
        curated_rows,
        scores,
        false_event_rates=tuple(float(v) for v in false_event_rates),
    )
    h0_ids = train_h0_case_ids(curated_rows)
    case_rows = evaluate_case_scores(
        curated_rows,
        scores,
        thresholds,
        min_event_alert_fraction=min_event_alert_fraction,
    )
    method_rows = aggregate_method_metrics(case_rows)
    operating_rows = operating_point_rows(thresholds, train_h0_ids=h0_ids)
    return {
        "summary": benchmark_summary(
            curated_rows=curated_rows,
            case_rows=case_rows,
            method_rows=method_rows,
        ),
        "thresholds": thresholds,
        "operating_point_rows": operating_rows,
        "case_metrics": case_rows,
        "method_metrics": method_rows,
        "debug": debug,
    }
