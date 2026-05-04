from __future__ import annotations

import math
from collections import deque
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


BASE_PATCH_EVENT_SCORERS = (
    "component_top3_mean",
    "component_mass_top3",
    "component_excess_mass",
    "large_component_top3_mean",
    "large_component_mass_top3",
    "large_component_excess_mass",
    "background_norm_large_component_top3_minus_case_q95",
    "background_norm_large_component_top3_minus_case_q90",
    "background_norm_large_component_top3_minus_rest_q95",
    "background_norm_large_component_top3_minus_rest_q90",
    "background_norm_large_component_top3_minus_rest_top1",
    "background_norm_large_component_excess_over_rest_q95",
    "top5_mean",
    "top1pct_mean",
    "background_norm_top1pct_minus_q95",
    "background_norm_top1pct_minus_q90",
    "background_norm_top1pct_minus_q50",
    "background_norm_top5_minus_q95",
    "background_norm_top5_minus_q90",
    "background_norm_max_minus_q99",
)
SOURCE_DELTA_EVENT_SCORERS = tuple(f"source_delta_{scorer}" for scorer in BASE_PATCH_EVENT_SCORERS)
PATCH_EVENT_SCORERS = BASE_PATCH_EVENT_SCORERS + SOURCE_DELTA_EVENT_SCORERS


def top_mean(scores: Sequence[float] | np.ndarray, count: int) -> float:
    values = np.sort(np.asarray(scores, dtype=np.float32))[::-1]
    if values.size == 0:
        return 0.0
    k = max(1, min(int(count), int(values.size)))
    return float(values[:k].mean())


def finite_quantile(scores: Sequence[float] | np.ndarray, q: float) -> float:
    values = np.asarray(scores, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.quantile(values, float(q)))


def threshold_from_scores(scores: Sequence[float], target_fpr: float) -> float:
    values = np.asarray([float(v) for v in scores if np.isfinite(float(v))], dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot calibrate threshold without train H0 scores")
    values = np.sort(values)
    target = float(np.clip(target_fpr, 0.0, 1.0))
    allowed_false = int(math.floor(target * int(values.size)))
    if allowed_false <= 0:
        return float(np.nextafter(values[-1], np.inf))
    if target >= 1.0:
        return float(values[0])
    if allowed_false >= int(values.size):
        return float(values[0])
    return float(np.nextafter(values[int(values.size) - allowed_false - 1], np.inf))


def _finite_scores(scores: Sequence[float]) -> np.ndarray:
    return np.asarray([float(v) for v in scores if np.isfinite(float(v))], dtype=np.float64)


def event_threshold_policy(
    *,
    train_h0_scores: Sequence[float],
    validation_h0_scores: Sequence[float],
    calibration_positive_scores: Sequence[float],
    target_fpr: float,
    scorer: str,
) -> dict[str, Any]:
    raw_threshold = threshold_from_scores(train_h0_scores, target_fpr)
    train_h0 = _finite_scores(train_h0_scores)
    validation_h0 = _finite_scores(validation_h0_scores)
    positives = _finite_scores(calibration_positive_scores)
    policy = "train_h0_quantile"
    reason = "train_h0_has_event_support"
    threshold = raw_threshold
    validation_h0_max = float(np.max(validation_h0)) if validation_h0.size else None
    positive_reference = float(np.min(positives)) if positives.size else None
    allowed_false = int(math.floor(float(np.clip(target_fpr, 0.0, 1.0)) * int(train_h0.size))) if train_h0.size else 0
    positive_train_h0 = train_h0[train_h0 > 0.0] if train_h0.size else np.asarray([], dtype=np.float64)

    if str(scorer).startswith("source_delta_"):
        policy = "source_delta_train_h0_quantile"
        reason = "source_delta_diagnostic_uses_raw_threshold"
    elif bool(train_h0.size) and float(np.max(train_h0)) <= 0.0:
        policy = "finite_sample_conservative"
        if validation_h0.size and float(np.max(validation_h0)) > 0.0:
            threshold = max(raw_threshold, float(np.nextafter(np.max(validation_h0), np.inf)))
            reason = "train_h0_zero_use_validation_h0_max"
        elif positives.size and float(np.min(positives)) > 0.0:
            threshold = max(raw_threshold, float(np.nextafter(np.min(positives), -np.inf)))
            reason = "train_h0_zero_use_positive_reference"
        else:
            threshold = max(raw_threshold, float(np.nextafter(0.0, np.inf)))
            reason = "train_h0_zero_use_fixed_floor"
    elif (
        bool(train_h0.size)
        and raw_threshold <= float(np.nextafter(0.0, np.inf))
        and positive_train_h0.size <= max(0, allowed_false)
        and validation_h0.size
        and float(np.max(validation_h0)) > 0.0
    ):
        policy = "finite_sample_sparse_support"
        threshold = max(raw_threshold, float(np.nextafter(np.max(validation_h0), np.inf)))
        reason = "train_h0_sparse_use_validation_h0_max"

    return {
        "threshold": float(threshold),
        "raw_threshold": float(raw_threshold),
        "policy": policy,
        "reason": reason,
        "train_h0_max": float(np.max(train_h0)) if train_h0.size else None,
        "validation_h0_max": validation_h0_max,
        "positive_reference": positive_reference,
    }


def _component_neighbors(
    coord: tuple[int, int, int, int],
    *,
    grid_shape: tuple[int, int, int, int],
) -> Iterable[tuple[int, int, int, int]]:
    patch_t, patch_sweep, patch_azimuth, patch_range = coord
    time_count, sweep_count, azimuth_count, range_count = grid_shape
    for dt in (-1, 0, 1):
        for da in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if dt == 0 and da == 0 and dr == 0:
                    continue
                if dt == 0 and abs(da) + abs(dr) != 1:
                    continue
                next_t = patch_t + dt
                next_range = patch_range + dr
                if next_t < 0 or next_t >= time_count or next_range < 0 or next_range >= range_count:
                    continue
                next_azimuth = (patch_azimuth + da) % max(1, azimuth_count)
                if patch_sweep < 0 or patch_sweep >= sweep_count:
                    continue
                yield (next_t, patch_sweep, next_azimuth, next_range)


def connected_patch_components(
    rows: list[Mapping[str, Any]],
    *,
    patch_threshold: float,
) -> list[list[Mapping[str, Any]]]:
    active_rows = [row for row in rows if float(row["score"]) > float(patch_threshold)]
    if not active_rows:
        return []
    grid_shape = (
        int(active_rows[0].get("patch_grid_t", 1)),
        int(active_rows[0].get("patch_grid_sweep", 1)),
        int(active_rows[0].get("patch_grid_azimuth", 1)),
        int(active_rows[0].get("patch_grid_range", 1)),
    )
    by_coord: dict[tuple[int, int, int, int], list[Mapping[str, Any]]] = {}
    for row in active_rows:
        coord = (
            int(row.get("patch_t", 0)),
            int(row.get("patch_sweep", 0)),
            int(row.get("patch_azimuth", 0)),
            int(row.get("patch_range", 0)),
        )
        by_coord.setdefault(coord, []).append(row)

    seen: set[tuple[int, int, int, int]] = set()
    components: list[list[Mapping[str, Any]]] = []
    for start in sorted(by_coord):
        if start in seen:
            continue
        queue: deque[tuple[int, int, int, int]] = deque([start])
        seen.add(start)
        coords: list[tuple[int, int, int, int]] = []
        while queue:
            current = queue.popleft()
            coords.append(current)
            for neighbor in _component_neighbors(current, grid_shape=grid_shape):
                if neighbor in by_coord and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        component_rows: list[Mapping[str, Any]] = []
        for coord in coords:
            component_rows.extend(by_coord[coord])
        components.append(component_rows)
    return components


def component_event_scores(
    rows: list[Mapping[str, Any]],
    *,
    patch_threshold: float,
    min_component_patches: int = 2,
    min_time_patches: int = 2,
) -> dict[str, Any]:
    best_top3 = 0.0
    best_mass = 0.0
    best_excess = 0.0
    best_top3_minus_case_q95 = 0.0
    best_top3_minus_case_q90 = 0.0
    best_top3_minus_rest_q95 = 0.0
    best_top3_minus_rest_q90 = 0.0
    best_top3_minus_rest_top1 = 0.0
    best_excess_over_rest_q95 = 0.0
    max_size = 0
    max_time_span = 0
    kept_components = 0
    all_scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float32)
    case_q95 = finite_quantile(all_scores, 0.95)
    case_q90 = finite_quantile(all_scores, 0.90)
    for component in connected_patch_components(rows, patch_threshold=patch_threshold):
        component_scores = np.asarray([float(row["score"]) for row in component], dtype=np.float32)
        times = {int(row.get("patch_t", 0)) for row in component}
        if component_scores.size < int(min_component_patches) or len(times) < int(min_time_patches):
            continue
        kept_components += 1
        size = int(component_scores.size)
        span = int(max(times) - min(times) + 1) if times else 0
        top3 = top_mean(component_scores, 3)
        excess = float(np.maximum(component_scores - float(patch_threshold), 0.0).sum())
        mass = float(top3 * math.log1p(size))
        component_coords = {
            (
                int(row.get("patch_t", 0)),
                int(row.get("patch_sweep", 0)),
                int(row.get("patch_azimuth", 0)),
                int(row.get("patch_range", 0)),
            )
            for row in component
        }
        rest_scores = np.asarray(
            [
                float(row["score"])
                for row in rows
                if (
                    int(row.get("patch_t", 0)),
                    int(row.get("patch_sweep", 0)),
                    int(row.get("patch_azimuth", 0)),
                    int(row.get("patch_range", 0)),
                )
                not in component_coords
            ],
            dtype=np.float32,
        )
        rest_q95 = finite_quantile(rest_scores, 0.95)
        rest_q90 = finite_quantile(rest_scores, 0.90)
        rest_top1 = top_mean(rest_scores, 1)
        best_top3 = max(best_top3, top3)
        best_mass = max(best_mass, mass)
        best_excess = max(best_excess, excess)
        best_top3_minus_case_q95 = max(best_top3_minus_case_q95, float(top3 - case_q95))
        best_top3_minus_case_q90 = max(best_top3_minus_case_q90, float(top3 - case_q90))
        best_top3_minus_rest_q95 = max(best_top3_minus_rest_q95, float(top3 - rest_q95))
        best_top3_minus_rest_q90 = max(best_top3_minus_rest_q90, float(top3 - rest_q90))
        best_top3_minus_rest_top1 = max(best_top3_minus_rest_top1, float(top3 - rest_top1))
        if component_scores.size:
            best_excess_over_rest_q95 = max(
                best_excess_over_rest_q95,
                float(np.maximum(component_scores - rest_q95, 0.0).sum() / float(component_scores.size)),
            )
        max_size = max(max_size, size)
        max_time_span = max(max_time_span, span)
    return {
        "component_top3_mean": float(best_top3),
        "component_mass_top3": float(best_mass),
        "component_excess_mass": float(best_excess),
        "component_top3_minus_case_q95": float(best_top3_minus_case_q95),
        "component_top3_minus_case_q90": float(best_top3_minus_case_q90),
        "component_top3_minus_rest_q95": float(best_top3_minus_rest_q95),
        "component_top3_minus_rest_q90": float(best_top3_minus_rest_q90),
        "component_top3_minus_rest_top1": float(best_top3_minus_rest_top1),
        "component_excess_over_rest_q95": float(best_excess_over_rest_q95),
        "component_count": int(kept_components),
        "max_component_patches": int(max_size),
        "max_component_time_patches": int(max_time_span),
    }


def patch_event_case_rows(
    rows: list[Mapping[str, Any]],
    *,
    patch_thresholds: Mapping[str, float],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["case_id"]), []).append(row)

    out: list[dict[str, Any]] = []
    for case_id, case_rows in sorted(grouped.items()):
        first = case_rows[0]
        scores = np.asarray([float(row["score"]) for row in case_rows], dtype=np.float32)
        labels = np.asarray([int(row["label"]) for row in case_rows], dtype=np.int32)
        case_label = 1 if str(first["case_class"]) == "H1_SYNTH_INJECTED" else 0
        positive_scores = scores[labels == 1]
        for target, patch_threshold in patch_thresholds.items():
            component_summary = _empty_component_summary()
            large_component_summary = _empty_component_summary(include_counts=False)
            by_path: dict[str, list[Mapping[str, Any]]] = {}
            for row in case_rows:
                by_path.setdefault(str(row["path"]), []).append(row)
            for clip_rows in by_path.values():
                clip_component = component_event_scores(clip_rows, patch_threshold=float(patch_threshold))
                large_component = component_event_scores(
                    clip_rows,
                    patch_threshold=float(patch_threshold),
                    min_component_patches=100,
                    min_time_patches=4,
                )
                component_summary["component_count"] += int(clip_component["component_count"])
                for key in _COMPONENT_SCORE_KEYS:
                    component_summary[key] = max(float(component_summary[key]), float(clip_component[key]))
                    large_component_summary[key] = max(float(large_component_summary[key]), float(large_component[key]))
                for key in ("max_component_patches", "max_component_time_patches"):
                    component_summary[key] = max(int(component_summary[key]), int(clip_component[key]))

            scorer_values = {
                "component_top3_mean": float(component_summary["component_top3_mean"]),
                "component_mass_top3": float(component_summary["component_mass_top3"]),
                "component_excess_mass": float(component_summary["component_excess_mass"]),
                "large_component_top3_mean": float(large_component_summary["component_top3_mean"]),
                "large_component_mass_top3": float(large_component_summary["component_mass_top3"]),
                "large_component_excess_mass": float(large_component_summary["component_excess_mass"]),
                "background_norm_large_component_top3_minus_case_q95": float(
                    large_component_summary["component_top3_minus_case_q95"]
                ),
                "background_norm_large_component_top3_minus_case_q90": float(
                    large_component_summary["component_top3_minus_case_q90"]
                ),
                "background_norm_large_component_top3_minus_rest_q95": float(
                    large_component_summary["component_top3_minus_rest_q95"]
                ),
                "background_norm_large_component_top3_minus_rest_q90": float(
                    large_component_summary["component_top3_minus_rest_q90"]
                ),
                "background_norm_large_component_top3_minus_rest_top1": float(
                    large_component_summary["component_top3_minus_rest_top1"]
                ),
                "background_norm_large_component_excess_over_rest_q95": float(
                    large_component_summary["component_excess_over_rest_q95"]
                ),
                "top5_mean": top_mean(scores, 5),
                "top1pct_mean": top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))),
                "background_norm_top1pct_minus_q95": float(
                    top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))) - finite_quantile(scores, 0.95)
                ),
                "background_norm_top1pct_minus_q90": float(
                    top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))) - finite_quantile(scores, 0.90)
                ),
                "background_norm_top1pct_minus_q50": float(
                    top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))) - finite_quantile(scores, 0.50)
                ),
                "background_norm_top5_minus_q95": float(top_mean(scores, 5) - finite_quantile(scores, 0.95)),
                "background_norm_top5_minus_q90": float(top_mean(scores, 5) - finite_quantile(scores, 0.90)),
                "background_norm_max_minus_q99": float(top_mean(scores, 1) - finite_quantile(scores, 0.99)),
            }
            for scorer, event_score in scorer_values.items():
                out.append(
                    {
                        "feature_set": str(first["feature_set"]),
                        "case_id": case_id,
                        "case_class": str(first["case_class"]),
                        "radar_id": str(first["radar_id"]),
                        "split": str(first["split"]),
                        "source_case_id": str(first.get("source_case_id", "")),
                        "is_source_control": bool(first.get("is_source_control", False)),
                        "event_role": str(first.get("event_role", "")),
                        "target_fpr": float(target),
                        "patch_threshold": float(patch_threshold),
                        "event_scorer": scorer,
                        "event_score": float(event_score),
                        "case_label": int(case_label),
                        "num_patches": int(scores.size),
                        "num_positive_patches": int(labels.sum()),
                        "max_positive_score": float(np.max(positive_scores)) if positive_scores.size else None,
                        "component_count": int(component_summary["component_count"]),
                        "max_component_patches": int(component_summary["max_component_patches"]),
                        "max_component_time_patches": int(component_summary["max_component_time_patches"]),
                    }
                )
    return out


def source_delta_event_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    index: dict[tuple[float, str, str], Mapping[str, Any]] = {}
    for row in rows:
        scorer = str(row["event_scorer"])
        if scorer not in BASE_PATCH_EVENT_SCORERS:
            continue
        key = (float(row["target_fpr"]), scorer, str(row["case_id"]))
        index[key] = row

    out = [dict(row) for row in rows]
    for row in rows:
        scorer = str(row["event_scorer"])
        if scorer not in BASE_PATCH_EVENT_SCORERS:
            continue
        source_case_id = str(row.get("source_case_id", "")) or str(row["case_id"])
        source = index.get((float(row["target_fpr"]), scorer, source_case_id))
        if source is None:
            continue
        source_score = float(source["event_score"])
        out.append(
            {
                **dict(row),
                "event_scorer": f"source_delta_{scorer}",
                "event_score": float(row["event_score"]) - source_score,
                "source_event_score": source_score,
                "source_event_found": True,
            }
        )
    return out


def apply_event_thresholds(
    rows: list[dict[str, Any]],
    *,
    train_splits: Sequence[str] = ("train",),
    validation_splits: Sequence[str] = ("validation",),
    target_scorers: Sequence[str] = PATCH_EVENT_SCORERS,
) -> dict[str, dict[str, dict[str, Any]]]:
    details: dict[str, dict[str, dict[str, Any]]] = {}
    targets = sorted({float(row["target_fpr"]) for row in rows})
    train_set = set(str(split) for split in train_splits)
    validation_set = set(str(split) for split in validation_splits)
    calibration_positive_splits = train_set | validation_set
    for target in targets:
        key = str(float(target))
        target_rows = [row for row in rows if float(row["target_fpr"]) == float(target)]
        details[key] = {}
        for scorer in target_scorers:
            train_h0 = [
                float(row["event_score"])
                for row in target_rows
                if str(row["split"]) in train_set and int(row["case_label"]) == 0 and str(row["event_scorer"]) == scorer
            ]
            validation_h0 = [
                float(row["event_score"])
                for row in target_rows
                if str(row["split"]) in validation_set
                and int(row["case_label"]) == 0
                and str(row["event_scorer"]) == scorer
            ]
            positives = [
                float(row["event_score"])
                for row in target_rows
                if str(row["split"]) in calibration_positive_splits
                and int(row["case_label"]) == 1
                and str(row["event_scorer"]) == scorer
            ]
            if not train_h0:
                continue
            info = event_threshold_policy(
                train_h0_scores=train_h0,
                validation_h0_scores=validation_h0,
                calibration_positive_scores=positives,
                target_fpr=float(target),
                scorer=scorer,
            )
            details[key][str(scorer)] = dict(info)
            for row in target_rows:
                if str(row["event_scorer"]) == scorer:
                    row["event_threshold"] = float(info["threshold"])
                    row["event_threshold_raw"] = float(info["raw_threshold"])
                    row["event_threshold_policy"] = str(info["policy"])
                    row["event_threshold_reason"] = str(info["reason"])
                    row["event_threshold_validation_h0_max"] = info["validation_h0_max"]
                    row["event_threshold_positive_reference"] = info["positive_reference"]
                    row["event_alert"] = bool(float(row["event_score"]) > float(info["threshold"]))
    return details


def split_summary(rows: Sequence[Mapping[str, Any]], *, scorer: str, target_fpr: float) -> dict[str, Any]:
    subset = [
        row
        for row in rows
        if str(row["event_scorer"]) == str(scorer) and float(row["target_fpr"]) == float(target_fpr)
    ]
    out: dict[str, Any] = {"event_scorer": str(scorer), "target_fpr": float(target_fpr)}
    for split in ("train", "validation", "test"):
        split_rows = [row for row in subset if str(row["split"]) == split]
        for label, name in ((0, "h0"), (1, "h1")):
            label_rows = [row for row in split_rows if int(row["case_label"]) == label]
            prefix = f"{split}_{name}"
            alerts = sum(1 for row in label_rows if bool(row.get("event_alert", False)))
            out[f"{prefix}_case_count"] = len({str(row["case_id"]) for row in label_rows})
            out[f"{prefix}_alert_count"] = int(alerts)
            out[f"{prefix}_max_score"] = max((float(row["event_score"]) for row in label_rows), default=None)
            if label == 0:
                out[f"{prefix}_fpr"] = None if not label_rows else float(alerts / max(1, len(label_rows)))
            else:
                out[f"{prefix}_pd"] = None if not label_rows else float(alerts / max(1, len(label_rows)))
    return out


_COMPONENT_SCORE_KEYS = (
    "component_top3_mean",
    "component_mass_top3",
    "component_excess_mass",
    "component_top3_minus_case_q95",
    "component_top3_minus_case_q90",
    "component_top3_minus_rest_q95",
    "component_top3_minus_rest_q90",
    "component_top3_minus_rest_top1",
    "component_excess_over_rest_q95",
)


def _empty_component_summary(*, include_counts: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {key: 0.0 for key in _COMPONENT_SCORE_KEYS}
    if include_counts:
        out.update({"component_count": 0, "max_component_patches": 0, "max_component_time_patches": 0})
    return out
