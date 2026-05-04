from __future__ import annotations

from typing import Any

import numpy as np


def probability_event_components(
    p_bio: np.ndarray,
    *,
    min_probability: float = 0.55,
    min_area_cells: int = 20,
    alert_fraction: float = 0.01,
) -> dict[str, Any]:
    """Summarize event-like support in a cell probability field.

    Max-cell scores are too fragile for HardCases because isolated clutter
    pixels can dominate event calibration. This score rewards intensity plus
    spatial support and temporal persistence, while still returning a small
    fallback score for weak fields below the event mask threshold.
    """

    p = np.nan_to_num(np.asarray(p_bio, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    p = np.clip(p, 0.0, 1.0)
    if p.size == 0:
        return {
            "score": 0.0,
            "intensity": 0.0,
            "active_duration": 0,
            "max_area_cells": 0,
            "mean_area_cells": 0.0,
            "fallback_top_mean": 0.0,
        }
    if p.ndim < 3:
        p = p.reshape((1,) + p.shape[-2:])

    cells_per_time = int(np.prod(p.shape[1:]))
    min_area = int(max(1, min(min_area_cells, cells_per_time)))
    mask = p >= float(min_probability)
    area_counts = mask.reshape(p.shape[0], -1).sum(axis=1)
    active = area_counts >= min_area

    flat = p.reshape(-1)
    top_k = int(max(1, np.ceil(float(alert_fraction) * flat.size)))
    top_mean = float(np.mean(np.partition(flat, -top_k)[-top_k:]))

    if not bool(active.any()):
        return {
            "score": 0.25 * top_mean,
            "intensity": top_mean,
            "active_duration": 0,
            "max_area_cells": int(area_counts.max(initial=0)),
            "mean_area_cells": 0.0,
            "fallback_top_mean": top_mean,
        }

    active_mask = np.broadcast_to(active[:, None, None], p.shape) & mask
    intensity = float(np.mean(p[active_mask])) if bool(active_mask.any()) else top_mean
    active_areas = area_counts[active]
    mean_area = float(np.mean(active_areas))
    max_area = int(np.max(active_areas))
    duration = int(np.sum(active))

    area_term = np.log1p(mean_area) / max(np.log1p(float(cells_per_time)), 1.0)
    duration_term = np.log1p(float(duration)) / max(np.log1p(float(p.shape[0])), 1.0)
    score = float(intensity * (0.5 + area_term) * (0.5 + duration_term))
    return {
        "score": score,
        "intensity": intensity,
        "active_duration": duration,
        "max_area_cells": max_area,
        "mean_area_cells": mean_area,
        "fallback_top_mean": top_mean,
    }


def probability_event_score(p_bio: np.ndarray, *, alert_fraction: float = 0.01) -> float:
    return float(probability_event_components(p_bio, alert_fraction=alert_fraction)["score"])
