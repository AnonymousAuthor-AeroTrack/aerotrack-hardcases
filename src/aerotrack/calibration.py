from __future__ import annotations

from typing import Any

import numpy as np

from .schemas import ReliabilityMetrics


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError("probs and labels must have the same flattened shape")
    if p.size == 0:
        return 0.0
    return float(np.mean((np.clip(p, 0.0, 1.0) - y) ** 2))


def reliability_bins(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> tuple[dict[str, Any], ...]:
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError("probs and labels must have the same flattened shape")
    n_bins = int(max(1, n_bins))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        rows.append(
            {
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "mean_prediction": float(np.mean(p[mask])) if count else None,
                "empirical_rate": float(np.mean(y[mask])) if count else None,
            }
        )
    return tuple(rows)


def threshold_at_false_event_rate(negative_scores: np.ndarray, false_event_rate: float) -> float:
    scores = np.asarray(negative_scores, dtype=np.float64).reshape(-1)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        raise ValueError("negative_scores must contain at least one finite value")
    target = float(np.clip(false_event_rate, 0.0, 1.0))
    if target <= 0.0:
        return float(np.max(scores) + np.finfo(np.float64).eps)
    q = 1.0 - target
    try:
        return float(np.quantile(scores, q, method="higher"))
    except TypeError:  # pragma: no cover - older numpy compatibility
        return float(np.quantile(scores, q, interpolation="higher"))


def detection_metrics_at_threshold(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    pos = np.asarray(positive_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(negative_scores, dtype=np.float64).reshape(-1)
    tau = float(threshold)
    return {
        "threshold": tau,
        "num_positive": int(pos.size),
        "num_negative": int(neg.size),
        "pd": float(np.mean(pos >= tau)) if pos.size else 0.0,
        "false_event_rate": float(np.mean(neg >= tau)) if neg.size else 0.0,
    }


def false_dropout_rate(
    p_bio: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
) -> float:
    p = np.asarray(p_bio, dtype=np.float32)
    y = np.asarray(labels, dtype=bool)
    if p.shape != y.shape:
        raise ValueError("p_bio and labels must have the same shape")
    event_frames = y.reshape(y.shape[0], -1).any(axis=1)
    if not bool(event_frames.any()):
        return 0.0
    frame_scores = p.reshape(p.shape[0], -1).max(axis=1)
    return float(np.mean(frame_scores[event_frames] < float(threshold)))


def labeled_reliability_metrics(
    p_bio: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
    n_bins: int = 10,
) -> ReliabilityMetrics:
    p = np.asarray(p_bio, dtype=np.float32)
    y = np.asarray(labels, dtype=bool)
    return ReliabilityMetrics(
        brier_score=brier_score(p, y),
        reliability_bins=reliability_bins(p, y, n_bins=n_bins),
        false_dropout_rate=false_dropout_rate(p, y, threshold=threshold),
        threshold_metrics={
            "threshold": float(threshold),
            "cell_detection_rate": float(np.mean(p[y] >= float(threshold))) if bool(y.any()) else 0.0,
            "cell_false_event_rate": float(np.mean(p[~y] >= float(threshold))) if bool((~y).any()) else 0.0,
        },
    )
