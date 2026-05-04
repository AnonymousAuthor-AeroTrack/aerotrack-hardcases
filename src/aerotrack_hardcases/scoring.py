from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

try:  # Support both repo-root execution and installed/PYTHONPATH=src execution.
    from aerotrack.calibration import brier_score
except ImportError:  # pragma: no cover - repo-root fallback
    from src.aerotrack.calibration import brier_score

from .manifest import HardCase
from .schemas import MethodOutput


def _event_threshold(scores: Iterable[float], target_fpr: float) -> float:
    values = np.asarray([float(v) for v in scores if np.isfinite(float(v))], dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot calibrate threshold without finite H0 scores")
    target = float(np.clip(target_fpr, 0.0, 1.0))
    if target <= 0.0:
        return float(np.nextafter(np.max(values), np.inf))
    if target >= 1.0:
        return float(np.min(values))
    return float(np.quantile(values, 1.0 - target))


def _cell_threshold(scores: Iterable[np.ndarray], target_fpr: float) -> float:
    arrays = [np.asarray(arr, dtype=np.float32).reshape(-1) for arr in scores]
    flat = np.concatenate(arrays, axis=0) if arrays else np.asarray([], dtype=np.float32)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        raise ValueError("cannot calibrate cell threshold without finite H0 cells")
    return float(np.quantile(flat, 1.0 - float(target_fpr)))


def calibrate_thresholds(
    cases: Iterable[HardCase],
    outputs: Mapping[str, Mapping[str, MethodOutput]],
    *,
    fpr_targets: tuple[float, ...] = (0.01, 0.05, 0.10),
    event_alert_fraction: float = 0.01,
) -> dict[str, Any]:
    case_rows = list(cases)
    methods = sorted({method for case_outputs in outputs.values() for method in case_outputs})
    train_h0 = [
        case
        for case in case_rows
        if case.split == "train" and case.usable_for_calibration and case.as_dict()["top_level_label"] == "H0"
    ]
    if not train_h0:
        raise ValueError("threshold calibration requires at least one train H0 case")
    event_thresholds: dict[str, dict[str, float]] = {method: {} for method in methods}
    cell_thresholds: dict[str, dict[str, float]] = {method: {} for method in methods}
    calibration_case_ids = [case.case_id for case in train_h0]
    for method in methods:
        event_scores = [
            outputs[case.case_id][method].event_score(alert_fraction=event_alert_fraction)
            for case in train_h0
            if method in outputs.get(case.case_id, {})
        ]
        cell_scores = [
            outputs[case.case_id][method].p_bio
            for case in train_h0
            if method in outputs.get(case.case_id, {})
        ]
        for target in fpr_targets:
            key = str(float(target))
            event_thresholds[method][key] = _event_threshold(event_scores, target)
            cell_thresholds[method][key] = _cell_threshold(cell_scores, target)
    return {
        "event_thresholds": event_thresholds,
        "cell_thresholds": cell_thresholds,
        "calibration_case_ids": calibration_case_ids,
    }


def _load_truth_mask(case: HardCase, truth_root: str | Path | None = None) -> np.ndarray | None:
    path = case.truth_files.get("cell_mask")
    if path in {None, "", "path_or_null"}:
        p = Path(truth_root) / case.case_id / "cell_mask.npz" if truth_root is not None else None
    else:
        p = Path(str(path))
    if p is None:
        return None
    if not p.exists():
        return None
    if p.suffix == ".npy":
        return np.asarray(np.load(p), dtype=bool)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as payload:
            key = "cell_mask" if "cell_mask" in payload.files else payload.files[0]
            return np.asarray(payload[key], dtype=bool)
    return None


def _ece(scores: np.ndarray, truth: np.ndarray, *, bins: int = 10) -> float:
    p = np.asarray(scores, dtype=np.float32).reshape(-1)
    y = np.asarray(truth, dtype=bool).reshape(-1)
    valid = np.isfinite(p)
    p = p[valid]
    y = y[valid]
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if not mask.any():
            continue
        total += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(total)


def _false_dropout(scores: np.ndarray, truth: np.ndarray, threshold: float) -> float:
    y = np.asarray(truth, dtype=bool)
    if not y.any():
        return 0.0
    p = np.asarray(scores, dtype=np.float32)
    return float(np.mean(p[y] < float(threshold)))


def score_outputs(
    cases: Iterable[HardCase],
    outputs: Mapping[str, Mapping[str, MethodOutput]],
    thresholds: Mapping[str, Any],
    *,
    event_alert_fraction: float = 0.01,
    calibration_bins: int = 10,
    truth_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    event_thresholds = thresholds["event_thresholds"]
    cell_thresholds = thresholds["cell_thresholds"]
    for case in cases:
        truth = _load_truth_mask(case, truth_root=truth_root)
        top = case.as_dict()["top_level_label"]
        for method, output in outputs.get(case.case_id, {}).items():
            event_score = output.event_score(alert_fraction=event_alert_fraction)
            for target, event_tau in event_thresholds[method].items():
                cell_tau = float(cell_thresholds[method][target])
                alert_mask = np.asarray(output.p_bio, dtype=np.float32) >= cell_tau
                event_alert = bool(event_score > float(event_tau))
                row: dict[str, Any] = {
                    "case_id": case.case_id,
                    "radar_id": case.radar_id,
                    "split": case.split,
                    "case_class": case.case_class,
                    "top_level_label": top,
                    "method": method,
                    "target_false_event_rate": float(target),
                    "event_threshold": float(event_tau),
                    "cell_threshold": cell_tau,
                    "event_score": float(event_score),
                    "event_alert": event_alert,
                    "detected_positive": event_alert if top == "H1" and case.usable_for_detection_metrics else None,
                    "false_event": event_alert if top == "H0" and case.usable_for_detection_metrics else None,
                    "cell_alert_rate": float(np.mean(alert_mask)) if alert_mask.size else 0.0,
                    "runtime_seconds": float(output.runtime_seconds),
                    "brier": None,
                    "ece": None,
                    "false_dropout_rate": None,
                    "cell_pd": None,
                    "cell_fpr": None,
                }
                if truth is not None and truth.shape == np.asarray(output.p_bio).shape:
                    row["brier"] = brier_score(output.p_bio, truth)
                    row["ece"] = _ece(output.p_bio, truth, bins=calibration_bins)
                    row["false_dropout_rate"] = _false_dropout(output.p_bio, truth, cell_tau)
                    row["cell_pd"] = float(np.mean(alert_mask[truth])) if truth.any() else 0.0
                    row["cell_fpr"] = float(np.mean(alert_mask[~truth])) if (~truth).any() else 0.0
                rows.append(row)
    return rows


def _mean(values: Iterable[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _mean_bool(values: Iterable[Any]) -> float | None:
    vals = [bool(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def aggregate_leaderboard(rows: Iterable[Mapping[str, Any]], *, split: str = "test", target_fpr: float = 0.05) -> list[dict[str, Any]]:
    data = [
        row
        for row in rows
        if str(row.get("split")) == split and abs(float(row.get("target_false_event_rate", -1)) - float(target_fpr)) < 1e-12
    ]
    methods = sorted({str(row["method"]) for row in data})
    out: list[dict[str, Any]] = []
    for method in methods:
        subset = [row for row in data if str(row["method"]) == method]
        h1 = [row for row in subset if str(row["top_level_label"]) == "H1"]
        h0 = [row for row in subset if str(row["top_level_label"]) == "H0"]
        out.append(
            {
                "method": method,
                "split": split,
                "target_false_event_rate": float(target_fpr),
                "num_rows": len(subset),
                "pd_event": _mean_bool(row.get("detected_positive") for row in h1),
                "h0_event_fpr": _mean_bool(row.get("false_event") for row in h0),
                "mean_brier": _mean(row.get("brier") for row in subset),
                "mean_ece": _mean(row.get("ece") for row in subset),
                "mean_false_dropout_rate": _mean(row.get("false_dropout_rate") for row in h1),
                "mean_runtime_seconds": _mean(row.get("runtime_seconds") for row in subset),
            }
        )
    return sorted(out, key=lambda row: (-(row["pd_event"] or 0.0), row["h0_event_fpr"] if row["h0_event_fpr"] is not None else 1.0))


def write_rows_csv(rows: list[Mapping[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(str(key))
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_score_artifacts(
    rows: list[Mapping[str, Any]],
    thresholds: Mapping[str, Any],
    out_dir: str | Path,
    *,
    leaderboard: list[Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    leaderboard_rows = leaderboard if leaderboard is not None else aggregate_leaderboard(rows)
    paths = {
        "case_metrics_csv": out / "case_metrics.csv",
        "leaderboard_csv": out / "leaderboard.csv",
        "thresholds_json": out / "thresholds.json",
    }
    write_rows_csv(rows, paths["case_metrics_csv"])
    write_rows_csv(list(leaderboard_rows), paths["leaderboard_csv"])
    paths["thresholds_json"].write_text(json.dumps(thresholds, indent=2, sort_keys=True), encoding="utf-8")
    return {key: str(path) for key, path in paths.items()}
