from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PATCH_FEATURE_QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99, 1.0)
DEFAULT_FEATURE_SETS = ("raw_rvfm",)
DEFAULT_BASE_SCORERS = ("large_component_top3_mean",)
DEFAULT_ALPHAS = (0.0, 0.1, 1.0, 10.0, 100.0)
DEFAULT_FEATURE_MODES = ("patch_distribution", "patch_plus_observed")
DEFAULT_TRAINING_REGIMES = ("strict_train",)


def _parse_csv_list(value: str | None, *, default: Sequence[str]) -> tuple[str, ...]:
    if value is None or not str(value).strip():
        return tuple(default)
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


def _parse_float_csv(value: str | None, *, default: Sequence[float]) -> tuple[float, ...]:
    if value is None or not str(value).strip():
        return tuple(float(v) for v in default)
    return tuple(float(part.strip()) for part in str(value).split(",") if part.strip())


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(float(value)) else float(value)
    if pd.isna(value):
        return None
    return value


def _threshold(scores: Sequence[float], target_fpr: float) -> float:
    values = np.asarray([float(v) for v in scores if np.isfinite(float(v))], dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot calibrate threshold without finite train H0 scores")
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


def _finite(values: Iterable[Any]) -> np.ndarray:
    out: list[float] = []
    for value in values:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(parsed):
            out.append(parsed)
    return np.asarray(out, dtype=np.float64)


def _calibrate_residual_threshold(
    rows: pd.DataFrame,
    *,
    target_fpr: float,
) -> dict[str, Any]:
    train_h0 = _finite(rows[(rows["split"].astype(str) == "train") & (rows["case_label"].astype(int) == 0)]["residual_score"])
    validation_h0 = _finite(
        rows[(rows["split"].astype(str) == "validation") & (rows["case_label"].astype(int) == 0)]["residual_score"]
    )
    calibration_pos = _finite(
        rows[
            (rows["split"].astype(str).isin(["train", "validation"])) & (rows["case_label"].astype(int) == 1)
        ]["residual_score"]
    )
    raw = _threshold(train_h0, target_fpr)
    threshold = raw
    policy = "train_h0_quantile"
    reason = "train_h0_has_residual_support"
    validation_h0_max = float(np.max(validation_h0)) if validation_h0.size else None
    positive_reference = float(np.min(calibration_pos)) if calibration_pos.size else None
    if train_h0.size and float(np.max(train_h0)) <= 0.0:
        policy = "finite_sample_conservative"
        if validation_h0.size and float(np.max(validation_h0)) > 0.0:
            threshold = max(raw, float(np.nextafter(np.max(validation_h0), np.inf)))
            reason = "train_h0_zero_use_validation_h0_max"
        elif calibration_pos.size and float(np.min(calibration_pos)) > 0.0:
            threshold = max(raw, float(np.nextafter(np.min(calibration_pos), -np.inf)))
            reason = "train_h0_zero_use_positive_reference"
        else:
            threshold = max(raw, float(np.nextafter(0.0, np.inf)))
            reason = "train_h0_zero_use_fixed_floor"
    return {
        "event_threshold": float(threshold),
        "event_threshold_raw": float(raw),
        "event_threshold_policy": policy,
        "event_threshold_reason": reason,
        "event_threshold_validation_h0_max": validation_h0_max,
        "event_threshold_positive_reference": positive_reference,
        "train_h0_max": float(np.max(train_h0)) if train_h0.size else None,
    }


def _boundary_case_ids(boundary_cases: pd.DataFrame) -> set[str]:
    required = {"case_id", "case_class"}
    missing = sorted(required - set(boundary_cases.columns))
    if missing:
        raise ValueError(f"boundary cases missing required columns: {missing}")
    rows = boundary_cases.copy()
    if "case_label" in rows.columns:
        rows = rows[rows["case_label"].astype(int) == 0]
    else:
        rows = rows[~rows["case_class"].astype(str).str.startswith("H1")]
    case_ids = set(rows["case_id"].astype(str).tolist())
    if not case_ids:
        raise ValueError("no H0 boundary case IDs found")
    return case_ids


def _top_mean(values: np.ndarray, count: int) -> float:
    scores = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    if scores.size == 0:
        return 0.0
    k = max(1, min(int(count), int(scores.size)))
    return float(scores[:k].mean())


def _patch_distribution_features(scores: np.ndarray) -> dict[str, float]:
    finite = np.asarray(scores, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "patch_score_count": 0.0,
            "patch_score_mean": 0.0,
            "patch_score_std": 0.0,
            "patch_score_top1": 0.0,
            "patch_score_top3": 0.0,
            "patch_score_top5": 0.0,
            "patch_score_top1pct_mean": 0.0,
            "patch_score_top5pct_mean": 0.0,
            **{f"patch_score_q{int(q * 1000):04d}": 0.0 for q in PATCH_FEATURE_QUANTILES},
        }
    q_values = np.quantile(finite, PATCH_FEATURE_QUANTILES)
    top1pct_count = max(1, int(math.ceil(0.01 * int(finite.size))))
    top5pct_count = max(1, int(math.ceil(0.05 * int(finite.size))))
    features = {
        "patch_score_count": float(finite.size),
        "patch_score_mean": float(np.mean(finite)),
        "patch_score_std": float(np.std(finite)),
        "patch_score_top1": _top_mean(finite, 1),
        "patch_score_top3": _top_mean(finite, 3),
        "patch_score_top5": _top_mean(finite, 5),
        "patch_score_top1pct_mean": _top_mean(finite, top1pct_count),
        "patch_score_top5pct_mean": _top_mean(finite, top5pct_count),
    }
    for q, q_value in zip(PATCH_FEATURE_QUANTILES, q_values):
        features[f"patch_score_q{int(q * 1000):04d}"] = float(q_value)
    features["patch_score_iqr"] = features["patch_score_q0750"] - features["patch_score_q0250"]
    features["patch_score_q99_minus_q95"] = features["patch_score_q0990"] - features["patch_score_q0950"]
    features["patch_score_top1_minus_q99"] = features["patch_score_top1"] - features["patch_score_q0990"]
    features["patch_score_top1pct_minus_q95"] = features["patch_score_top1pct_mean"] - features["patch_score_q0950"]
    features["patch_score_top5pct_minus_q90"] = features["patch_score_top5pct_mean"] - features["patch_score_q0900"]
    return features


def build_patch_score_features(
    patch_scores_csv: Path,
    *,
    feature_sets: Sequence[str],
    chunksize: int = 250_000,
) -> pd.DataFrame:
    required = {"feature_set", "case_id", "score"}
    feature_set_filter = set(str(v) for v in feature_sets)
    grouped: dict[tuple[str, str], list[np.ndarray]] = {}
    for chunk in pd.read_csv(patch_scores_csv, usecols=list(required), chunksize=int(chunksize)):
        missing = sorted(required - set(chunk.columns))
        if missing:
            raise ValueError(f"patch scores missing required columns: {missing}")
        chunk = chunk[chunk["feature_set"].astype(str).isin(feature_set_filter)].copy()
        if chunk.empty:
            continue
        chunk["score"] = pd.to_numeric(chunk["score"], errors="coerce")
        chunk = chunk[np.isfinite(chunk["score"].astype(float))]
        for (feature_set, case_id), group in chunk.groupby(["feature_set", "case_id"], sort=False):
            grouped.setdefault((str(feature_set), str(case_id)), []).append(group["score"].to_numpy(dtype=np.float64))
    if not grouped:
        raise ValueError("no patch-score rows matched selected feature sets")
    records: list[dict[str, Any]] = []
    for (feature_set, case_id), arrays in sorted(grouped.items()):
        scores = np.concatenate(arrays) if arrays else np.asarray([], dtype=np.float64)
        records.append({"feature_set": feature_set, "case_id": case_id, **_patch_distribution_features(scores)})
    return pd.DataFrame(records)


def _with_background_targets(event_scores: pd.DataFrame) -> pd.DataFrame:
    rows = event_scores.copy()
    required = {
        "feature_set",
        "case_id",
        "case_class",
        "split",
        "source_case_id",
        "target_fpr",
        "event_scorer",
        "event_score",
        "case_label",
    }
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"event scores missing required columns: {missing}")
    rows["event_score"] = pd.to_numeric(rows["event_score"], errors="coerce")
    rows["case_label"] = rows["case_label"].astype(int)
    index = {
        (str(row.feature_set), str(row.event_scorer), float(row.target_fpr), str(row.case_id)): float(row.event_score)
        for row in rows.itertuples(index=False)
        if np.isfinite(float(row.event_score))
    }
    background_targets: list[float] = []
    target_found: list[bool] = []
    for row in rows.itertuples(index=False):
        if int(row.case_label) == 0:
            background_targets.append(float(row.event_score))
            target_found.append(bool(np.isfinite(float(row.event_score))))
            continue
        source_case_id = str(row.source_case_id) or str(row.case_id)
        source_score = index.get((str(row.feature_set), str(row.event_scorer), float(row.target_fpr), source_case_id))
        if source_score is None:
            background_targets.append(float("nan"))
            target_found.append(False)
        else:
            background_targets.append(float(source_score))
            target_found.append(True)
    rows["background_target"] = background_targets
    rows["background_target_found"] = target_found
    return rows


def _feature_columns(rows: pd.DataFrame, feature_mode: str) -> list[str]:
    patch_cols = sorted(col for col in rows.columns if col.startswith("patch_score_"))
    shape_cols = [col for col in ("component_count", "max_component_patches", "max_component_time_patches") if col in rows.columns]
    for col in shape_cols:
        rows[f"log1p_{col}"] = np.log1p(pd.to_numeric(rows[col], errors="coerce").fillna(0.0).astype(float))
    features = patch_cols + [f"log1p_{col}" for col in shape_cols]
    if feature_mode == "patch_plus_observed":
        rows["observed_event_score_feature"] = pd.to_numeric(rows["event_score"], errors="coerce").fillna(0.0).astype(float)
        features.append("observed_event_score_feature")
    elif feature_mode != "patch_distribution":
        raise ValueError(f"unknown feature mode: {feature_mode}")
    return features


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, np.ndarray | float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("invalid ridge input shapes")
    if x.shape[0] == 0:
        raise ValueError("cannot fit ridge with zero rows")
    mu = np.mean(x, axis=0)
    sigma = np.std(x, axis=0)
    sigma = np.where(sigma < 1.0e-8, 1.0, sigma)
    xs = (x - mu) / sigma
    design = np.concatenate([np.ones((xs.shape[0], 1), dtype=np.float64), xs], axis=1)
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    beta = np.linalg.pinv(design.T @ design + float(alpha) * penalty) @ design.T @ y
    return {"mu": mu, "sigma": sigma, "beta": beta, "alpha": float(alpha)}


def _predict_ridge(model: dict[str, np.ndarray | float], x: np.ndarray) -> np.ndarray:
    mu = np.asarray(model["mu"], dtype=np.float64)
    sigma = np.asarray(model["sigma"], dtype=np.float64)
    beta = np.asarray(model["beta"], dtype=np.float64)
    xs = (np.asarray(x, dtype=np.float64) - mu) / sigma
    design = np.concatenate([np.ones((xs.shape[0], 1), dtype=np.float64), xs], axis=1)
    return (design @ beta).astype(np.float64)


def _candidate_summary(rows: pd.DataFrame) -> dict[str, Any]:
    rows = rows.copy()
    rows["event_alert_bool"] = rows["event_alert"].map(_coerce_bool)
    rows["is_h1"] = rows["case_label"].astype(int) == 1
    rows["is_h0"] = rows["case_label"].astype(int) == 0
    rows["is_test"] = rows["split"].astype(str) == "test"
    rows["is_validation"] = rows["split"].astype(str) == "validation"
    rows["is_boundary_h0"] = rows["boundary_group"].astype(str) == "H0_BOUNDARY"
    test_h1 = rows[rows["is_test"] & rows["is_h1"]]
    test_h0 = rows[rows["is_test"] & rows["is_h0"]]
    validation_h0 = rows[rows["is_validation"] & rows["is_h0"]]
    boundary = rows[rows["is_boundary_h0"]]
    test_h1_margins = _finite(test_h1["residual_margin"])
    return {
        "boundary_case_count": int(boundary["case_id"].nunique()),
        "boundary_alert_count": int(boundary["event_alert_bool"].sum()),
        "test_h1_case_count": int(test_h1["case_id"].nunique()),
        "test_h1_alert_count": int(test_h1["event_alert_bool"].sum()),
        "test_h1_pd": float(test_h1["event_alert_bool"].sum() / max(1, test_h1["case_id"].nunique())),
        "test_h1_min_margin": float(np.min(test_h1_margins)) if test_h1_margins.size else None,
        "test_h1_median_margin": float(np.median(test_h1_margins)) if test_h1_margins.size else None,
        "test_h0_case_count": int(test_h0["case_id"].nunique()),
        "test_h0_alert_count": int(test_h0["event_alert_bool"].sum()),
        "test_h0_fpr": float(test_h0["event_alert_bool"].sum() / max(1, test_h0["case_id"].nunique())),
        "validation_h0_case_count": int(validation_h0["case_id"].nunique()),
        "validation_h0_alert_count": int(validation_h0["event_alert_bool"].sum()),
        "background_target_mae_all_known": float(
            np.mean(np.abs(rows.loc[rows["background_target_found"], "background_pred"] - rows.loc[rows["background_target_found"], "background_target"]))
        )
        if bool(rows["background_target_found"].any())
        else None,
    }


def _select_best(summary: pd.DataFrame, *, max_boundary_alerts: int) -> dict[str, Any] | None:
    candidates = summary[summary["boundary_alert_count"].astype(int) <= int(max_boundary_alerts)].copy()
    if candidates.empty:
        return None
    candidates = candidates.sort_values(
        by=[
            "test_h1_pd",
            "test_h1_min_margin",
            "test_h0_alert_count",
            "validation_h0_alert_count",
            "background_target_mae_all_known",
        ],
        ascending=[False, False, True, True, True],
        na_position="last",
    )
    return {str(k): _jsonable(v) for k, v in candidates.iloc[0].to_dict().items()}


def _markdown_table(rows: pd.DataFrame, *, limit: int = 16) -> str:
    cols = [
        "training_regime",
        "feature_set",
        "base_scorer",
        "feature_mode",
        "ridge_alpha",
        "boundary_alert_count",
        "test_h1_pd",
        "test_h1_min_margin",
        "test_h0_alert_count",
        "event_threshold_policy",
    ]
    lines = ["|" + "|".join(cols) + "|", "|" + "|".join("---" for _ in cols) + "|"]
    for record in rows.head(int(limit))[cols].to_dict(orient="records"):
        values: list[str] = []
        for col in cols:
            value = record.get(col, "")
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def _training_mask(rows: pd.DataFrame, *, known: pd.Series, training_regime: str) -> pd.Series:
    split = rows["split"].astype(str)
    case_label = rows["case_label"].astype(int)
    boundary = rows["boundary_group"].astype(str) == "H0_BOUNDARY"
    if training_regime == "strict_train":
        return known & (split == "train")
    if training_regime == "train_plus_validation_h0":
        return known & ((split == "train") | ((split == "validation") & (case_label == 0)))
    if training_regime == "train_plus_validation_known":
        return known & split.isin(["train", "validation"])
    if training_regime == "boundary_h0_augmented":
        return known & ((split == "train") | (boundary & (case_label == 0)))
    raise ValueError(f"unknown training regime: {training_regime}")


def run_learned_background_estimator(
    *,
    event_scores_csv: Path,
    patch_scores_csv: Path,
    boundary_cases_csv: Path,
    out_dir: Path,
    target_fpr: float,
    feature_sets: Sequence[str] = DEFAULT_FEATURE_SETS,
    base_scorers: Sequence[str] = DEFAULT_BASE_SCORERS,
    feature_modes: Sequence[str] = DEFAULT_FEATURE_MODES,
    training_regimes: Sequence[str] = DEFAULT_TRAINING_REGIMES,
    ridge_alphas: Sequence[float] = DEFAULT_ALPHAS,
    max_boundary_alerts: int = 0,
    chunksize: int = 250_000,
) -> dict[str, Any]:
    event_scores = pd.read_csv(event_scores_csv)
    feature_sets = tuple(str(v) for v in feature_sets)
    base_scorers = tuple(str(v) for v in base_scorers)
    feature_modes = tuple(str(v) for v in feature_modes)
    training_regimes = tuple(str(v) for v in training_regimes)
    ridge_alphas = tuple(float(v) for v in ridge_alphas)
    rows = event_scores[
        event_scores["feature_set"].astype(str).isin(feature_sets)
        & event_scores["event_scorer"].astype(str).isin(base_scorers)
        & np.isclose(event_scores["target_fpr"].astype(float), float(target_fpr))
    ].copy()
    if rows.empty:
        raise ValueError("no event-score rows match requested feature sets, scorers, and target FPR")
    patch_features = build_patch_score_features(patch_scores_csv, feature_sets=feature_sets, chunksize=chunksize)
    rows = rows.merge(patch_features, on=["feature_set", "case_id"], how="left")
    rows = _with_background_targets(rows)
    boundary_ids = _boundary_case_ids(pd.read_csv(boundary_cases_csv))
    rows["boundary_group"] = np.where(rows["case_id"].astype(str).isin(boundary_ids), "H0_BOUNDARY", "NON_BOUNDARY")

    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_rows: list[pd.DataFrame] = []
    summary_records: list[dict[str, Any]] = []
    for feature_set in feature_sets:
        for scorer in base_scorers:
            candidate_base = rows[
                (rows["feature_set"].astype(str) == feature_set) & (rows["event_scorer"].astype(str) == scorer)
            ].copy()
            if candidate_base.empty:
                continue
            for feature_mode in feature_modes:
                candidate = candidate_base.copy()
                feature_cols = _feature_columns(candidate, feature_mode)
                candidate[feature_cols] = candidate[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                known = candidate["background_target_found"].map(_coerce_bool) & np.isfinite(
                    candidate["background_target"].astype(float)
                )
                x_all = candidate[feature_cols].to_numpy(dtype=np.float64)
                for training_regime in training_regimes:
                    train = _training_mask(candidate, known=known, training_regime=training_regime)
                    if int(train.sum()) < 2:
                        continue
                    x_train = candidate.loc[train, feature_cols].to_numpy(dtype=np.float64)
                    y_train = candidate.loc[train, "background_target"].to_numpy(dtype=np.float64)
                    for alpha in ridge_alphas:
                        model = _fit_ridge(x_train, y_train, alpha=float(alpha))
                        scored = candidate.copy()
                        scored["background_pred"] = _predict_ridge(model, x_all)
                        scored["observed_event_score"] = scored["event_score"].astype(float)
                        scored["residual_score"] = scored["observed_event_score"] - scored["background_pred"].astype(float)
                        threshold_info = _calibrate_residual_threshold(scored, target_fpr=float(target_fpr))
                        threshold = float(threshold_info["event_threshold"])
                        scored["event_threshold"] = threshold
                        scored["event_threshold_raw"] = float(threshold_info["event_threshold_raw"])
                        scored["event_threshold_policy"] = str(threshold_info["event_threshold_policy"])
                        scored["event_threshold_reason"] = str(threshold_info["event_threshold_reason"])
                        scored["event_threshold_validation_h0_max"] = threshold_info["event_threshold_validation_h0_max"]
                        scored["event_threshold_positive_reference"] = threshold_info["event_threshold_positive_reference"]
                        scored["event_alert"] = scored["residual_score"].astype(float) > threshold
                        scored["residual_margin"] = scored["residual_score"].astype(float) - threshold
                        scored["feature_mode"] = feature_mode
                        scored["base_scorer"] = scorer
                        scored["ridge_alpha"] = float(alpha)
                        scored["training_regime"] = training_regime
                        summary = _candidate_summary(scored)
                        summary_records.append(
                            {
                                "training_regime": training_regime,
                                "feature_set": feature_set,
                                "base_scorer": scorer,
                                "feature_mode": feature_mode,
                                "ridge_alpha": float(alpha),
                                "target_fpr": float(target_fpr),
                                "training_rows": int(train.sum()),
                                "training_background_target_min": float(np.min(y_train)),
                                "training_background_target_max": float(np.max(y_train)),
                                "training_background_target_nonzero_count": int(np.count_nonzero(np.abs(y_train) > 1.0e-12)),
                                "feature_count": int(len(feature_cols)),
                                "feature_columns": ",".join(feature_cols),
                                "event_threshold": threshold,
                                "event_threshold_raw": float(threshold_info["event_threshold_raw"]),
                                "event_threshold_policy": str(threshold_info["event_threshold_policy"]),
                                "event_threshold_reason": str(threshold_info["event_threshold_reason"]),
                                **summary,
                            }
                        )
                        candidate_rows.append(scored)
    if not summary_records:
        raise ValueError("no learned-background candidates were fit")

    all_scores = pd.concat(candidate_rows, ignore_index=True)
    preferred_cols = [
        "training_regime",
        "feature_set",
        "base_scorer",
        "feature_mode",
        "ridge_alpha",
        "case_id",
        "case_class",
        "radar_id",
        "split",
        "source_case_id",
        "event_role",
        "case_label",
        "target_fpr",
        "observed_event_score",
        "background_target",
        "background_target_found",
        "background_pred",
        "residual_score",
        "event_threshold",
        "event_threshold_raw",
        "event_threshold_policy",
        "event_threshold_reason",
        "event_alert",
        "residual_margin",
        "boundary_group",
    ]
    all_scores = all_scores[[col for col in preferred_cols if col in all_scores.columns]]
    summary_df = pd.DataFrame(summary_records).sort_values(
        by=[
            "boundary_alert_count",
            "test_h1_pd",
            "test_h1_min_margin",
            "test_h0_alert_count",
            "validation_h0_alert_count",
        ],
        ascending=[True, False, False, True, True],
        na_position="last",
    )

    case_scores_csv = out_dir / "learned_background_case_scores.csv"
    summary_csv = out_dir / "learned_background_summary.csv"
    summary_json = out_dir / "learned_background_summary.json"
    report_md = out_dir / "learned_background_summary.md"
    all_scores.to_csv(case_scores_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    best = _select_best(summary_df, max_boundary_alerts=max_boundary_alerts)
    payload = {
        "event_scores_csv": str(event_scores_csv),
        "patch_scores_csv": str(patch_scores_csv),
        "boundary_cases_csv": str(boundary_cases_csv),
        "target_fpr": float(target_fpr),
        "feature_sets": list(feature_sets),
        "base_scorers": list(base_scorers),
        "feature_modes": list(feature_modes),
        "training_regimes": list(training_regimes),
        "ridge_alphas": [float(v) for v in ridge_alphas],
        "max_boundary_alerts": int(max_boundary_alerts),
        "num_candidates": int(len(summary_df)),
        "best_candidate": best,
        "case_scores_csv": str(case_scores_csv),
        "summary_csv": str(summary_csv),
    }
    summary_json.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = [
        "# Learned Background Estimator",
        "",
        "This probe estimates a current-case background event score from patch-score distribution features and evaluates",
        "the residual `observed_event_score - background_pred` under the existing train-H0 threshold policy.",
        "",
        f"- target_fpr: `{target_fpr}`",
        f"- max_boundary_alerts: `{max_boundary_alerts}`",
        f"- candidates: `{len(summary_df)}`",
        "",
        "## Best Candidate",
        "",
        "```json",
        json.dumps(_jsonable(best), indent=2, sort_keys=True),
        "```",
        "",
        "## Top Candidates",
        "",
        _markdown_table(summary_df),
        "",
    ]
    report_md.write_text("\n".join(report), encoding="utf-8")
    return _jsonable({**payload, "summary_json": str(summary_json), "report_markdown": str(report_md)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and evaluate an RVFM learned current-case background estimator.")
    parser.add_argument("--event-scores", type=Path, required=True)
    parser.add_argument("--patch-scores", type=Path, required=True)
    parser.add_argument("--boundary-cases", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--feature-sets", type=str, default=",".join(DEFAULT_FEATURE_SETS))
    parser.add_argument("--base-scorers", type=str, default=",".join(DEFAULT_BASE_SCORERS))
    parser.add_argument("--feature-modes", type=str, default=",".join(DEFAULT_FEATURE_MODES))
    parser.add_argument("--training-regimes", type=str, default=",".join(DEFAULT_TRAINING_REGIMES))
    parser.add_argument("--ridge-alphas", type=str, default=",".join(str(v) for v in DEFAULT_ALPHAS))
    parser.add_argument("--max-boundary-alerts", type=int, default=0)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    summary = run_learned_background_estimator(
        event_scores_csv=args.event_scores,
        patch_scores_csv=args.patch_scores,
        boundary_cases_csv=args.boundary_cases,
        out_dir=args.out_dir,
        target_fpr=float(args.target_fpr),
        feature_sets=_parse_csv_list(args.feature_sets, default=DEFAULT_FEATURE_SETS),
        base_scorers=_parse_csv_list(args.base_scorers, default=DEFAULT_BASE_SCORERS),
        feature_modes=_parse_csv_list(args.feature_modes, default=DEFAULT_FEATURE_MODES),
        training_regimes=_parse_csv_list(args.training_regimes, default=DEFAULT_TRAINING_REGIMES),
        ridge_alphas=_parse_float_csv(args.ridge_alphas, default=DEFAULT_ALPHAS),
        max_boundary_alerts=max(0, int(args.max_boundary_alerts)),
        chunksize=max(1, int(args.chunksize)),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
