from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return float(parsed) if np.isfinite(parsed) else None


def _finite_min(values: pd.Series) -> float | None:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    return None if finite.empty else float(finite.min())


def _finite_max(values: pd.Series) -> float | None:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    return None if finite.empty else float(finite.max())


def _finite_median(values: pd.Series) -> float | None:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    return None if finite.empty else float(finite.median())


def _mode_text(values: pd.Series) -> str:
    if values.empty:
        return ""
    modes = values.astype(str).mode()
    return "" if modes.empty else str(modes.iloc[0])


def _score_kind(scorer: str) -> str:
    return "diagnostic_source_delta" if str(scorer).startswith("source_delta_") else "deployable"


def _required_columns(df: pd.DataFrame, required: set[str], *, name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _boundary_case_ids(boundary_cases: pd.DataFrame) -> set[str]:
    _required_columns(boundary_cases, {"case_id", "case_class"}, name="boundary cases")
    rows = boundary_cases.copy()
    if "case_label" in rows.columns:
        rows = rows[rows["case_label"].astype(int) == 0]
    else:
        rows = rows[~rows["case_class"].astype(str).str.startswith("H1")]
    case_ids = set(rows["case_id"].astype(str).tolist())
    if not case_ids:
        raise ValueError("no H0 boundary case IDs found")
    return case_ids


def scorer_sweep(
    event_scores: pd.DataFrame,
    boundary_case_ids: set[str],
    *,
    target_fpr: float,
    max_boundary_alerts: int,
) -> pd.DataFrame:
    required = {
        "feature_set",
        "case_id",
        "case_label",
        "split",
        "target_fpr",
        "event_scorer",
        "event_score",
        "event_threshold",
        "event_alert",
    }
    _required_columns(event_scores, required, name="event scores")
    rows = event_scores[np.isclose(event_scores["target_fpr"].astype(float), float(target_fpr))].copy()
    if rows.empty:
        raise ValueError(f"no event rows for target_fpr={target_fpr}")
    rows["event_alert_bool"] = rows["event_alert"].map(_coerce_bool)
    rows["margin"] = rows["event_score"].astype(float) - rows["event_threshold"].astype(float)
    rows["is_boundary_h0"] = rows["case_id"].astype(str).isin(boundary_case_ids)
    rows["is_test"] = rows["split"].astype(str) == "test"
    rows["is_validation"] = rows["split"].astype(str) == "validation"
    rows["is_h1"] = rows["case_label"].astype(int) == 1
    rows["is_h0"] = rows["case_label"].astype(int) == 0

    out: list[dict[str, Any]] = []
    for (feature_set, scorer), group in rows.groupby(["feature_set", "event_scorer"]):
        boundary = group[group["is_boundary_h0"]]
        test_h1 = group[group["is_test"] & group["is_h1"]]
        test_h0 = group[group["is_test"] & group["is_h0"]]
        validation_h0 = group[group["is_validation"] & group["is_h0"]]
        boundary_alerts = int(boundary["event_alert_bool"].sum())
        test_h1_alerts = int(test_h1["event_alert_bool"].sum())
        test_h0_alerts = int(test_h0["event_alert_bool"].sum())
        validation_h0_alerts = int(validation_h0["event_alert_bool"].sum())
        test_h1_cases = int(test_h1["case_id"].nunique())
        test_h0_cases = int(test_h0["case_id"].nunique())
        row = {
            "feature_set": str(feature_set),
            "event_scorer": str(scorer),
            "scorer_kind": _score_kind(str(scorer)),
            "target_fpr": float(target_fpr),
            "threshold_policy": _mode_text(group.get("event_threshold_policy", pd.Series(dtype=str))),
            "boundary_case_count": int(boundary["case_id"].nunique()),
            "boundary_alert_count": boundary_alerts,
            "boundary_passed": bool(boundary_alerts <= int(max_boundary_alerts)),
            "boundary_max_score": _finite_max(boundary["event_score"]),
            "boundary_max_margin": _finite_max(boundary["margin"]),
            "test_h1_case_count": test_h1_cases,
            "test_h1_alert_count": test_h1_alerts,
            "test_h1_pd": None if test_h1_cases == 0 else float(test_h1_alerts / max(1, test_h1_cases)),
            "test_h1_min_margin": _finite_min(test_h1["margin"]),
            "test_h1_median_margin": _finite_median(test_h1["margin"]),
            "test_h1_max_margin": _finite_max(test_h1["margin"]),
            "test_h0_case_count": test_h0_cases,
            "test_h0_alert_count": test_h0_alerts,
            "test_h0_fpr": None if test_h0_cases == 0 else float(test_h0_alerts / max(1, test_h0_cases)),
            "validation_h0_alert_count": validation_h0_alerts,
            "validation_h0_case_count": int(validation_h0["case_id"].nunique()),
        }
        min_margin = row["test_h1_min_margin"]
        row["selection_score"] = (
            -1.0e9
            if not row["boundary_passed"] or min_margin is None
            else float(row["test_h1_pd"] or 0.0) * 1.0e6
            + float(min_margin) * 1.0e3
            - float(test_h0_alerts) * 10.0
            - float(validation_h0_alerts)
        )
        out.append(row)

    result = pd.DataFrame(out)
    if result.empty:
        raise ValueError("no scorer sweep rows were produced")
    return result.sort_values(
        by=["boundary_passed", "test_h1_pd", "test_h1_min_margin", "test_h0_alert_count", "validation_h0_alert_count"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)


def _best_row(rows: pd.DataFrame, *, scorer_kind: str) -> dict[str, Any] | None:
    candidates = rows[(rows["scorer_kind"] == scorer_kind) & (rows["boundary_passed"])].copy()
    if candidates.empty:
        return None
    candidates = candidates.sort_values(
        by=["test_h1_pd", "test_h1_min_margin", "test_h0_alert_count", "validation_h0_alert_count"],
        ascending=[False, False, True, True],
    )
    return _jsonable(candidates.iloc[0].to_dict())


def _jsonable(record: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, (np.bool_, bool)):
            out[key] = bool(value)
        elif isinstance(value, (np.integer, int)):
            out[key] = int(value)
        elif isinstance(value, (np.floating, float)):
            out[key] = None if not np.isfinite(float(value)) else float(value)
        elif pd.isna(value):
            out[key] = None
        else:
            out[key] = value
    return out


def _markdown_table(rows: pd.DataFrame, *, limit: int = 16) -> str:
    cols = [
        "feature_set",
        "event_scorer",
        "scorer_kind",
        "boundary_alert_count",
        "test_h1_pd",
        "test_h1_min_margin",
        "test_h0_alert_count",
        "threshold_policy",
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


def build_boundary_scorer_sweep(
    *,
    event_scores_csv: Path,
    boundary_cases_csv: Path,
    out_dir: Path,
    target_fpr: float,
    max_boundary_alerts: int,
) -> dict[str, Any]:
    event_scores = pd.read_csv(event_scores_csv)
    boundary_cases = pd.read_csv(boundary_cases_csv)
    boundary_ids = _boundary_case_ids(boundary_cases)
    sweep = scorer_sweep(
        event_scores,
        boundary_ids,
        target_fpr=target_fpr,
        max_boundary_alerts=max_boundary_alerts,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "boundary_constrained_scorer_sweep.csv"
    json_path = out_dir / "boundary_constrained_scorer_sweep.json"
    md_path = out_dir / "boundary_constrained_scorer_sweep.md"
    sweep.to_csv(csv_path, index=False)

    best_deployable = _best_row(sweep, scorer_kind="deployable")
    best_diagnostic = _best_row(sweep, scorer_kind="diagnostic_source_delta")
    payload = {
        "event_scores_csv": str(event_scores_csv),
        "boundary_cases_csv": str(boundary_cases_csv),
        "target_fpr": float(target_fpr),
        "max_boundary_alerts": int(max_boundary_alerts),
        "boundary_case_count": int(len(boundary_ids)),
        "num_candidates": int(len(sweep)),
        "best_deployable": best_deployable,
        "best_diagnostic_source_delta": best_diagnostic,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = [
        "# Boundary-Constrained Scorer Sweep",
        "",
        f"- event_scores: `{event_scores_csv}`",
        f"- boundary_cases: `{boundary_cases_csv}`",
        f"- target_fpr: `{target_fpr}`",
        f"- max_boundary_alerts: `{max_boundary_alerts}`",
        f"- boundary_case_count: `{len(boundary_ids)}`",
        "",
        "## Best Deployable",
        "",
        "```json",
        json.dumps(best_deployable, indent=2, sort_keys=True),
        "```",
        "",
        "## Best Diagnostic Source-Delta",
        "",
        "```json",
        json.dumps(best_diagnostic, indent=2, sort_keys=True),
        "```",
        "",
        "## Top Candidates",
        "",
        _markdown_table(sweep),
        "",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")

    summary = {
        **payload,
        "sweep_csv": str(csv_path),
        "sweep_json": str(json_path),
        "sweep_markdown": str(md_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank RVFM event scorers under an H0-boundary zero-alert constraint.")
    parser.add_argument("--event-scores", type=Path, required=True)
    parser.add_argument("--boundary-cases", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--max-boundary-alerts", type=int, default=0)
    args = parser.parse_args()

    summary = build_boundary_scorer_sweep(
        event_scores_csv=args.event_scores,
        boundary_cases_csv=args.boundary_cases,
        out_dir=args.out_dir,
        target_fpr=float(args.target_fpr),
        max_boundary_alerts=max(0, int(args.max_boundary_alerts)),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
