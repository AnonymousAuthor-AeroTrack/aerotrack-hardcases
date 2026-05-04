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


BOUNDARY_GROUP = "H0_BOUNDARY"
NON_BOUNDARY_GROUP = "NON_BOUNDARY"


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if np.isfinite(parsed) else default


def _filter_boundary_h0(boundary_cases: pd.DataFrame) -> pd.DataFrame:
    required = {"case_id", "case_class", "split", "selection_bucket", "event_score", "event_threshold", "margin"}
    missing = sorted(required - set(boundary_cases.columns))
    if missing:
        raise ValueError(f"boundary cases missing required columns: {missing}")

    rows = boundary_cases.copy()
    if "case_label" in rows.columns:
        rows = rows[rows["case_label"].astype(int) == 0].copy()
    else:
        rows = rows[~rows["case_class"].astype(str).str.startswith("H1")].copy()
    if rows.empty:
        raise ValueError("no H0 boundary rows found")
    rows = rows.drop_duplicates(subset=["case_id"], keep="first").copy()
    rows["boundary_group"] = BOUNDARY_GROUP
    rows["review_label"] = "hard_negative"
    rows["review_status"] = "unreviewed"
    rows["preserve_zero_alert"] = True
    return rows


def _jsonable_record(record: dict[str, Any]) -> dict[str, Any]:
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


def _write_boundary_manifest(rows: pd.DataFrame, path: Path, *, feature_set: str, scorer: str, target_fpr: float) -> None:
    manifest_fields = (
        "case_id",
        "case_class",
        "split",
        "event_role",
        "selection_bucket",
        "panel_path",
        "event_score",
        "event_threshold",
        "margin",
        "top_patch_score",
        "top_patch_path",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in rows.to_dict(orient="records"):
            payload = {
                "boundary_group": BOUNDARY_GROUP,
                "review_label": "hard_negative",
                "review_status": "unreviewed",
                "preserve_zero_alert": True,
                "feature_set": feature_set,
                "event_scorer": scorer,
                "target_fpr": float(target_fpr),
            }
            for field in manifest_fields:
                if field in record:
                    payload[field] = record[field]
            handle.write(json.dumps(_jsonable_record(payload), sort_keys=True) + "\n")


def _write_review_sidecar(rows: pd.DataFrame, path: Path) -> None:
    preferred = [
        "boundary_group",
        "case_id",
        "case_class",
        "split",
        "event_role",
        "selection_bucket",
        "event_score",
        "event_threshold",
        "margin",
        "top_patch_score",
        "top_patch_t",
        "top_patch_azimuth",
        "top_patch_range",
        "panel_path",
        "review_label",
        "review_status",
        "preserve_zero_alert",
    ]
    cols = [col for col in preferred if col in rows.columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    rows[cols].to_csv(path, index=False)


def _annotated_event_scores(
    event_scores: pd.DataFrame,
    boundary_rows: pd.DataFrame,
    *,
    out_path: Path,
) -> pd.DataFrame:
    boundary = boundary_rows[
        [
            "case_id",
            "boundary_group",
            "review_label",
            "review_status",
            "selection_bucket",
            "preserve_zero_alert",
        ]
    ].copy()
    annotated = event_scores.merge(boundary, on="case_id", how="left", suffixes=("", "_boundary"))
    annotated["boundary_group"] = annotated["boundary_group"].fillna(NON_BOUNDARY_GROUP)
    annotated["review_label"] = annotated["review_label"].fillna("")
    annotated["review_status"] = annotated["review_status"].fillna("")
    annotated["selection_bucket"] = annotated["selection_bucket"].fillna("")
    annotated["preserve_zero_alert"] = annotated["preserve_zero_alert"].fillna(False).map(_coerce_bool)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(out_path, index=False)
    return annotated


def _group_counts(rows: pd.DataFrame, by: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if rows.empty or by not in rows.columns:
        return out
    for value, group in rows.groupby(by):
        alerts = group["event_alert_bool"].map(_coerce_bool)
        out[str(value)] = {
            "case_count": int(group["case_id"].nunique()),
            "row_count": int(len(group)),
            "alert_count": int(alerts.sum()),
            "event_fpr": float(alerts.sum() / max(1, len(group))),
            "max_event_score": _safe_float(group["event_score"].max()),
            "max_margin": _safe_float(group["margin"].max()) if "margin" in group.columns else None,
        }
    return out


def _hardest_cases(rows: pd.DataFrame, *, limit: int = 10) -> list[dict[str, Any]]:
    cols = [
        "case_id",
        "case_class",
        "split",
        "event_role",
        "selection_bucket",
        "event_score",
        "event_threshold",
        "margin",
        "event_alert_bool",
    ]
    available = [col for col in cols if col in rows.columns]
    sorted_rows = rows.sort_values(by=["event_score", "margin"], ascending=[False, False]).head(int(limit))
    out: list[dict[str, Any]] = []
    for record in sorted_rows[available].to_dict(orient="records"):
        if "event_alert_bool" in record:
            record["event_alert"] = bool(record.pop("event_alert_bool"))
        out.append(_jsonable_record(record))
    return out


def boundary_gate_report(
    event_scores: pd.DataFrame,
    boundary_rows: pd.DataFrame,
    *,
    feature_set: str,
    scorer: str,
    target_fpr: float,
    max_boundary_alerts: int = 0,
) -> dict[str, Any]:
    required = {"feature_set", "case_id", "target_fpr", "event_scorer", "event_score", "event_threshold", "event_alert"}
    missing = sorted(required - set(event_scores.columns))
    if missing:
        raise ValueError(f"event scores missing required columns: {missing}")

    boundary_case_ids = set(boundary_rows["case_id"].astype(str))
    selected = event_scores[
        (event_scores["feature_set"].astype(str) == feature_set)
        & (event_scores["event_scorer"].astype(str) == scorer)
        & np.isclose(event_scores["target_fpr"].astype(float), float(target_fpr))
        & (event_scores["case_id"].astype(str).isin(boundary_case_ids))
    ].copy()
    if selected.empty:
        raise ValueError("no matching event-score rows for boundary H0 cases")

    selected = selected.merge(
        boundary_rows[["case_id", "selection_bucket", "review_label", "review_status", "panel_path"]],
        on="case_id",
        how="left",
        suffixes=("", "_boundary"),
    )
    selected["margin"] = selected["event_score"].astype(float) - selected["event_threshold"].astype(float)
    selected["event_alert_bool"] = selected["event_alert"].map(_coerce_bool)
    alert_count = int(selected["event_alert_bool"].sum())
    case_count = int(selected["case_id"].nunique())
    passed = alert_count <= int(max_boundary_alerts)
    return {
        "gate_name": "rvfm_h0_boundary_zero_alert_gate_v0",
        "passed": bool(passed),
        "feature_set": feature_set,
        "event_scorer": scorer,
        "target_fpr": float(target_fpr),
        "boundary_group": BOUNDARY_GROUP,
        "criteria": {
            "boundary_h0_alert_count": {
                "value": alert_count,
                "threshold_max": int(max_boundary_alerts),
                "passed": bool(passed),
            }
        },
        "summary": {
            "boundary_case_count": case_count,
            "boundary_row_count": int(len(selected)),
            "boundary_event_fpr": float(alert_count / max(1, len(selected))),
            "max_event_score": _safe_float(selected["event_score"].max()),
            "max_event_threshold": _safe_float(selected["event_threshold"].max()),
            "max_margin": _safe_float(selected["margin"].max()),
            "min_margin": _safe_float(selected["margin"].min()),
        },
        "groups": {
            "by_selection_bucket": _group_counts(selected, "selection_bucket"),
            "by_event_role": _group_counts(selected, "event_role"),
            "by_split": _group_counts(selected, "split"),
        },
        "hardest_cases": _hardest_cases(selected),
    }


def build_boundary_h0_artifacts(
    *,
    boundary_cases_csv: Path,
    event_scores_csv: Path,
    out_dir: Path,
    feature_set: str,
    scorer: str,
    target_fpr: float,
    max_boundary_alerts: int,
) -> dict[str, Any]:
    boundary_cases = pd.read_csv(boundary_cases_csv)
    event_scores = pd.read_csv(event_scores_csv)
    boundary_rows = _filter_boundary_h0(boundary_cases)

    out_dir.mkdir(parents=True, exist_ok=True)
    review_csv = out_dir / "boundary_h0_review_status.csv"
    manifest_jsonl = out_dir / "h0_boundary_cases.jsonl"
    case_ids_txt = out_dir / "h0_boundary_case_ids.txt"
    annotated_csv = out_dir / "patch_transfer_event_scores_boundary_annotated.csv"
    gate_json = out_dir / "boundary_h0_gate_report.json"

    _write_review_sidecar(boundary_rows, review_csv)
    _write_boundary_manifest(boundary_rows, manifest_jsonl, feature_set=feature_set, scorer=scorer, target_fpr=target_fpr)
    case_ids_txt.write_text(
        "\n".join(sorted(boundary_rows["case_id"].astype(str).tolist())) + "\n",
        encoding="utf-8",
    )
    _annotated_event_scores(event_scores, boundary_rows, out_path=annotated_csv)
    report = boundary_gate_report(
        event_scores,
        boundary_rows,
        feature_set=feature_set,
        scorer=scorer,
        target_fpr=target_fpr,
        max_boundary_alerts=max_boundary_alerts,
    )
    gate_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "boundary_cases_csv": str(boundary_cases_csv),
        "event_scores_csv": str(event_scores_csv),
        "boundary_h0_review_status_csv": str(review_csv),
        "h0_boundary_manifest_jsonl": str(manifest_jsonl),
        "h0_boundary_case_ids_txt": str(case_ids_txt),
        "annotated_event_scores_csv": str(annotated_csv),
        "boundary_h0_gate_report_json": str(gate_json),
        "boundary_h0_case_count": int(boundary_rows["case_id"].nunique()),
        "gate_passed": bool(report["passed"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a hard-negative H0 boundary slice and zero-alert RVFM gate report.")
    parser.add_argument("--boundary-cases", type=Path, required=True)
    parser.add_argument("--event-scores", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--feature-set", default="raw_rvfm")
    parser.add_argument("--scorer", default="large_component_top3_mean")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--max-boundary-alerts", type=int, default=0)
    args = parser.parse_args()

    summary = build_boundary_h0_artifacts(
        boundary_cases_csv=args.boundary_cases,
        event_scores_csv=args.event_scores,
        out_dir=args.out_dir,
        feature_set=args.feature_set,
        scorer=args.scorer,
        target_fpr=float(args.target_fpr),
        max_boundary_alerts=max(0, int(args.max_boundary_alerts)),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
