from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_RUN_ROOT = Path("runs/rvfm/layer1_paper_gap_closeout_20260427")


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _load_existing_tables(paths: Iterable[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            continue
        frame = pd.read_csv(path, low_memory=False)
        if not frame.empty:
            frame["_source_csv"] = str(path)
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _boundary_h0_case_ids(boundary_cases: pd.DataFrame) -> list[str]:
    required = {"case_id", "case_class"}
    missing = required.difference(boundary_cases.columns)
    if missing:
        raise ValueError(f"boundary cases table missing columns: {sorted(missing)}")
    rows = boundary_cases.copy()
    rows["case_class"] = rows["case_class"].astype(str)
    h0 = rows[rows["case_class"].str.startswith("H0_")]
    return sorted(set(str(case_id) for case_id in h0["case_id"]))


def build_boundary_baseline_counts(
    *,
    boundary_cases: pd.DataFrame,
    event_scores: pd.DataFrame,
    event_scorer: str,
    target_fpr: float,
    feature_order: tuple[str, ...] = (
        "fixed_threshold_proxy",
        "naive_smoother_alpha065",
        "level2_fixed_threshold",
        "level2_naive_smoother_alpha065",
        "raw",
        "raw_rvfm",
    ),
) -> pd.DataFrame:
    required = {"case_id", "feature_set", "event_scorer", "target_fpr", "event_score", "event_alert"}
    missing = required.difference(event_scores.columns)
    if missing:
        raise ValueError(f"event score table missing columns: {sorted(missing)}")
    boundary_ids = _boundary_h0_case_ids(boundary_cases)
    selected = event_scores[
        event_scores["case_id"].astype(str).isin(boundary_ids)
        & (event_scores["event_scorer"].astype(str) == str(event_scorer))
        & np.isclose(event_scores["target_fpr"].astype(float), float(target_fpr))
    ].copy()
    selected["event_alert_bool"] = selected["event_alert"].map(_coerce_bool)
    selected["event_score_float"] = selected["event_score"].astype(float)
    selected["event_threshold_float"] = pd.to_numeric(selected.get("event_threshold", np.nan), errors="coerce")

    rows: list[dict[str, Any]] = []
    ordered = list(feature_order) + sorted(set(selected["feature_set"].astype(str)) - set(feature_order))
    for feature_set in ordered:
        group = selected[selected["feature_set"].astype(str) == feature_set].copy()
        if group.empty:
            continue
        group = group.sort_values(["case_id"]).drop_duplicates(subset=["case_id"], keep="last")
        case_count = int(group["case_id"].nunique())
        alert_count = int(group["event_alert_bool"].sum())
        rows.append(
            {
                "feature_set": feature_set,
                "event_scorer": str(event_scorer),
                "target_fpr": float(target_fpr),
                "boundary_h0_case_count": case_count,
                "boundary_h0_alert_count": alert_count,
                "boundary_h0_realized_fpr": float(alert_count / case_count) if case_count else None,
                "max_event_score": float(group["event_score_float"].max()) if case_count else None,
                "event_threshold": (
                    float(group["event_threshold_float"].dropna().iloc[0])
                    if not group["event_threshold_float"].dropna().empty
                    else None
                ),
                "event_threshold_policy": (
                    str(group["event_threshold_policy"].dropna().iloc[0])
                    if "event_threshold_policy" in group.columns and not group["event_threshold_policy"].dropna().empty
                    else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def run_boundary_baseline_table(
    *,
    boundary_cases_csv: Path,
    event_score_csvs: tuple[Path, ...],
    out_dir: Path,
    event_scorer: str = "large_component_mass_top3",
    target_fpr: float = 0.05,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    boundary_cases = pd.read_csv(boundary_cases_csv)
    events = _load_existing_tables(event_score_csvs)
    if events.empty:
        raise ValueError("no event score CSVs were readable")
    table = build_boundary_baseline_counts(
        boundary_cases=boundary_cases,
        event_scores=events,
        event_scorer=event_scorer,
        target_fpr=target_fpr,
    )
    csv_path = out_dir / "boundary_h0_counts_by_method.csv"
    json_path = out_dir / "boundary_h0_counts_by_method.json"
    table.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(_json_safe(table.to_dict(orient="records")), indent=2) + "\n", encoding="utf-8")
    summary = {
        "boundary_cases_csv": str(boundary_cases_csv),
        "event_score_csvs": [str(path) for path in event_score_csvs if path.exists()],
        "event_scorer": event_scorer,
        "target_fpr": float(target_fpr),
        "boundary_h0_case_count": int(len(_boundary_h0_case_ids(boundary_cases))),
        "output_csv": str(csv_path),
        "output_json": str(json_path),
    }
    (out_dir / "boundary_h0_counts_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize boundary-H0 alerts for all reported event baselines.")
    parser.add_argument(
        "--boundary-cases",
        type=Path,
        default=Path("runs/rvfm/patch_transfer_event_injection_v3_h0_rebalanced_finite_sample_20260427/event_panels/boundary_cases.csv"),
    )
    parser.add_argument(
        "--event-score-csv",
        type=Path,
        action="append",
        default=[],
        help="Event-score CSV. May be repeated. Defaults to the leakage-clean RVFM/proxy/Level-II tables.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_ROOT / "paper_extra_diagnostics")
    parser.add_argument("--event-scorer", default="large_component_mass_top3")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    args = parser.parse_args(argv)

    event_score_csvs = tuple(args.event_score_csv) or (
        DEFAULT_RUN_ROOT / "leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv",
        DEFAULT_RUN_ROOT / "baselines_leakage_clean/baseline_event_scores.csv",
        DEFAULT_RUN_ROOT / "level2_baselines_leakage_clean_full_161/level2_event_scores.csv",
    )
    summary = run_boundary_baseline_table(
        boundary_cases_csv=args.boundary_cases,
        event_score_csvs=event_score_csvs,
        out_dir=args.out_dir,
        event_scorer=args.event_scorer,
        target_fpr=args.target_fpr,
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
