from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.event_scoring import (
    apply_event_thresholds,
    patch_event_case_rows,
    source_delta_event_rows,
    split_summary,
    threshold_from_scores,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cross_split_derived_case_ids(records: Sequence[Mapping[str, Any]]) -> set[str]:
    split_by_case = {str(record["case_id"]): str(record.get("split", "unknown")) for record in records}
    out: set[str] = set()
    for record in records:
        case_id = str(record["case_id"])
        source_case = str(record.get("source_case_id") or record.get("derived_from_case_id") or "")
        if source_case and source_case != case_id and source_case in split_by_case:
            if split_by_case[source_case] != str(record.get("split", "unknown")):
                out.add(case_id)
    return out


def _summarize(event_rows: Sequence[Mapping[str, Any]], *, scorer: str, target_fpr: float) -> list[dict[str, Any]]:
    rows = list(event_rows)
    out: list[dict[str, Any]] = []
    for feature_set in sorted({str(row["feature_set"]) for row in rows}):
        selected = [row for row in rows if str(row["feature_set"]) == feature_set]
        summary = split_summary(selected, scorer=scorer, target_fpr=float(target_fpr))
        summary["feature_set"] = feature_set
        matching = [
            row
            for row in selected
            if str(row["event_scorer"]) == scorer and float(row["target_fpr"]) == float(target_fpr)
        ]
        if matching:
            summary["event_threshold"] = float(matching[0].get("event_threshold", 0.0))
            summary["event_threshold_policy"] = str(matching[0].get("event_threshold_policy", ""))
            summary["event_threshold_reason"] = str(matching[0].get("event_threshold_reason", ""))
        out.append(summary)
    return out


def clean_event_scores(
    *,
    config_path: Path,
    manifest_jsonl: Path,
    out_dir: Path,
    patch_scores_path: Path | None = None,
    target_fprs: Sequence[float] | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    config = _load_json(config_path)
    patch_scores_path = patch_scores_path or (ROOT / str(config["patch_scores"]))
    if not patch_scores_path.exists():
        raise FileNotFoundError(patch_scores_path)
    records = _load_manifest(manifest_jsonl)
    excluded = _cross_split_derived_case_ids(records)
    patch_scores = pd.read_csv(patch_scores_path)
    before_cases = int(patch_scores["case_id"].nunique())
    clean_patch_scores = patch_scores[~patch_scores["case_id"].astype(str).isin(excluded)].copy()
    after_cases = int(clean_patch_scores["case_id"].nunique())
    if target_fprs is not None:
        targets = tuple(float(v) for v in target_fprs)
    elif "target_fpr" in patch_scores.columns:
        targets = tuple(float(v) for v in sorted(patch_scores["target_fpr"].unique()))
    else:
        targets = (0.01, 0.05, 0.10)
    if "target_fpr" in clean_patch_scores.columns:
        clean_patch_scores = clean_patch_scores.drop(columns=["target_fpr"], errors="ignore")

    all_event_rows: list[dict[str, Any]] = []
    threshold_details: dict[str, Any] = {}
    for feature_set, frame in clean_patch_scores.groupby("feature_set"):
        rows = frame.to_dict(orient="records")
        train_h0_scores = [
            float(row["score"])
            for row in rows
            if str(row.get("split")) == "train" and int(row.get("label", 0)) == 0
        ]
        patch_thresholds = {str(float(target)): threshold_from_scores(train_h0_scores, float(target)) for target in targets}
        event_rows = source_delta_event_rows(patch_event_case_rows(rows, patch_thresholds=patch_thresholds))
        threshold_details[str(feature_set)] = apply_event_thresholds(event_rows)
        all_event_rows.extend(event_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    clean_patch_path = out_dir / "patch_transfer_patch_scores_leakage_clean.csv"
    clean_event_path = out_dir / "patch_transfer_event_scores_leakage_clean.csv"
    summary_path = out_dir / "leakage_clean_summary.csv"
    clean_patch_scores.to_csv(clean_patch_path, index=False)
    pd.DataFrame(all_event_rows).to_csv(clean_event_path, index=False)
    selected = dict(config["selected"])
    summaries = _summarize(
        all_event_rows,
        scorer=str(selected["event_scorer"]),
        target_fpr=float(selected["target_fpr"]),
    )
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    report = {
        "config_path": _display_path(config_path),
        "manifest_jsonl": _display_path(manifest_jsonl),
        "source_patch_scores": _display_path(patch_scores_path),
        "excluded_cross_split_derived_case_count": len(excluded),
        "excluded_cross_split_derived_case_ids": sorted(excluded),
        "case_count_before": before_cases,
        "case_count_after": after_cases,
        "target_fprs": list(targets),
        "clean_patch_scores": _display_path(clean_patch_path),
        "clean_event_scores": _display_path(clean_event_path),
        "summary_csv": _display_path(summary_path),
        "summary": summaries,
        "threshold_details": threshold_details,
        "runtime_seconds": float(time.perf_counter() - start),
    }
    (out_dir / "leakage_clean_report.json").write_text(
        json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Remove cross-split derived cases and regenerate RVFM event scores.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--patch-scores", type=Path, default=None)
    parser.add_argument("--target-fprs", default="0.01,0.05,0.10")
    args = parser.parse_args(argv)
    targets = tuple(float(part.strip()) for part in str(args.target_fprs).split(",") if part.strip())
    report = clean_event_scores(
        config_path=args.config,
        manifest_jsonl=args.manifest_jsonl,
        out_dir=args.out_dir,
        patch_scores_path=args.patch_scores,
        target_fprs=targets,
    )
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
