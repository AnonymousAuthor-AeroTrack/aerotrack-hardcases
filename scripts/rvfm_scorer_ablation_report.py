from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rvfm_boundary_scorer_sweep import _boundary_case_ids, scorer_sweep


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


def _markdown(rows: pd.DataFrame) -> str:
    cols = [
        "feature_set",
        "event_scorer",
        "scorer_kind",
        "boundary_alert_count",
        "validation_h0_alert_count",
        "test_h0_alert_count",
        "test_h1_alert_count",
        "test_h1_case_count",
        "test_h1_pd",
        "test_h1_min_margin",
        "threshold_policy",
    ]
    lines = ["|" + "|".join(cols) + "|", "|" + "|".join("---" for _ in cols) + "|"]
    for row in rows[cols].to_dict(orient="records"):
        vals: list[str] = []
        for col in cols:
            value = row.get(col)
            if isinstance(value, float):
                vals.append(f"{value:.6g}")
            else:
                vals.append(str(value).replace("|", "\\|"))
        lines.append("|" + "|".join(vals) + "|")
    return "\n".join(lines)


def build_scorer_ablation_report(
    *,
    event_scores_csv: Path,
    boundary_cases_csv: Path,
    out_dir: Path,
    target_fpr: float,
    max_boundary_alerts: int,
) -> dict[str, Any]:
    events = pd.read_csv(event_scores_csv)
    boundary_cases = pd.read_csv(boundary_cases_csv)
    boundary_ids = _boundary_case_ids(boundary_cases)
    sweep = scorer_sweep(events, boundary_ids, target_fpr=target_fpr, max_boundary_alerts=max_boundary_alerts)

    deployable = sweep[sweep["scorer_kind"] == "deployable"].copy()
    best_per_feature = (
        deployable.sort_values(
            by=["boundary_passed", "test_h1_pd", "test_h1_min_margin", "test_h0_alert_count", "validation_h0_alert_count"],
            ascending=[False, False, False, True, True],
        )
        .groupby("feature_set", as_index=False)
        .head(1)
    )
    named_scorers = {
        "large_component_mass_top3",
        "large_component_top3_mean",
        "component_mass_top3",
        "top1pct_mean",
        "top5_mean",
    }
    named = deployable[deployable["event_scorer"].astype(str).isin(named_scorers)]
    compact = (
        pd.concat([best_per_feature, named], ignore_index=True)
        .drop_duplicates(subset=["feature_set", "event_scorer"])
        .sort_values(
            by=["feature_set", "boundary_passed", "test_h1_pd", "test_h1_min_margin"],
            ascending=[True, False, False, False],
        )
        .reset_index(drop=True)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    compact_csv = out_dir / "scorer_ablation_compact.csv"
    full_csv = out_dir / "scorer_ablation_full.csv"
    md_path = out_dir / "scorer_ablation_report.md"
    compact.to_csv(compact_csv, index=False)
    sweep.to_csv(full_csv, index=False)
    md = [
        "# Scorer Ablation Report",
        "",
        f"- event_scores: `{_display_path(event_scores_csv)}`",
        f"- boundary_cases: `{_display_path(boundary_cases_csv)}`",
        f"- target_fpr: `{target_fpr}`",
        f"- max_boundary_alerts: `{max_boundary_alerts}`",
        f"- full_candidate_count: `{len(sweep)}`",
        "",
        "## Compact Paper-Facing Ablation",
        "",
        _markdown(compact),
        "",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")
    summary = {
        "event_scores_csv": _display_path(event_scores_csv),
        "boundary_cases_csv": _display_path(boundary_cases_csv),
        "target_fpr": float(target_fpr),
        "max_boundary_alerts": int(max_boundary_alerts),
        "full_candidate_count": int(len(sweep)),
        "compact_row_count": int(len(compact)),
        "compact_csv": _display_path(compact_csv),
        "full_csv": _display_path(full_csv),
        "markdown": _display_path(md_path),
    }
    (out_dir / "scorer_ablation_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a compact paper-facing ablation over RVFM event scorers.")
    parser.add_argument("--event-scores", type=Path, required=True)
    parser.add_argument("--boundary-cases", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--max-boundary-alerts", type=int, default=0)
    args = parser.parse_args(argv)
    summary = build_scorer_ablation_report(
        event_scores_csv=args.event_scores,
        boundary_cases_csv=args.boundary_cases,
        out_dir=args.out_dir,
        target_fpr=float(args.target_fpr),
        max_boundary_alerts=max(0, int(args.max_boundary_alerts)),
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
