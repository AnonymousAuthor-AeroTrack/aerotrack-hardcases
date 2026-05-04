from __future__ import annotations

import argparse
import json
import sys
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


def _load_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _selected(
    rows: pd.DataFrame,
    *,
    feature_set: str,
    event_scorer: str,
    target_fpr: float,
) -> pd.DataFrame:
    required = {"feature_set", "event_scorer", "target_fpr", "event_alert"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"event score table missing required columns: {sorted(missing)}")
    selected = rows[
        (rows["feature_set"].astype(str) == str(feature_set))
        & (rows["event_scorer"].astype(str) == str(event_scorer))
        & np.isclose(rows["target_fpr"].astype(float), float(target_fpr))
    ].copy()
    if selected.empty:
        raise ValueError(
            f"no rows for feature_set={feature_set}, event_scorer={event_scorer}, target_fpr={target_fpr}"
        )
    selected["event_alert_bool"] = selected["event_alert"].map(_coerce_bool)
    selected["event_score_float"] = selected["event_score"].astype(float)
    selected["case_label_int"] = selected["case_label"].astype(int)
    return selected


def _concat_method_tables(tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [frame.copy() for frame in tables if not frame.empty]
    if not non_empty:
        return pd.DataFrame()
    combined = pd.concat(non_empty, ignore_index=True)
    combined["event_alert_bool"] = combined["event_alert"].map(_coerce_bool)
    combined["event_score_float"] = combined["event_score"].astype(float)
    combined["case_label_int"] = combined["case_label"].astype(int)
    return combined


def build_h0_type_breakdown(
    event_tables: pd.DataFrame,
    *,
    event_scorer: str,
    target_fpr: float,
) -> pd.DataFrame:
    rows = event_tables[
        (event_tables["event_scorer"].astype(str) == str(event_scorer))
        & np.isclose(event_tables["target_fpr"].astype(float), float(target_fpr))
        & (event_tables["case_label_int"] == 0)
    ].copy()
    if rows.empty:
        return pd.DataFrame(
            columns=[
                "feature_set",
                "split",
                "case_class",
                "case_count",
                "alert_count",
                "realized_fpr",
                "max_event_score",
            ]
        )

    grouped = (
        rows.groupby(["feature_set", "split", "case_class"], as_index=False)
        .agg(
            case_count=("case_id", "nunique"),
            alert_count=("event_alert_bool", "sum"),
            max_event_score=("event_score_float", "max"),
        )
        .sort_values(["feature_set", "split", "case_class"])
        .reset_index(drop=True)
    )
    grouped["alert_count"] = grouped["alert_count"].astype(int)
    grouped["realized_fpr"] = grouped["alert_count"] / grouped["case_count"]
    return grouped


def build_injection_source_control_ablation(
    rows: pd.DataFrame,
    *,
    feature_set: str,
    event_scorer: str,
    target_fpr: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    selected = _selected(rows, feature_set=feature_set, event_scorer=event_scorer, target_fpr=target_fpr)
    injections = selected[selected["case_class"].astype(str) == "H1_SYNTH_INJECTED"].copy()
    if injections.empty:
        table = pd.DataFrame(
            columns=[
                "case_id",
                "split",
                "radar_id",
                "event_score",
                "event_threshold",
                "event_alert",
                "source_event_score",
                "source_event_found",
                "score_delta_vs_source",
            ]
        )
        return table, {
            "available": False,
            "reason": "no H1_SYNTH_INJECTED rows found for selected feature set/scorer",
        }

    if "source_event_score" not in injections.columns:
        injections["source_event_score"] = np.nan
    if "source_event_found" not in injections.columns:
        injections["source_event_found"] = np.nan
    injections["source_event_score_float"] = pd.to_numeric(injections["source_event_score"], errors="coerce")
    injections["source_event_found_bool"] = injections["source_event_found"].map(_coerce_bool)
    source_lookup = (
        selected[selected["case_label_int"] == 0]
        .drop_duplicates(subset=["case_id"])
        .set_index("case_id")[["event_score_float", "event_alert_bool"]]
    )
    for idx, row in injections[injections["source_event_score_float"].isna()].iterrows():
        source_id = str(row.get("source_case_id", ""))
        if source_id in source_lookup.index:
            injections.at[idx, "source_event_score_float"] = float(source_lookup.at[source_id, "event_score_float"])
            injections.at[idx, "source_event_found_bool"] = bool(source_lookup.at[source_id, "event_alert_bool"])
    injections["score_delta_vs_source"] = injections["event_score_float"] - injections["source_event_score_float"]

    table = injections[
        [
            "case_id",
            "split",
            "radar_id",
            "event_score_float",
            "event_threshold",
            "event_alert_bool",
            "source_event_score_float",
            "source_event_found_bool",
            "score_delta_vs_source",
        ]
    ].rename(
        columns={
            "event_score_float": "event_score",
            "event_alert_bool": "event_alert",
            "source_event_score_float": "source_event_score",
            "source_event_found_bool": "source_event_found",
        }
    )

    test = table[table["split"].astype(str) == "test"]
    summary = {
        "available": True,
        "interpretation": "source-control ablation: injected cases are compared with their source/background event score stored by the scorer",
        "all_synthetic_case_count": int(table["case_id"].nunique()),
        "all_injected_alert_count": int(table["event_alert"].sum()),
        "test_synthetic_case_count": int(test["case_id"].nunique()),
        "test_injected_alert_count": int(test["event_alert"].sum()),
        "test_source_event_score_available_count": int(test["source_event_score"].notna().sum()) if not test.empty else 0,
        "test_source_event_found_count": int(test["source_event_found"].sum()) if not test.empty else 0,
        "test_positive_score_delta_count": int((test["score_delta_vs_source"] > 0).sum()) if not test.empty else 0,
        "median_test_score_delta_vs_source": float(test["score_delta_vs_source"].median()) if not test.empty else None,
    }
    return table.sort_values(["split", "case_id"]).reset_index(drop=True), summary


def build_injection_variant_coverage(manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    h1 = manifest[manifest["case_class"].astype(str) == "H1_SYNTH_INJECTED"].copy()
    if h1.empty:
        table = pd.DataFrame(columns=["stressor_type", "case_count", "splits"])
        return table, {"alternate_moment_variant_available": False, "reason": "no synthetic injection cases in manifest"}

    table = (
        h1.groupby("stressor_type", as_index=False)
        .agg(case_count=("case_id", "nunique"), splits=("split", lambda values: ",".join(sorted(set(map(str, values))))))
        .sort_values(["stressor_type"])
        .reset_index(drop=True)
    )
    summary = {
        "synthetic_case_count": int(h1["case_id"].nunique()),
        "alternate_moment_variant_available": False,
        "reason": (
            "v0.1 stores source-control ablation scores but does not include separate "
            "reflectivity-only or reflectivity-plus-velocity injection variants"
        ),
    }
    return table, summary


def build_real_h1_sanity_gap(manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    real_h1 = manifest[
        manifest["case_class"].astype(str).str.startswith("H1_")
        & (manifest["case_class"].astype(str) != "H1_SYNTH_INJECTED")
    ].copy()
    if real_h1.empty:
        table = pd.DataFrame(
            [
                {
                    "status": "not_available_in_v0_1",
                    "real_h1_case_count": 0,
                    "reason": (
                        "The leakage-clean v0.1 manifest contains no H1_REAL_STRONG, "
                        "H1_REAL_WEAK, or other expert-reviewed real positive cases."
                    ),
                }
            ]
        )
        return table, {
            "available": False,
            "real_h1_case_count": 0,
            "recommendation": "treat real-H1 validation as a planned v0.2 addition, not a v0.1 result",
        }

    table = real_h1[["case_id", "split", "case_class", "radar_id", "truth_source"]].sort_values(
        ["split", "case_class", "case_id"]
    )
    return table, {"available": True, "real_h1_case_count": int(real_h1["case_id"].nunique())}


def generate_extra_diagnostics(
    *,
    event_scores: Path,
    baseline_event_scores: Path,
    level2_event_scores: Path,
    manifest: Path,
    out_dir: Path,
    feature_set: str = "raw_rvfm",
    event_scorer: str = "large_component_mass_top3",
    target_fpr: float = 0.05,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rvfm_events = pd.read_csv(event_scores)
    baseline_events = _load_csv_if_exists(baseline_event_scores)
    level2_events = _load_csv_if_exists(level2_event_scores)
    manifest_rows = pd.read_csv(manifest)

    combined = _concat_method_tables([rvfm_events, baseline_events, level2_events])
    h0_breakdown = build_h0_type_breakdown(combined, event_scorer=event_scorer, target_fpr=target_fpr)
    h0_path = out_dir / "h0_type_breakdown_by_method.csv"
    h0_breakdown.to_csv(h0_path, index=False)

    selected_h0 = h0_breakdown[h0_breakdown["feature_set"].astype(str) == feature_set].copy()
    selected_h0_path = out_dir / "h0_type_breakdown_selected.csv"
    selected_h0.to_csv(selected_h0_path, index=False)

    injection_table, injection_summary = build_injection_source_control_ablation(
        rvfm_events,
        feature_set=feature_set,
        event_scorer=event_scorer,
        target_fpr=target_fpr,
    )
    injection_path = out_dir / "injection_source_control_ablation.csv"
    injection_table.to_csv(injection_path, index=False)

    variant_table, variant_summary = build_injection_variant_coverage(manifest_rows)
    variant_path = out_dir / "injection_variant_coverage.csv"
    variant_table.to_csv(variant_path, index=False)

    real_h1_table, real_h1_summary = build_real_h1_sanity_gap(manifest_rows)
    real_h1_path = out_dir / "real_h1_sanity_gap.csv"
    real_h1_table.to_csv(real_h1_path, index=False)

    summary = {
        "event_scores": str(event_scores),
        "baseline_event_scores": str(baseline_event_scores) if baseline_event_scores.exists() else None,
        "level2_event_scores": str(level2_event_scores) if level2_event_scores.exists() else None,
        "manifest": str(manifest),
        "feature_set": feature_set,
        "event_scorer": event_scorer,
        "target_fpr": float(target_fpr),
        "h0_type_breakdown_csv": str(h0_path),
        "selected_h0_type_breakdown_csv": str(selected_h0_path),
        "injection_source_control_ablation_csv": str(injection_path),
        "injection_variant_coverage_csv": str(variant_path),
        "real_h1_sanity_gap_csv": str(real_h1_path),
        "injection_source_control_summary": injection_summary,
        "injection_variant_summary": variant_summary,
        "real_h1_sanity_summary": real_h1_summary,
    }
    summary_path = out_dir / "extra_diagnostics_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md_lines = [
        "# Extra Paper Diagnostics",
        "",
        f"- feature set: `{feature_set}`",
        f"- event scorer: `{event_scorer}`",
        f"- target FPR: `{target_fpr}`",
        f"- H0 type breakdown: `{h0_path.name}`",
        f"- source-control injection ablation: `{injection_path.name}`",
        f"- injection variant coverage: `{variant_path.name}`",
        f"- real-H1 sanity gap: `{real_h1_path.name}`",
        "",
        "## Source-Control Injection Ablation",
        "",
        json.dumps(_json_safe(injection_summary), indent=2, sort_keys=True),
        "",
        "## Real-H1 Sanity Set",
        "",
        json.dumps(_json_safe(real_h1_summary), indent=2, sort_keys=True),
        "",
    ]
    (out_dir / "extra_diagnostics_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate H0-type, injection-ablation, and real-H1 gap diagnostics.")
    parser.add_argument(
        "--event-scores",
        type=Path,
        default=DEFAULT_RUN_ROOT / "leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv",
    )
    parser.add_argument(
        "--baseline-event-scores",
        type=Path,
        default=DEFAULT_RUN_ROOT / "baselines_leakage_clean/baseline_event_scores.csv",
    )
    parser.add_argument(
        "--level2-event-scores",
        type=Path,
        default=DEFAULT_RUN_ROOT / "level2_baselines_leakage_clean_full_161/level2_event_scores.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_RUN_ROOT / "freeze_leakage_clean/hardcases_prototype_v0_1_manifest.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_RUN_ROOT / "paper_extra_diagnostics",
    )
    parser.add_argument("--feature-set", default="raw_rvfm")
    parser.add_argument("--event-scorer", default="large_component_mass_top3")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    args = parser.parse_args(argv)

    summary = generate_extra_diagnostics(
        event_scores=args.event_scores,
        baseline_event_scores=args.baseline_event_scores,
        level2_event_scores=args.level2_event_scores,
        manifest=args.manifest,
        out_dir=args.out_dir,
        feature_set=args.feature_set,
        event_scorer=args.event_scorer,
        target_fpr=args.target_fpr,
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
