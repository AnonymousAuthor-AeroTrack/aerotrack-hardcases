from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_path(path: Path, *, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _selected_rows(event_scores: pd.DataFrame, selected: Mapping[str, Any]) -> pd.DataFrame:
    required = {"feature_set", "event_scorer", "target_fpr", "split", "case_label", "event_score", "event_alert"}
    missing = sorted(required - set(event_scores.columns))
    if missing:
        raise ValueError(f"event scores missing required columns: {missing}")
    rows = event_scores[
        (event_scores["feature_set"].astype(str) == str(selected["feature_set"]))
        & (event_scores["event_scorer"].astype(str) == str(selected["event_scorer"]))
        & np.isclose(event_scores["target_fpr"].astype(float), float(selected["target_fpr"]))
    ].copy()
    if rows.empty:
        raise ValueError(f"no event-score rows match selected baseline: {dict(selected)}")
    return rows


def _alert_count(values: pd.Series) -> int:
    return int(values.astype(str).str.lower().isin({"true", "1", "yes"}).sum())


def summarize_selected(event_scores: pd.DataFrame, selected: Mapping[str, Any]) -> dict[str, Any]:
    rows = _selected_rows(event_scores, selected)
    out: dict[str, Any] = {
        "feature_set": str(selected["feature_set"]),
        "event_scorer": str(selected["event_scorer"]),
        "target_fpr": float(selected["target_fpr"]),
    }
    if "event_threshold" in rows.columns:
        out["event_threshold"] = float(rows["event_threshold"].iloc[0])
    if "event_threshold_policy" in rows.columns:
        out["event_threshold_policy"] = str(rows["event_threshold_policy"].iloc[0])
    if "event_threshold_reason" in rows.columns:
        out["event_threshold_reason"] = str(rows["event_threshold_reason"].iloc[0])

    for split in ("train", "validation", "test"):
        split_rows = rows[rows["split"].astype(str) == split]
        for label, label_name in ((0, "h0"), (1, "h1")):
            subset = split_rows[split_rows["case_label"].astype(int) == label]
            prefix = f"{split}_{label_name}"
            out[f"{prefix}_case_count"] = int(subset["case_id"].nunique()) if "case_id" in subset.columns else int(len(subset))
            out[f"{prefix}_alert_count"] = _alert_count(subset["event_alert"]) if not subset.empty else 0
            out[f"{prefix}_max_score"] = None if subset.empty else float(subset["event_score"].max())
            if label == 0:
                out[f"{prefix}_fpr"] = (
                    float(out[f"{prefix}_alert_count"] / max(1, out[f"{prefix}_case_count"]))
                    if out[f"{prefix}_case_count"]
                    else None
                )
            else:
                out[f"{prefix}_pd"] = (
                    float(out[f"{prefix}_alert_count"] / max(1, out[f"{prefix}_case_count"]))
                    if out[f"{prefix}_case_count"]
                    else None
                )
    return out


def _run_command(args: list[str]) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def _load_boundary_gate(path: Path) -> dict[str, Any]:
    return _load_json(path)


def _load_scorer_sweep(path: Path) -> dict[str, Any]:
    return _load_json(path)


def _passes_criteria(summary: Mapping[str, Any], boundary_report: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    boundary_alerts = int(boundary_report["criteria"]["boundary_h0_alert_count"]["value"])
    return (
        boundary_alerts <= int(criteria["max_boundary_alerts"])
        and float(summary.get("test_h0_fpr") or 0.0) <= float(criteria["max_test_h0_fpr"])
        and float(summary.get("test_h1_pd") or 0.0) >= float(criteria["min_test_h1_pd"])
        and int(summary.get("validation_h0_alert_count") or 0) <= int(criteria["max_validation_h0_alerts"])
    )


def _write_markdown(report: Mapping[str, Any], path: Path) -> None:
    selected = report["selected_summary"]
    lines = [
        "# RVFM Layer 1 Closeout",
        "",
        f"- baseline: `{report['baseline_name']}`",
        f"- version: `{report['baseline_version']}`",
        f"- passed: `{str(report['passed']).lower()}`",
        f"- feature_set: `{selected['feature_set']}`",
        f"- event_scorer: `{selected['event_scorer']}`",
        f"- target_fpr: `{selected['target_fpr']}`",
        f"- event_threshold: `{selected.get('event_threshold')}`",
        f"- threshold_policy: `{selected.get('event_threshold_policy')}`",
        f"- threshold_reason: `{selected.get('event_threshold_reason')}`",
        "",
        "## Gate Summary",
        "",
        f"- boundary H0 alerts: `{report['boundary_alert_count']}`",
        f"- validation H0 alerts: `{selected['validation_h0_alert_count']}`",
        f"- test H0 FPR: `{selected['test_h0_fpr']}`",
        f"- test H1 Pd: `{selected['test_h1_pd']}`",
        "",
        "## Artifacts",
        "",
        f"- config: `{report['config_path']}`",
        f"- event scores: `{report['event_scores']}`",
        f"- boundary report: `{report['boundary_report_json']}`",
        f"- scorer sweep: `{report['scorer_sweep_json']}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_closeout(config_path: Path, out_dir: Path | None = None) -> dict[str, Any]:
    config = _load_json(config_path)
    event_scores_path = ROOT / str(config["event_scores"])
    boundary_cases_path = ROOT / str(config["boundary_cases"])
    for label, raw_path in (
        ("event scores", event_scores_path),
        ("boundary cases", boundary_cases_path),
        ("model config", ROOT / str(config["model_config"])),
        ("shard root", ROOT / str(config["shard_root"])),
    ):
        _require_path(raw_path, label=label)
    if config.get("checkpoint"):
        _require_path(ROOT / str(config["checkpoint"]), label="checkpoint")

    selected = dict(config["selected"])
    criteria = dict(config["criteria"])
    resolved_out = out_dir or (ROOT / str(config["transfer_run_dir"]) / "layer1_closeout")
    resolved_out.mkdir(parents=True, exist_ok=True)

    boundary_out = resolved_out / "boundary_h0_gate"
    _run_command(
        [
            sys.executable,
            "scripts/rvfm_boundary_h0_gate.py",
            "--boundary-cases",
            str(boundary_cases_path.relative_to(ROOT)),
            "--event-scores",
            str(event_scores_path.relative_to(ROOT)),
            "--out-dir",
            str(boundary_out.relative_to(ROOT)),
            "--feature-set",
            str(selected["feature_set"]),
            "--scorer",
            str(selected["event_scorer"]),
            "--target-fpr",
            str(float(selected["target_fpr"])),
            "--max-boundary-alerts",
            str(int(criteria["max_boundary_alerts"])),
        ]
    )

    sweep_out = resolved_out / "boundary_scorer_sweep"
    _run_command(
        [
            sys.executable,
            "scripts/rvfm_boundary_scorer_sweep.py",
            "--event-scores",
            str(event_scores_path.relative_to(ROOT)),
            "--boundary-cases",
            str(boundary_cases_path.relative_to(ROOT)),
            "--out-dir",
            str(sweep_out.relative_to(ROOT)),
            "--target-fpr",
            str(float(selected["target_fpr"])),
            "--max-boundary-alerts",
            str(int(criteria["max_boundary_alerts"])),
        ]
    )

    event_scores = pd.read_csv(event_scores_path)
    selected_summary = summarize_selected(event_scores, selected)
    boundary_report_path = boundary_out / "boundary_h0_gate_report.json"
    sweep_path = sweep_out / "boundary_constrained_scorer_sweep.json"
    boundary_report = _load_boundary_gate(boundary_report_path)
    scorer_sweep = _load_scorer_sweep(sweep_path)
    passed = _passes_criteria(selected_summary, boundary_report, criteria)

    report = {
        "baseline_name": str(config["baseline_name"]),
        "baseline_version": str(config["baseline_version"]),
        "config_path": str(config_path),
        "event_scores": str(event_scores_path.relative_to(ROOT)),
        "boundary_report_json": str(boundary_report_path.relative_to(ROOT)),
        "scorer_sweep_json": str(sweep_path.relative_to(ROOT)),
        "selected_summary": selected_summary,
        "criteria": criteria,
        "boundary_alert_count": int(boundary_report["criteria"]["boundary_h0_alert_count"]["value"]),
        "best_deployable": scorer_sweep.get("best_deployable"),
        "passed": bool(passed),
    }
    (resolved_out / "layer1_closeout_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    _write_markdown(report, resolved_out / "layer1_closeout_report.md")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and summarize the RVFM Layer 1 v0 prototype gate.")
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/layer1_v0_baseline_20260427.json"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    report = run_closeout(args.config, args.out_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
