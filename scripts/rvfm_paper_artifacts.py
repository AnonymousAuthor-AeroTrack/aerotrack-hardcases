from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.event_scoring import connected_patch_components


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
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


def _require_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _selected_rows(events: pd.DataFrame, *, feature_set: str, scorer: str, target_fpr: float) -> pd.DataFrame:
    rows = events[
        (events["feature_set"].astype(str) == str(feature_set))
        & (events["event_scorer"].astype(str) == str(scorer))
        & np.isclose(events["target_fpr"].astype(float), float(target_fpr))
    ].copy()
    if rows.empty:
        raise ValueError(f"no rows for feature_set={feature_set}, scorer={scorer}, target_fpr={target_fpr}")
    rows["event_alert_bool"] = rows["event_alert"].map(_coerce_bool)
    return rows


def _method_row(rows: pd.DataFrame, *, method: str, display: str, scorer: str, target_fpr: float) -> dict[str, Any]:
    selected = _selected_rows(rows, feature_set=method, scorer=scorer, target_fpr=target_fpr)
    test_h0 = selected[(selected["split"].astype(str) == "test") & (selected["case_label"].astype(int) == 0)]
    test_h1 = selected[(selected["split"].astype(str) == "test") & (selected["case_label"].astype(int) == 1)]
    validation_h0 = selected[
        (selected["split"].astype(str) == "validation") & (selected["case_label"].astype(int) == 0)
    ]
    train_h0 = selected[(selected["split"].astype(str) == "train") & (selected["case_label"].astype(int) == 0)]
    threshold = float(selected["event_threshold"].iloc[0]) if "event_threshold" in selected.columns else np.nan
    return {
        "method": display,
        "feature_set": method,
        "event_scorer": scorer,
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "threshold_policy": str(selected.get("event_threshold_policy", pd.Series([""])).iloc[0]),
        "train_h0_alerts": int(train_h0["event_alert_bool"].sum()),
        "train_h0_cases": int(train_h0["case_id"].nunique()),
        "validation_h0_alerts": int(validation_h0["event_alert_bool"].sum()),
        "validation_h0_cases": int(validation_h0["case_id"].nunique()),
        "test_h0_alerts": int(test_h0["event_alert_bool"].sum()),
        "test_h0_cases": int(test_h0["case_id"].nunique()),
        "test_h0_fpr": float(test_h0["event_alert_bool"].mean()) if not test_h0.empty else np.nan,
        "test_h1_detections": int(test_h1["event_alert_bool"].sum()),
        "test_h1_cases": int(test_h1["case_id"].nunique()),
        "test_h1_pd": float(test_h1["event_alert_bool"].mean()) if not test_h1.empty else np.nan,
    }


def build_method_comparison(
    *,
    rvfm_events: pd.DataFrame,
    baseline_events: pd.DataFrame,
    scorer: str,
    target_fpr: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rows.append(_method_row(baseline_events, method="fixed_threshold_proxy", display="fixed threshold", scorer=scorer, target_fpr=target_fpr))
    rows.append(_method_row(baseline_events, method="naive_smoother_alpha065", display="naive smoother", scorer=scorer, target_fpr=target_fpr))
    rows.append(_method_row(rvfm_events, method="raw", display="raw feature scorer", scorer=scorer, target_fpr=target_fpr))
    rows.append(_method_row(rvfm_events, method="raw_rvfm", display="raw/RVFM selected", scorer=scorer, target_fpr=target_fpr))
    return pd.DataFrame(rows)


def _manifest_counts(events: pd.DataFrame, *, feature_set: str, scorer: str, target_fpr: float) -> pd.DataFrame:
    rows = _selected_rows(events, feature_set=feature_set, scorer=scorer, target_fpr=target_fpr)
    cases = rows.drop_duplicates(subset=["case_id"])[["split", "case_class", "radar_id", "case_id"]].copy()
    counts = cases.groupby(["split", "case_class"], as_index=False).agg(cases=("case_id", "count"))
    return counts.sort_values(["split", "case_class"]).reset_index(drop=True)


def _boundary_ids(boundary_cases: pd.DataFrame) -> set[str]:
    rows = boundary_cases.copy()
    if "case_label" in rows.columns:
        rows = rows[rows["case_label"].astype(int) == 0]
    elif "case_class" in rows.columns:
        rows = rows[~rows["case_class"].astype(str).str.startswith("H1")]
    return set(rows["case_id"].astype(str))


def _plot_threshold_distribution(
    rows: pd.DataFrame,
    boundary_ids: set[str],
    out: Path,
) -> None:
    plt = _require_matplotlib()
    threshold = float(rows["event_threshold"].iloc[0])
    groups = [
        ("train H0", rows[(rows["split"].astype(str) == "train") & (rows["case_label"].astype(int) == 0)]),
        ("validation H0", rows[(rows["split"].astype(str) == "validation") & (rows["case_label"].astype(int) == 0)]),
        ("boundary H0", rows[rows["case_id"].astype(str).isin(boundary_ids)]),
        ("test H0", rows[(rows["split"].astype(str) == "test") & (rows["case_label"].astype(int) == 0)]),
        ("test synthetic H1", rows[(rows["split"].astype(str) == "test") & (rows["case_label"].astype(int) == 1)]),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    rng = np.random.default_rng(20260427)
    for idx, (label, frame) in enumerate(groups):
        scores = frame["event_score"].astype(float).to_numpy()
        jitter = rng.normal(0.0, 0.045, size=scores.size)
        ax.scatter(np.full(scores.size, idx) + jitter, scores, s=26, alpha=0.78, label=label)
    ax.axhline(threshold, color="black", linestyle="--", linewidth=1.2, label="event threshold")
    ax.set_xticks(range(len(groups)), [label for label, _ in groups], rotation=18, ha="right")
    ax.set_ylabel("event score")
    ax.set_title("Finite-sample event threshold and hard-case scores")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_method_gate(comparison: pd.DataFrame, out: Path) -> None:
    plt = _require_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharex=True)
    labels = comparison["method"].astype(str).tolist()
    x = np.arange(len(labels))
    axes[0].bar(x, comparison["test_h1_pd"].astype(float), color="#3b78b8")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("test synthetic H1 Pd")
    axes[0].set_title("Positive recovery")
    axes[1].bar(x - 0.18, comparison["test_h0_alerts"].astype(float), width=0.36, color="#666666", label="test H0")
    axes[1].bar(x + 0.18, comparison["validation_h0_alerts"].astype(float), width=0.36, color="#b85c38", label="validation H0")
    axes[1].set_ylabel("alert count")
    axes[1].set_title("False-alert gate")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=22, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_manifest_counts(counts: pd.DataFrame, out: Path) -> None:
    plt = _require_matplotlib()
    pivot = counts.pivot_table(index="split", columns="case_class", values="cases", aggfunc="sum", fill_value=0)
    split_order = [split for split in ("train", "validation", "test") if split in pivot.index] + [
        split for split in pivot.index if split not in {"train", "validation", "test"}
    ]
    pivot = pivot.loc[split_order]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    bottom = np.zeros(len(pivot), dtype=float)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2"]
    for idx, col in enumerate(pivot.columns):
        vals = pivot[col].astype(float).to_numpy()
        ax.bar(pivot.index, vals, bottom=bottom, label=str(col), color=colors[idx % len(colors)])
        bottom += vals
    ax.set_ylabel("cases")
    ax.set_title("HardCases Prototype v0.1 case counts")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _score_grid(path_rows: pd.DataFrame) -> np.ndarray:
    first = path_rows.iloc[0]
    grid = np.full(
        (
            int(first["patch_grid_t"]),
            int(first["patch_grid_azimuth"]),
            int(first["patch_grid_range"]),
        ),
        np.nan,
        dtype=np.float32,
    )
    for row in path_rows.to_dict(orient="records"):
        grid[int(row["patch_t"]), int(row["patch_azimuth"]), int(row["patch_range"])] = float(row["score"])
    return grid


def _plot_component_visualization(
    *,
    events: pd.DataFrame,
    patch_scores: pd.DataFrame,
    feature_set: str,
    scorer: str,
    target_fpr: float,
    out: Path,
) -> None:
    plt = _require_matplotlib()
    rows = _selected_rows(events, feature_set=feature_set, scorer=scorer, target_fpr=target_fpr)
    positives = rows[(rows["split"].astype(str) == "test") & (rows["case_label"].astype(int) == 1)].copy()
    if positives.empty:
        positives = rows.sort_values("event_score", ascending=False).head(1).copy()
    else:
        positives["margin"] = positives["event_score"].astype(float) - positives["event_threshold"].astype(float)
        positives = positives.sort_values("margin", ascending=True).head(1)
    case_id = str(positives["case_id"].iloc[0])
    patch_threshold = float(positives["patch_threshold"].iloc[0])
    case_patch = patch_scores[
        (patch_scores["feature_set"].astype(str) == feature_set) & (patch_scores["case_id"].astype(str) == case_id)
    ].copy()
    if case_patch.empty:
        raise ValueError(f"no patch scores for component visualization case {case_id}")
    grid = _score_grid(case_patch)
    heat = np.nanmax(grid, axis=0)
    mask = np.zeros_like(grid, dtype=np.float32)
    components = connected_patch_components(case_patch.to_dict(orient="records"), patch_threshold=patch_threshold)
    if components:
        largest = max(components, key=len)
        for row in largest:
            mask[int(row["patch_t"]), int(row["patch_azimuth"]), int(row["patch_range"])] = 1.0
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0))
    im0 = axes[0].imshow(heat, origin="lower", aspect="auto")
    axes[0].set_title(f"{case_id}\nmax patch score")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(np.nanmax(mask, axis=0), origin="lower", aspect="auto", vmin=0, vmax=1)
    axes[1].set_title("largest thresholded component")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    for ax in axes:
        ax.set_xlabel("range patch")
        ax.set_ylabel("azimuth patch")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _copy_case_panels(boundary_cases: Path, paper_figures: Path, summary: dict[str, Any]) -> None:
    panel_dir = boundary_cases.parent / "panels"
    copied: list[str] = []
    if panel_dir.exists():
        for idx, src in enumerate(sorted(panel_dir.glob("*.png"))[:6], start=1):
            dst = paper_figures / f"case_panel_{idx:02d}.png"
            shutil.copyfile(src, dst)
            copied.append(_display_path(dst))
    summary["case_panels"] = copied


def generate_paper_artifacts(
    *,
    config_path: Path,
    baseline_dir: Path,
    out_dir: Path,
    paper_dir: Path,
) -> dict[str, Any]:
    start = time.perf_counter()
    closeout_config = _load_json(config_path)
    selected = dict(closeout_config["selected"])
    feature_set = str(selected["feature_set"])
    scorer = str(selected["event_scorer"])
    target_fpr = float(selected["target_fpr"])
    rvfm_event_scores = ROOT / str(closeout_config["event_scores"])
    rvfm_patch_scores = ROOT / str(closeout_config["patch_scores"])
    boundary_cases_path = ROOT / str(closeout_config["boundary_cases"])
    baseline_event_scores = baseline_dir / "baseline_event_scores.csv"
    for path in (rvfm_event_scores, rvfm_patch_scores, boundary_cases_path, baseline_event_scores):
        if not path.exists():
            raise FileNotFoundError(path)

    out_dir.mkdir(parents=True, exist_ok=True)
    figures = paper_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rvfm_events = pd.read_csv(rvfm_event_scores)
    rvfm_patches = pd.read_csv(rvfm_patch_scores)
    baseline_events = pd.read_csv(baseline_event_scores)
    boundary_cases = pd.read_csv(boundary_cases_path)

    method_comparison = build_method_comparison(
        rvfm_events=rvfm_events,
        baseline_events=baseline_events,
        scorer=scorer,
        target_fpr=target_fpr,
    )
    manifest_counts = _manifest_counts(rvfm_events, feature_set=feature_set, scorer=scorer, target_fpr=target_fpr)
    method_csv = out_dir / "paper_method_comparison.csv"
    counts_csv = out_dir / "paper_manifest_counts.csv"
    method_comparison.to_csv(method_csv, index=False)
    manifest_counts.to_csv(counts_csv, index=False)

    selected_rows = _selected_rows(rvfm_events, feature_set=feature_set, scorer=scorer, target_fpr=target_fpr)
    boundary_ids = _boundary_ids(boundary_cases)
    threshold_fig = figures / "threshold_distribution.png"
    method_fig = figures / "method_gate_comparison.png"
    counts_fig = figures / "manifest_counts.png"
    component_fig = figures / "component_scoring_example.png"
    _plot_threshold_distribution(selected_rows, boundary_ids, threshold_fig)
    _plot_method_gate(method_comparison, method_fig)
    _plot_manifest_counts(manifest_counts, counts_fig)
    _plot_component_visualization(
        events=rvfm_events,
        patch_scores=rvfm_patches,
        feature_set=feature_set,
        scorer=scorer,
        target_fpr=target_fpr,
        out=component_fig,
    )
    summary: dict[str, Any] = {
        "config_path": _display_path(config_path),
        "baseline_dir": _display_path(baseline_dir),
        "method_comparison_csv": _display_path(method_csv),
        "manifest_counts_csv": _display_path(counts_csv),
        "figures": {
            "threshold_distribution": _display_path(threshold_fig),
            "method_gate_comparison": _display_path(method_fig),
            "manifest_counts": _display_path(counts_fig),
            "component_scoring_example": _display_path(component_fig),
        },
        "runtime_seconds": float(time.perf_counter() - start),
    }
    _copy_case_panels(boundary_cases_path, figures, summary)
    (out_dir / "paper_artifact_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate AeroTrack HardCases paper tables and figures.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args(argv)
    summary = generate_paper_artifacts(
        config_path=args.config,
        baseline_dir=args.baseline_dir,
        out_dir=args.out_dir,
        paper_dir=args.paper_dir,
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
