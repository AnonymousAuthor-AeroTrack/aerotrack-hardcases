from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_METHODS = ("fixed_threshold", "scan_local", "naive_smoother", "aerotrack_current")
DEFAULT_MANIFEST = Path("data/aerotrack/manifests/real_h1_sanity_v0_1.csv")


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


def _load_p_bio(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as loaded:
        if "p_bio" not in loaded:
            raise KeyError(f"{path} does not contain p_bio")
        p_bio = np.asarray(loaded["p_bio"], dtype=np.float32)
    if p_bio.size == 0:
        raise ValueError(f"{path} contains empty p_bio")
    return p_bio


def summarize_probability_grid(
    p_bio: np.ndarray,
    *,
    detection_threshold: float,
    min_cells: int,
) -> dict[str, Any]:
    finite = np.asarray(p_bio, dtype=np.float32)
    valid = np.isfinite(finite)
    valid_count = int(valid.sum())
    if valid_count == 0:
        raise ValueError("p_bio contains no finite values")

    values = finite[valid]
    cells_gt_threshold = int((values > float(detection_threshold)).sum())
    cells_gt_09 = int((values > 0.9).sum())
    excess_mass = float(np.maximum(values - float(detection_threshold), 0.0).sum())
    return {
        "grid_shape": "x".join(map(str, p_bio.shape)),
        "valid_cell_count": valid_count,
        "p_bio_mean": float(values.mean()),
        "p_bio_median": float(np.median(values)),
        "p_bio_max": float(values.max()),
        "cells_gt_threshold": cells_gt_threshold,
        "cells_gt_0_9": cells_gt_09,
        "excess_mass_gt_threshold": excess_mass,
        "sanity_alert": cells_gt_threshold >= int(min_cells),
    }


def _raw_file_count(raw_root: Path | None, case_id: str) -> int | None:
    if raw_root is None:
        return None
    case_dir = raw_root / case_id
    if not case_dir.exists():
        return None
    return sum(1 for path in case_dir.iterdir() if path.is_file())


def build_real_h1_sanity(
    *,
    manifest_path: Path,
    output_root: Path,
    out_dir: Path,
    methods: list[str],
    raw_root: Path | None = None,
    detection_threshold: float = 0.5,
    min_cells: int = 50,
    redact_paths: bool = False,
) -> dict[str, Any]:
    manifest = pd.read_csv(manifest_path)
    required_columns = {"case_id", "radar_id", "case_class", "usable_for_main_metrics"}
    missing = required_columns.difference(manifest.columns)
    if missing:
        raise ValueError(f"{manifest_path} missing required columns: {sorted(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest.copy()
    manifest["raw_file_count"] = [_raw_file_count(raw_root, str(case_id)) for case_id in manifest["case_id"]]

    score_rows: list[dict[str, Any]] = []
    missing_outputs: list[dict[str, str]] = []
    for _, case in manifest.iterrows():
        case_id = str(case["case_id"])
        for method in methods:
            output_path = output_root / method / f"{case_id}.npz"
            displayed_output_path = Path("<output_root>") / method / f"{case_id}.npz" if redact_paths else output_path
            row: dict[str, Any] = {
                "case_id": case_id,
                "radar_id": str(case["radar_id"]),
                "case_class": str(case["case_class"]),
                "method": method,
                "output_path": str(displayed_output_path),
                "available": output_path.exists(),
                "detection_threshold": float(detection_threshold),
                "min_cells": int(min_cells),
                "usable_for_main_metrics": _coerce_bool(case["usable_for_main_metrics"]),
            }
            if output_path.exists():
                row.update(
                    summarize_probability_grid(
                        _load_p_bio(output_path),
                        detection_threshold=detection_threshold,
                        min_cells=min_cells,
                    )
                )
            else:
                missing_outputs.append({"case_id": case_id, "method": method, "path": str(displayed_output_path)})
            score_rows.append(row)

    scores = pd.DataFrame(score_rows)
    available = scores[scores["available"]].copy()
    if available.empty:
        summary = pd.DataFrame(
            columns=[
                "method",
                "available_case_count",
                "sanity_alert_count",
                "sanity_alert_rate",
                "mean_p_bio_mean",
                "median_cells_gt_threshold",
                "min_cells_gt_threshold",
                "median_cells_gt_0_9",
            ]
        )
    else:
        summary = (
            available.groupby("method", as_index=False)
            .agg(
                available_case_count=("case_id", "nunique"),
                sanity_alert_count=("sanity_alert", "sum"),
                mean_p_bio_mean=("p_bio_mean", "mean"),
                median_cells_gt_threshold=("cells_gt_threshold", "median"),
                min_cells_gt_threshold=("cells_gt_threshold", "min"),
                median_cells_gt_0_9=("cells_gt_0_9", "median"),
                max_p_bio_max=("p_bio_max", "max"),
            )
            .sort_values("method")
            .reset_index(drop=True)
        )
        summary["sanity_alert_count"] = summary["sanity_alert_count"].astype(int)
        summary["sanity_alert_rate"] = summary["sanity_alert_count"] / summary["available_case_count"]

    manifest_out = out_dir / "real_h1_sanity_manifest.csv"
    scores_out = out_dir / "real_h1_sanity_scores.csv"
    summary_out = out_dir / "real_h1_sanity_summary.csv"
    json_out = out_dir / "real_h1_sanity_summary.json"
    readme_out = out_dir / "README.md"

    manifest.to_csv(manifest_out, index=False)
    scores.to_csv(scores_out, index=False)
    summary.to_csv(summary_out, index=False)

    payload = {
        "manifest": str(manifest_path),
        "output_root": "<output_root>" if redact_paths else str(output_root),
        "raw_root": "<raw_root>" if redact_paths and raw_root is not None else str(raw_root) if raw_root is not None else None,
        "method_count": len(methods),
        "methods": methods,
        "case_count": int(manifest["case_id"].nunique()),
        "radar_count": int(manifest["radar_id"].nunique()),
        "detection_threshold": float(detection_threshold),
        "min_cells": int(min_cells),
        "interpretation": (
            "contextual real-H1 strong-candidate sanity check only; these cases are "
            "not used for main HardCases v0.1 threshold calibration, Pd/FPR claims, "
            "or ecological validity claims"
        ),
        "missing_output_count": len(missing_outputs),
        "missing_outputs": missing_outputs,
        "summary_by_method": summary.to_dict(orient="records"),
        "outputs": {
            "manifest_csv": str(manifest_out),
            "scores_csv": str(scores_out),
            "summary_csv": str(summary_out),
            "summary_json": str(json_out),
        },
    }
    json_out.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    readme_out.write_text(
        "\n".join(
            [
                "# Real-H1 Strong-Candidate Sanity Set",
                "",
                "This directory summarizes a contextual real-data sanity set for AeroTrack HardCases v0.1.",
                "The cases are pre-existing strong-H1 candidate windows from the v0-lite development artifact.",
                "They are not expert-adjudicated ecological truth and are not used for the main v0.1 Pd/FPR result.",
                "",
                "The sanity rule is intentionally simple: an output alerts when at least "
                f"{min_cells} finite cells have `p_bio > {detection_threshold}`.",
                "This checks that obvious strong biological-candidate windows produce broad biological mass in legacy outputs.",
                "",
                "Files:",
                "",
                "- `real_h1_sanity_manifest.csv`: case metadata and raw-volume counts when available.",
                "- `real_h1_sanity_scores.csv`: per-case, per-method `p_bio` summaries.",
                "- `real_h1_sanity_summary.csv`: method-level sanity alert counts.",
                "- `real_h1_sanity_summary.json`: machine-readable summary and interpretation.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the contextual real-H1 strong-candidate sanity summary.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--detection-threshold", type=float, default=0.5)
    parser.add_argument("--min-cells", type=int, default=50)
    parser.add_argument("--redact-paths", action="store_true", help="Redact local filesystem roots from generated tables.")
    args = parser.parse_args(argv)

    summary = build_real_h1_sanity(
        manifest_path=args.manifest,
        output_root=args.output_root,
        out_dir=args.out_dir,
        methods=list(args.methods),
        raw_root=args.raw_root,
        detection_threshold=args.detection_threshold,
        min_cells=args.min_cells,
        redact_paths=args.redact_paths,
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
