from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.aerotrack import (
    AeroTrackCase,
    build_case_diagnostics,
    limit_volume_grid,
    load_cases_manifest,
    load_config,
    read_moment_sequence,
)


def _floats_csv(text: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated float")
    return values


def _select_case(case_id: str, manifest: Path) -> AeroTrackCase:
    for case in load_cases_manifest(manifest):
        if case.case_id == case_id:
            return case
    raise SystemExit(f"case_id {case_id!r} not found in {manifest}")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_case_volume(
    case: AeroTrackCase,
    *,
    max_files: int | None,
    max_times: int | None,
    max_azimuth: int | None,
    max_range: int | None,
    azimuth_stride: int,
    range_stride: int,
) -> tuple[AeroTrackCase, Any]:
    if max_files is not None:
        case = replace(case, local_paths=case.local_paths[: max(1, int(max_files))])
    if not case.local_paths:
        raise SystemExit(f"case_id {case.case_id!r} has no local_paths in manifest")
    volume = read_moment_sequence(case.local_paths, site_id=case.site_id)
    volume = limit_volume_grid(
        volume,
        max_times=max_times,
        max_azimuth=max_azimuth,
        max_range=max_range,
        azimuth_stride=azimuth_stride,
        range_stride=range_stride,
    )
    return case, volume


def _write_plots(report: dict[str, Any], out_dir: Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return []

    plot_paths: list[str] = []
    hist_rows = report["score_histogram_rows"]
    methods = sorted({row["method"] for row in hist_rows})
    for method in methods:
        fig, ax = plt.subplots(figsize=(7, 4))
        for role in ("calibration", "target"):
            rows = [row for row in hist_rows if row["method"] == method and row["role"] == role]
            if not rows:
                continue
            centers = [(float(row["bin_lower"]) + float(row["bin_upper"])) * 0.5 for row in rows]
            fractions = [float(row["fraction"]) for row in rows]
            ax.plot(centers, fractions, marker="o", linewidth=1.5, label=role)
        ax.set_title(f"{method} score distribution")
        ax.set_xlabel("score")
        ax.set_ylabel("fraction")
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = out_dir / f"score_histogram_{method}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        plot_paths.append(str(path))
    return plot_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AeroTrack case diagnostics for a target and optional H0 case.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_cases_v0.json"),
    )
    parser.add_argument("--case", type=str, required=True)
    parser.add_argument("--calibration-case", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/case_diagnostics"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--calibration-max-files", type=int, default=None)
    parser.add_argument("--max-times", type=int, default=None)
    parser.add_argument("--max-azimuth", type=int, default=None)
    parser.add_argument("--max-range", type=int, default=None)
    parser.add_argument("--azimuth-stride", type=int, default=1)
    parser.add_argument("--range-stride", type=int, default=1)
    parser.add_argument("--false-event-rates", type=_floats_csv, default=(0.01, 0.05))
    parser.add_argument("--histogram-bins", type=int, default=20)
    parser.add_argument("--azimuth-band-bins", type=int, default=30)
    parser.add_argument("--range-band-bins", type=int, default=50)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    target_case = _select_case(args.case, args.case_manifest)
    calibration_case = _select_case(args.calibration_case, args.case_manifest) if args.calibration_case else target_case
    target_case, target_volume = _load_case_volume(
        target_case,
        max_files=args.max_files,
        max_times=args.max_times,
        max_azimuth=args.max_azimuth,
        max_range=args.max_range,
        azimuth_stride=args.azimuth_stride,
        range_stride=args.range_stride,
    )
    calibration_max_files = args.calibration_max_files if args.calibration_max_files is not None else args.max_files
    calibration_case, calibration_volume = (
        (target_case, target_volume)
        if calibration_case.case_id == target_case.case_id and calibration_case.local_paths == target_case.local_paths
        else _load_case_volume(
            calibration_case,
            max_files=calibration_max_files,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )
    )

    report = build_case_diagnostics(
        target_volume,
        calibration_volume=calibration_volume,
        config=cfg,
        target_case=target_case,
        calibration_case=calibration_case,
        false_event_rates=args.false_event_rates,
        histogram_bins=args.histogram_bins,
        azimuth_band_bins=args.azimuth_band_bins,
        range_band_bins=args.range_band_bins,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "report.json"
    artifact_paths = {
        "report_json": str(report_path),
        "moment_summary_csv": str(args.out_dir / "moment_summary.csv"),
        "score_summary_csv": str(args.out_dir / "score_summary.csv"),
        "score_histogram_csv": str(args.out_dir / "score_histogram.csv"),
        "threshold_exceedance_csv": str(args.out_dir / "threshold_exceedance.csv"),
        "alert_time_csv": str(args.out_dir / "alert_time.csv"),
        "alert_azimuth_csv": str(args.out_dir / "alert_azimuth.csv"),
        "alert_range_csv": str(args.out_dir / "alert_range.csv"),
        "alert_moment_summary_csv": str(args.out_dir / "alert_moment_summary.csv"),
        "case_assessment_json": str(args.out_dir / "case_assessment.json"),
        "case_assessment_evidence_csv": str(args.out_dir / "case_assessment_evidence.csv"),
    }
    report["artifact_paths"] = artifact_paths
    if args.plots:
        report["plot_paths"] = _write_plots(report, args.out_dir)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(Path(artifact_paths["moment_summary_csv"]), report["moment_summary_rows"])
    _write_csv(Path(artifact_paths["score_summary_csv"]), report["score_summary_rows"])
    _write_csv(Path(artifact_paths["score_histogram_csv"]), report["score_histogram_rows"])
    _write_csv(Path(artifact_paths["threshold_exceedance_csv"]), report["threshold_exceedance_rows"])
    _write_csv(Path(artifact_paths["alert_time_csv"]), report["alert_time_rows"])
    _write_csv(Path(artifact_paths["alert_azimuth_csv"]), report["alert_azimuth_rows"])
    _write_csv(Path(artifact_paths["alert_range_csv"]), report["alert_range_rows"])
    _write_csv(Path(artifact_paths["alert_moment_summary_csv"]), report["alert_moment_summary_rows"])
    Path(artifact_paths["case_assessment_json"]).write_text(
        json.dumps(report["case_assessment"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(Path(artifact_paths["case_assessment_evidence_csv"]), report["case_assessment"]["evidence"])

    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "report_json": str(report_path),
                "target_shape": report["target_summary"]["shape"],
                "calibration_shape": report["calibration_summary"]["shape"],
                "calibration_case": report["calibration_case"]["case_id"],
                "decision": report["case_assessment"]["decision"],
                "confidence": report["case_assessment"]["confidence"],
                "taxon_hint": report["case_assessment"]["taxon_hint"],
                "num_threshold_rows": len(report["threshold_exceedance_rows"]),
                "num_plots": len(report.get("plot_paths", [])),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
