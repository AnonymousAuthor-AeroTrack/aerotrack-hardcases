from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.aerotrack import (
    AeroTrackCase,
    limit_volume_grid,
    load_cases_manifest,
    load_config,
    read_moment_sequence,
    run_injection_amplitude_sweep,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an AeroTrack real-background threshold calibration and injection amplitude sweep."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_cases_v0.json"),
    )
    parser.add_argument("--case", type=str, required=True)
    parser.add_argument(
        "--calibration-case",
        type=str,
        default=None,
        help="Optional separate case_id to use as the H0 calibration/control background.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/real_background_calibration"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--calibration-max-files", type=int, default=None)
    parser.add_argument("--max-times", type=int, default=None)
    parser.add_argument("--max-azimuth", type=int, default=None)
    parser.add_argument("--max-range", type=int, default=None)
    parser.add_argument("--azimuth-stride", type=int, default=1)
    parser.add_argument("--range-stride", type=int, default=1)
    parser.add_argument("--amplitudes-dbz", type=_floats_csv, default=(4.0, 6.0, 8.0, 10.0, 12.0))
    parser.add_argument("--false-event-rates", type=_floats_csv, default=(0.01, 0.05, 0.10))
    parser.add_argument("--start-azimuth-idx", type=int, default=2)
    parser.add_argument("--start-range-idx", type=int, default=5)
    parser.add_argument("--delta-azimuth-per-t", type=float, default=0.5)
    parser.add_argument("--delta-range-per-t", type=float, default=1.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    case = _select_case(args.case, args.case_manifest)
    calibration_case = _select_case(args.calibration_case, args.case_manifest) if args.calibration_case else case
    if args.max_files is not None:
        case = replace(case, local_paths=case.local_paths[: max(1, int(args.max_files))])
    calibration_max_files = args.calibration_max_files if args.calibration_max_files is not None else args.max_files
    if calibration_max_files is not None:
        calibration_case = replace(
            calibration_case,
            local_paths=calibration_case.local_paths[: max(1, int(calibration_max_files))],
        )
    if not case.local_paths:
        raise SystemExit(f"case_id {case.case_id!r} has no local_paths in {args.case_manifest}")
    if not calibration_case.local_paths:
        raise SystemExit(f"calibration case_id {calibration_case.case_id!r} has no local_paths in {args.case_manifest}")

    background = read_moment_sequence(case.local_paths, site_id=case.site_id)
    background = limit_volume_grid(
        background,
        max_times=args.max_times,
        max_azimuth=args.max_azimuth,
        max_range=args.max_range,
        azimuth_stride=args.azimuth_stride,
        range_stride=args.range_stride,
    )
    calibration_background = background
    if calibration_case.case_id != case.case_id or calibration_case.local_paths != case.local_paths:
        calibration_background = read_moment_sequence(calibration_case.local_paths, site_id=calibration_case.site_id)
        calibration_background = limit_volume_grid(
            calibration_background,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )
    report = run_injection_amplitude_sweep(
        background,
        amplitudes_dbz=args.amplitudes_dbz,
        config=cfg,
        case=case,
        calibration_background=calibration_background,
        calibration_case=calibration_case,
        false_event_rates=args.false_event_rates,
        start_azimuth_idx=args.start_azimuth_idx,
        start_range_idx=args.start_range_idx,
        delta_azimuth_per_t=args.delta_azimuth_per_t,
        delta_range_per_t=args.delta_range_per_t,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "report.json"
    background_csv = args.out_dir / "background_calibration.csv"
    sweep_csv = args.out_dir / "amplitude_sweep.csv"
    summary_csv = args.out_dir / "summary.csv"
    report["artifact_paths"] = {
        "report_json": str(report_path),
        "background_calibration_csv": str(background_csv),
        "amplitude_sweep_csv": str(sweep_csv),
        "summary_csv": str(summary_csv),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(background_csv, report["background_rows"])
    _write_csv(sweep_csv, report["sweep_rows"])
    _write_csv(summary_csv, report["summary_rows"])

    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "report_json": str(report_path),
                "shape": report["background_summary"]["shape"],
                "calibration_shape": report["calibration_background_summary"]["shape"],
                "calibration_case": report["calibration_case"]["case_id"],
                "num_sweep_rows": len(report["sweep_rows"]),
                "summary_csv": str(summary_csv),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
