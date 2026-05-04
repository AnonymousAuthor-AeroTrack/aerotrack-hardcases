from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.aerotrack import (
    AeroTrackCase,
    evaluate_curated_benchmark,
    limit_volume_grid,
    load_cases_manifest,
    load_config,
    read_moment_sequence,
)
from src.aerotrack.curation import load_json


def _floats_csv(text: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated float")
    return values


def _case_index(cases: list[AeroTrackCase]) -> dict[str, AeroTrackCase]:
    return {case.case_id: case for case in cases}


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


def _load_volume(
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
        raise SystemExit(f"case_id {case.case_id!r} has no local_paths in materialized manifest")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AeroTrack methods on curated benchmark splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_expansion_cases_v0.json"),
    )
    parser.add_argument(
        "--curated-cases",
        type=Path,
        default=Path("runs/aerotrack/curation_seed_v0/curated_cases.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/curated_benchmark"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-times", type=int, default=None)
    parser.add_argument("--max-azimuth", type=int, default=None)
    parser.add_argument("--max-range", type=int, default=None)
    parser.add_argument("--azimuth-stride", type=int, default=1)
    parser.add_argument("--range-stride", type=int, default=1)
    parser.add_argument("--false-event-rates", type=_floats_csv, default=(0.01, 0.05))
    parser.add_argument("--min-event-alert-fraction", type=float, default=0.05)
    args = parser.parse_args()

    cfg = load_config(args.config)
    materialized_cases = _case_index(load_cases_manifest(args.case_manifest))
    curated_payload = load_json(args.curated_cases)
    curated_rows = [dict(row) for row in curated_payload.get("cases", ())]
    if not curated_rows:
        raise SystemExit(f"{args.curated_cases} contains no curated cases")

    volumes: dict[str, Any] = {}
    cases: dict[str, AeroTrackCase] = {}
    for row in curated_rows:
        case_id = str(row["case_id"])
        if case_id not in materialized_cases:
            raise SystemExit(f"curated case_id {case_id!r} not found in {args.case_manifest}")
        case, volume = _load_volume(
            materialized_cases[case_id],
            max_files=args.max_files,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )
        cases[case_id] = case
        volumes[case_id] = volume

    report = evaluate_curated_benchmark(
        curated_rows,
        volumes,
        config=cfg,
        cases=cases,
        false_event_rates=args.false_event_rates,
        min_event_alert_fraction=args.min_event_alert_fraction,
    )
    report["source_curated_cases"] = str(args.curated_cases)
    report["source_case_manifest"] = str(args.case_manifest)
    report["config_hash"] = cfg.stable_hash()
    report["evaluation_params"] = {
        "max_files": args.max_files,
        "max_times": args.max_times,
        "max_azimuth": args.max_azimuth,
        "max_range": args.max_range,
        "azimuth_stride": args.azimuth_stride,
        "range_stride": args.range_stride,
        "false_event_rates": list(args.false_event_rates),
        "min_event_alert_fraction": float(args.min_event_alert_fraction),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "benchmark_metrics.json"
    method_csv = args.out_dir / "method_metrics.csv"
    case_csv = args.out_dir / "case_metrics.csv"
    operating_csv = args.out_dir / "operating_points.csv"
    report["artifact_paths"] = {
        "benchmark_metrics_json": str(report_path),
        "method_metrics_csv": str(method_csv),
        "case_metrics_csv": str(case_csv),
        "operating_points_csv": str(operating_csv),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(method_csv, report["method_metrics"])
    _write_csv(case_csv, report["case_metrics"])
    _write_csv(operating_csv, report["operating_point_rows"])

    print(
        json.dumps(
            {
                "benchmark_metrics_json": str(report_path),
                "method_metrics_csv": str(method_csv),
                "case_metrics_csv": str(case_csv),
                "operating_points_csv": str(operating_csv),
                "summary": report["summary"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
