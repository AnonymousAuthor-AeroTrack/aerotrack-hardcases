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
    case_assessment_csv_rows,
    control_case_row,
    curation_summary,
    curation_summary_csv_rows,
    curated_case_from_assessment,
    limit_volume_grid,
    load_cases_manifest,
    load_config,
    read_moment_sequence,
    split_rows,
    validate_curated_cases,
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


def _check_expected_policy(row: dict[str, Any], expected: str | None) -> None:
    if expected and row["label_policy"] != expected:
        raise SystemExit(
            f"case {row['case_id']!r} expected label_policy {expected!r}, got {row['label_policy']!r}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AeroTrack diagnostic curation and emit curated cases/splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_cases_v0.json"),
    )
    parser.add_argument(
        "--curation-manifest",
        type=Path,
        default=Path("configs/aerotrack/curation_seed_v0.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/curation_seed_v0"))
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
    args = parser.parse_args()

    cfg = load_config(args.config)
    curation_manifest = load_json(args.curation_manifest)
    cases = _case_index(load_cases_manifest(args.case_manifest))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    curated_rows: list[dict[str, Any]] = []
    assessment_rows: list[dict[str, Any]] = []
    diagnostics_paths: list[str] = []
    control_case_ids: set[str] = set()

    for pair in curation_manifest.get("assessment_pairs", ()):
        target_id = str(pair["target_case_id"])
        calibration_id = str(pair["calibration_case_id"])
        if target_id not in cases:
            raise SystemExit(f"target_case_id {target_id!r} not found in {args.case_manifest}")
        if calibration_id not in cases:
            raise SystemExit(f"calibration_case_id {calibration_id!r} not found in {args.case_manifest}")

        target_case, target_volume = _load_volume(
            cases[target_id],
            max_files=args.max_files,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )
        calibration_case, calibration_volume = _load_volume(
            cases[calibration_id],
            max_files=args.calibration_max_files if args.calibration_max_files is not None else args.max_files,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )

        diagnostics = build_case_diagnostics(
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
        diagnostics_dir = args.out_dir / "diagnostics" / target_id
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        diagnostics_path = diagnostics_dir / "report.json"
        assessment_path = diagnostics_dir / "case_assessment.json"
        diagnostics["artifact_paths"] = {
            "report_json": str(diagnostics_path),
            "case_assessment_json": str(assessment_path),
        }
        diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8")
        assessment_path.write_text(
            json.dumps(diagnostics["case_assessment"], indent=2, sort_keys=True),
            encoding="utf-8",
        )
        diagnostics_paths.append(str(diagnostics_path))

        curated = curated_case_from_assessment(
            case=target_case,
            calibration_case=calibration_case,
            assessment=diagnostics["case_assessment"],
            assessment_artifact=str(assessment_path),
            split=pair.get("target_split"),
        )
        _check_expected_policy(curated, pair.get("expected_target_label_policy"))
        curated_rows.append(curated)
        assessment_rows.append(curated)

        if calibration_id not in control_case_ids:
            control = control_case_row(
                case=calibration_case,
                supporting_assessment_artifact=str(assessment_path),
                split=str(pair.get("control_split", "train")),
            )
            _check_expected_policy(control, pair.get("expected_control_label_policy"))
            curated_rows.append(control)
            assessment_rows.append(control)
            control_case_ids.add(calibration_id)

    validate_curated_cases(curated_rows)
    splits = split_rows(curated_rows)
    summary = curation_summary(curated_rows)
    curated_cases = {
        "curation_id": curation_manifest.get("curation_id", "aerotrack_curation"),
        "source_case_manifest": str(args.case_manifest),
        "source_curation_manifest": str(args.curation_manifest),
        "label_policies": list(curation_manifest.get("label_policies", [])),
        "cases": curated_rows,
        "splits": splits,
        "summary": summary,
        "diagnostics_reports": diagnostics_paths,
        "artifact_paths": {
            "curated_cases_json": str(args.out_dir / "curated_cases.json"),
            "case_assessments_csv": str(args.out_dir / "case_assessments.csv"),
            "splits_json": str(args.out_dir / "splits.json"),
            "benchmark_summary_json": str(args.out_dir / "benchmark_summary.json"),
            "benchmark_summary_csv": str(args.out_dir / "benchmark_summary.csv"),
        },
    }

    curated_path = args.out_dir / "curated_cases.json"
    assessments_csv = args.out_dir / "case_assessments.csv"
    splits_path = args.out_dir / "splits.json"
    summary_path = args.out_dir / "benchmark_summary.json"
    summary_csv = args.out_dir / "benchmark_summary.csv"
    curated_path.write_text(json.dumps(curated_cases, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(assessments_csv, case_assessment_csv_rows(assessment_rows))
    splits_path.write_text(json.dumps(splits, indent=2, sort_keys=True), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(summary_csv, curation_summary_csv_rows(summary))

    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "curated_cases_json": str(curated_path),
                "case_assessments_csv": str(assessments_csv),
                "splits_json": str(splits_path),
                "benchmark_summary_json": str(summary_path),
                "benchmark_summary_csv": str(summary_csv),
                "num_cases": len(curated_rows),
                "summary": summary,
                "splits": splits,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
