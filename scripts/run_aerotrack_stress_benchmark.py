from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack import load_config
from src.aerotrack.stress_benchmark import (
    evaluate_stress_benchmark,
    materialize_stressed_volumes,
    write_stress_benchmark_artifacts,
)
from src.aerotrack.stress_manifest import load_stress_cases


def _floats_csv(text: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated float")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AeroTrack publication-path stress benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument(
        "--stress-manifest",
        type=Path,
        default=Path("configs/aerotrack/stress_publication_cases_v0.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/stress_publication_v0"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-times", type=int, default=None)
    parser.add_argument("--max-azimuth", type=int, default=None)
    parser.add_argument("--max-range", type=int, default=None)
    parser.add_argument("--azimuth-stride", type=int, default=1)
    parser.add_argument("--range-stride", type=int, default=1)
    parser.add_argument("--false-event-rates", type=_floats_csv, default=(0.01, 0.05, 0.10))
    parser.add_argument("--event-alert-fraction", type=float, default=0.01)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cases = load_stress_cases(args.stress_manifest)
    volumes = materialize_stressed_volumes(
        cases,
        config=cfg,
        max_files=args.max_files,
        max_times=args.max_times,
        max_azimuth=args.max_azimuth,
        max_range=args.max_range,
        azimuth_stride=args.azimuth_stride,
        range_stride=args.range_stride,
    )
    report = evaluate_stress_benchmark(
        cases,
        volumes,
        config=cfg,
        false_event_rates=args.false_event_rates,
        event_alert_fraction=args.event_alert_fraction,
    )
    report["source_stress_manifest"] = str(args.stress_manifest)
    report["config_hash"] = cfg.stable_hash()
    report["evaluation_params"] = {
        "max_files": args.max_files,
        "max_times": args.max_times,
        "max_azimuth": args.max_azimuth,
        "max_range": args.max_range,
        "azimuth_stride": args.azimuth_stride,
        "range_stride": args.range_stride,
        "false_event_rates": list(args.false_event_rates),
        "event_alert_fraction": float(args.event_alert_fraction),
    }
    paths = write_stress_benchmark_artifacts(report, args.out_dir)
    print(
        json.dumps(
            {
                **paths,
                "summary": report["summary"],
                "go_no_go": report["go_no_go"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
