from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from src.aerotrack import (
    AeroTrackCase,
    evaluate_injection_methods,
    inject_bioscatter_path,
    load_cases_manifest,
    load_config,
    read_moment_sequence,
)


def _select_case(case_id: str, manifest: Path) -> AeroTrackCase:
    for case in load_cases_manifest(manifest):
        if case.case_id == case_id:
            return case
    raise SystemExit(f"case_id {case_id!r} not found in {manifest}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inject a labeled bioscatter path into a materialized real-radar background."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_cases_v0.json"),
    )
    parser.add_argument("--case", type=str, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("runs/aerotrack/real_background_injection/report.json"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--amplitude-dbz", type=float, default=10.0)
    parser.add_argument("--start-azimuth-idx", type=int, default=2)
    parser.add_argument("--start-range-idx", type=int, default=5)
    parser.add_argument("--delta-azimuth-per-t", type=float, default=0.5)
    parser.add_argument("--delta-range-per-t", type=float, default=1.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    case = _select_case(args.case, args.case_manifest)
    if args.max_files is not None:
        case = replace(case, local_paths=case.local_paths[: max(1, int(args.max_files))])
    if not case.local_paths:
        raise SystemExit(f"case_id {case.case_id!r} has no local_paths in {args.case_manifest}")

    background = read_moment_sequence(case.local_paths, site_id=case.site_id)
    injected = inject_bioscatter_path(
        background,
        amplitude_dbz=args.amplitude_dbz,
        start_azimuth_idx=args.start_azimuth_idx,
        start_range_idx=args.start_range_idx,
        delta_azimuth_per_t=args.delta_azimuth_per_t,
        delta_range_per_t=args.delta_range_per_t,
    )
    injection_case = replace(
        case,
        category=f"{case.category}_real_background_injection",
        label_policy="synthetic_cell_mask_on_real_background",
        notes=f"Synthetic biological-like path injected into materialized real radar background for {case.case_id}.",
    )
    report = evaluate_injection_methods(injected, config=cfg, case=injection_case)
    report["background_summary"] = background.summary_dict()
    report["background_metadata"] = dict(background.metadata)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "out_json": str(args.out_json),
                "shape": report["background_summary"]["shape"],
                "fixed_dropout": report["methods"]["fixed_threshold"]["false_dropout_rate"],
                "temporal_dropout": report["methods"]["aerotrack_temporal"]["false_dropout_rate"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
