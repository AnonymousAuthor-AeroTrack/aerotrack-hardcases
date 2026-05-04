from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack.fetch import DEFAULT_NEXRAD_BUCKET, materialize_case_sources, write_materialized_manifest
from src.aerotrack.ingest import load_cases_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch public NEXRAD Level-II files for AeroTrack cases.")
    parser.add_argument("--case-manifest", type=Path, default=Path("configs/aerotrack/benchmark_cases_real_seed_v0.json"))
    parser.add_argument("--case", type=str, default=None, help="Optional single case_id to fetch.")
    parser.add_argument("--bucket", type=str, default=DEFAULT_NEXRAD_BUCKET)
    parser.add_argument("--out-dir", type=Path, default=Path("data/aerotrack/raw"))
    parser.add_argument("--max-files", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--materialized-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_cases_v0.json"),
    )
    args = parser.parse_args()

    cases = load_cases_manifest(args.case_manifest)
    if args.case is not None:
        cases = [case for case in cases if case.case_id == args.case]
        if not cases:
            raise SystemExit(f"case_id {args.case!r} not found in {args.case_manifest}")

    rows = [
        materialize_case_sources(
            case,
            out_dir=args.out_dir,
            bucket=args.bucket,
            max_files=args.max_files,
            dry_run=args.dry_run,
            timeout_s=args.timeout_s,
        )
        for case in cases
    ]
    manifest_path = write_materialized_manifest(rows, args.materialized_manifest)
    print(json.dumps({"num_cases": len(rows), "manifest": str(manifest_path), "dry_run": bool(args.dry_run)}, sort_keys=True))


if __name__ == "__main__":
    main()
