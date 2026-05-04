from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack import load_cases_manifest
from src.aerotrack.stress_manifest import (
    build_stress_cases_from_materialized,
    stress_manifest_summary,
    validate_stress_cases,
    write_stress_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a frozen AeroTrack stress benchmark manifest.")
    parser.add_argument(
        "--materialized-manifest",
        type=Path,
        default=Path("data/aerotrack/manifests/materialized_expansion_cases_v0.json"),
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("configs/aerotrack/stress_publication_cases_v0.json"),
    )
    parser.add_argument("--max-cases", type=int, default=72)
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    materialized = load_cases_manifest(args.materialized_manifest)
    cases = build_stress_cases_from_materialized(materialized, max_cases=args.max_cases)
    if not args.skip_validation:
        try:
            validate_stress_cases(cases)
        except ValueError as exc:
            raise SystemExit(f"generated stress manifest is invalid: {exc}") from exc
    write_stress_cases(cases, args.out_manifest)
    print(
        json.dumps(
            {
                "out_manifest": str(args.out_manifest),
                "summary": stress_manifest_summary(cases),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
