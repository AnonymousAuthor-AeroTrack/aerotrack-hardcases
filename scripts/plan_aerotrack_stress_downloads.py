from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack import build_download_plan, load_cases_manifest, write_download_plan
from src.aerotrack.source_assets import DEFAULT_MRMS_PRODUCTS, assets_for_cases
from src.aerotrack.stress_manifest import load_stress_cases


def _csv(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan storage-aware AeroTrack stress benchmark downloads.")
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--case-manifest", type=Path, default=Path("configs/aerotrack/benchmark_cases_expansion_v0.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/aerotrack"))
    parser.add_argument("--out-plan", type=Path, default=Path("runs/aerotrack/stress_publication_v0/download_plan.json"))
    parser.add_argument("--providers", type=_csv, default=("nexrad", "mrms", "hrrr", "gfs"))
    parser.add_argument("--mrms-products", type=_csv, default=DEFAULT_MRMS_PRODUCTS)
    parser.add_argument("--nexrad-max-files", type=int, default=24)
    parser.add_argument("--mrms-max-files-per-product", type=int, default=2)
    parser.add_argument("--reserve-gb", type=float, default=25.0)
    parser.add_argument("--max-download-gb", type=float, default=250.0)
    parser.add_argument("--allow-unknown-size", action="store_true")
    parser.add_argument("--resolve-http-sizes", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    args = parser.parse_args()

    if args.stress_manifest is not None:
        cases = [case.to_aerotrack_case() for case in load_stress_cases(args.stress_manifest)]
    else:
        cases = load_cases_manifest(args.case_manifest)

    assets = assets_for_cases(
        cases,
        data_root=args.data_root,
        providers=args.providers,
        nexrad_max_files=args.nexrad_max_files,
        mrms_max_files_per_product=args.mrms_max_files_per_product,
        mrms_products=args.mrms_products,
        timeout_s=args.timeout_s,
    )
    plan = build_download_plan(
        assets,
        data_root=args.data_root,
        reserve_bytes=int(args.reserve_gb * 1024**3),
        max_download_bytes=int(args.max_download_gb * 1024**3),
        allow_unknown_size=args.allow_unknown_size,
        resolve_http_sizes=args.resolve_http_sizes,
        timeout_s=args.timeout_s,
    )
    plan["source_manifest"] = str(args.stress_manifest or args.case_manifest)
    plan["providers"] = list(args.providers)
    write_download_plan(plan, args.out_plan)
    print(
        json.dumps(
            {
                "out_plan": str(args.out_plan),
                "num_assets": plan["num_assets"],
                "estimated_new_bytes": plan["estimated_new_bytes"],
                "ok_to_download": plan["ok_to_download"],
                "failures": plan["failures"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
