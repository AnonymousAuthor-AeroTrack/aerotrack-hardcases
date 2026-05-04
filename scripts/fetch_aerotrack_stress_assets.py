from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack import fetch_download_plan, load_download_plan, write_fetch_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch assets from a storage-checked AeroTrack download plan.")
    parser.add_argument("--download-plan", type=Path, default=Path("runs/aerotrack/stress_publication_v0/download_plan.json"))
    parser.add_argument("--out-results", type=Path, default=Path("runs/aerotrack/stress_publication_v0/download_results.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--allow-unsafe-plan", action="store_true")
    args = parser.parse_args()

    plan = load_download_plan(args.download_plan)
    results = fetch_download_plan(
        plan,
        dry_run=args.dry_run,
        skip_existing=args.skip_existing,
        timeout_s=args.timeout_s,
        require_ok_to_download=not args.allow_unsafe_plan,
    )
    write_fetch_results(results, args.out_results)
    print(
        json.dumps(
            {
                "out_results": str(args.out_results),
                "num_assets": results["num_assets"],
                "num_downloaded": results["num_downloaded"],
                "num_skipped_existing": results["num_skipped_existing"],
                "num_failed": results["num_failed"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
