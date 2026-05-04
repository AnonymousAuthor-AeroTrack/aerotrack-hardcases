from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from src.aerotrack.stress_manifest import load_stress_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional bioRad/vol2bird adapter for AeroTrack stress cases.")
    parser.add_argument("--stress-manifest", type=Path, default=Path("configs/aerotrack/stress_publication_cases_v0.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/biorad_profiles"))
    parser.add_argument("--rscript", type=str, default="Rscript")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cases = load_stress_cases(args.stress_manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rscript = shutil.which(args.rscript)
    rows = []
    for case in cases:
        out_json = args.out_dir / f"{case.case_id}.json"
        row = {
            "case_id": case.case_id,
            "radar_id": case.radar_id,
            "status": "unavailable",
            "reason": None,
            "output_json": str(out_json),
        }
        if rscript is None:
            row["reason"] = "Rscript not found; install R + bioRad to enable this baseline"
        elif args.dry_run:
            row["status"] = "dry_run"
            row["reason"] = "bioRad adapter command not executed"
        else:
            # This adapter intentionally records availability without inventing
            # a repo-local R pipeline. A future slice can replace this with a
            # checked-in R script once bioRad output requirements are fixed.
            proc = subprocess.run([rscript, "--version"], capture_output=True, text=True, check=False)
            row["status"] = "tool_available"
            row["reason"] = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr) else None
        out_json.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
        rows.append(row)

    manifest = {
        "source_stress_manifest": str(args.stress_manifest),
        "num_cases": len(rows),
        "rows": rows,
    }
    manifest_path = args.out_dir / "biorad_profile_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "num_cases": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
