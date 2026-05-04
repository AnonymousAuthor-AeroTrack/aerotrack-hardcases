from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack import load_cases_manifest, load_config, run_case


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an AeroTrack benchmark manifest and write a JSON report.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument("--case-manifest", type=Path, default=Path("configs/aerotrack/benchmark_cases_v0.json"))
    parser.add_argument("--out-json", type=Path, default=Path("runs/aerotrack/benchmark_v0/report.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    cases = load_cases_manifest(args.case_manifest)
    rows = []
    for case in cases:
        result = run_case(case, cfg)
        row = result.as_dict()
        row["metrics_summary"] = {
            "brier_score": row["metrics"].get("brier_score"),
            "false_dropout_rate": row["metrics"].get("false_dropout_rate"),
            "decision_flags": row["posterior"].get("decision_flags", []),
            "num_event_tracks": len(row["posterior"].get("event_tracks", [])),
        }
        rows.append(row)

    report = {
        "benchmark_manifest": str(args.case_manifest),
        "config": str(args.config),
        "config_hash": cfg.stable_hash(),
        "num_cases": len(rows),
        "cases": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"out_json": str(args.out_json), "num_cases": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
