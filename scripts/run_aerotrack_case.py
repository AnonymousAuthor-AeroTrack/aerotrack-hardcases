from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.aerotrack import AeroTrackCase, load_cases_manifest, load_config, run_case


def _select_case(case_id: str, manifest: Path | None) -> AeroTrackCase:
    if manifest is not None:
        for case in load_cases_manifest(manifest):
            if case.case_id == case_id:
                return case
        raise SystemExit(f"case_id {case_id!r} not found in {manifest}")
    if case_id != "synthetic_smoke":
        raise SystemExit("--case-manifest is required for non-synthetic cases")
    return AeroTrackCase(
        case_id="synthetic_smoke",
        site_id="SYN",
        category="synthetic_low_snr_bioscatter",
        label_policy="synthetic_cell_mask",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AeroTrack v0 case.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument("--case", type=str, default="synthetic_smoke")
    parser.add_argument("--case-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/aerotrack/synthetic_smoke"))
    parser.add_argument("--save-arrays", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    case = _select_case(args.case, args.case_manifest)
    result = run_case(case, cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.out_dir / "summary.json"
    summary = result.as_dict()
    if args.save_arrays:
        arrays_path = args.out_dir / "posterior_arrays.npz"
        np.savez_compressed(
            arrays_path,
            p_bio=result.posterior.p_bio,
            p_bird=result.posterior.p_bird,
            p_insect=result.posterior.p_insect,
            p_weather_or_clutter=result.posterior.p_weather_or_clutter,
            p_uncertain=result.posterior.p_uncertain,
            reliability_score=result.posterior.reliability_score,
        )
        summary["artifact_paths"]["posterior_arrays_npz"] = str(arrays_path)
    summary["artifact_paths"]["summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"summary_json": str(summary_path), "decision_flags": summary["posterior"]["decision_flags"]}, sort_keys=True))


if __name__ == "__main__":
    main()
