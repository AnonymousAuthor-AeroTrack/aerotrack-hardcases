from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.aerotrack import AeroTrackCase, build_synthetic_volume, evaluate_injection_methods, inject_bioscatter_path, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an AeroTrack synthetic-injection validation smoke benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/aerotrack/default_v0.json"))
    parser.add_argument("--out-json", type=Path, default=Path("runs/aerotrack/injection_smoke/report.json"))
    parser.add_argument("--amplitude-dbz", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    cfg = load_config(args.config)
    background = build_synthetic_volume(site_id="SYN", include_signal=False, seed=args.seed)
    injected = inject_bioscatter_path(background, amplitude_dbz=args.amplitude_dbz)
    case = AeroTrackCase(
        case_id="synthetic_injection_smoke",
        site_id=injected.site_id,
        category="synthetic_injection",
        label_policy="synthetic_cell_mask",
        notes="Synthetic injected biological-like path on a no-signal background.",
    )
    report = evaluate_injection_methods(injected, config=cfg, case=case)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "out_json": str(args.out_json),
                "fixed_dropout": report["methods"]["fixed_threshold"]["false_dropout_rate"],
                "temporal_dropout": report["methods"]["aerotrack_temporal"]["false_dropout_rate"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
