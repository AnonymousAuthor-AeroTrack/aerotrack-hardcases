from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm import calibrate_next_residual_scale, load_train_config


def _csv_values(value: str | None) -> tuple[str, ...] | None:
    if value is None or not value.strip():
        return None
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _float_values(value: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate RVFM next-volume residual scale on a split.")
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/rvfm_next_v0.json"))
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rvfm/next_residual_calibration"))
    parser.add_argument("--splits", type=str, default="validation")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--objective", type=str, default="reflectivity_dbz", choices=["reflectivity_dbz", "overall", "gate"])
    parser.add_argument(
        "--scales",
        type=str,
        default="0,0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.75,1.0",
        help="Comma-separated residual scales to evaluate.",
    )
    args = parser.parse_args()

    result = calibrate_next_residual_scale(
        shard_root=args.shard_root,
        checkpoint=args.checkpoint,
        config=load_train_config(args.config),
        scales=_float_values(args.scales),
        objective=args.objective,
        splits=_csv_values(args.splits),
        max_batches=args.max_batches,
        out_dir=args.out_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
