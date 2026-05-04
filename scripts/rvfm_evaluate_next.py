from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm import evaluate_next_volume, load_train_config


def _csv_values(value: str | None) -> tuple[str, ...] | None:
    if value is None or not value.strip():
        return None
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RVFM next-volume prediction against persistence.")
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/rvfm_next_v0.json"))
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rvfm/next_eval"))
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split filter, e.g. validation,test.")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    args = parser.parse_args()

    result = evaluate_next_volume(
        shard_root=args.shard_root,
        checkpoint=args.checkpoint,
        config=load_train_config(args.config),
        out_dir=args.out_dir,
        max_batches=args.max_batches,
        splits=_csv_values(args.splits),
        residual_scale=args.residual_scale,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
