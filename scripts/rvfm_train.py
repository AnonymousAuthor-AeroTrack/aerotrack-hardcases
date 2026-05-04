from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm import load_train_config, train_mae_smoke


def _csv_values(value: str | None) -> tuple[str, ...] | None:
    if value is None or not value.strip():
        return None
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an RVFM MAE training smoke over NPZ shards.")
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/rvfm_v0_small.json"))
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rvfm/mae_smoke"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split filter, e.g. train.")
    args = parser.parse_args()

    result = train_mae_smoke(
        shard_root=args.shard_root,
        config=load_train_config(args.config),
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        splits=_csv_values(args.splits),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
