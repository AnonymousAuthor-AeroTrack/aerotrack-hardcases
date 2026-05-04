from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm import load_train_config, train_next_volume


def _csv_values(value: str | None) -> tuple[str, ...] | None:
    if value is None or not value.strip():
        return None
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the RVFM next-volume prediction gate.")
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/rvfm_next_v0.json"))
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rvfm/next_volume"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split filter, e.g. train.")
    parser.add_argument("--validation-splits", type=str, default=None, help="Comma-separated validation split filter.")
    parser.add_argument("--validation-every", type=int, default=None, help="Run validation every N optimizer steps.")
    parser.add_argument("--validation-max-batches", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--disable-validation", action="store_true")
    args = parser.parse_args()

    config = load_train_config(args.config)
    if (
        args.disable_validation
        or args.validation_splits is not None
        or args.validation_every is not None
        or args.validation_max_batches is not None
        or args.early_stopping_patience is not None
    ):
        validation = config.validation
        if args.disable_validation:
            validation = replace(validation, enabled=False, every_steps=0)
        if args.validation_splits is not None:
            validation = replace(validation, enabled=True, splits=_csv_values(args.validation_splits) or ("validation",))
        if args.validation_every is not None:
            validation = replace(validation, enabled=args.validation_every > 0, every_steps=max(0, args.validation_every))
        if args.validation_max_batches is not None:
            validation = replace(validation, max_batches=args.validation_max_batches)
        if args.early_stopping_patience is not None:
            validation = replace(validation, patience=max(0, args.early_stopping_patience))
        config = replace(config, validation=validation)

    result = train_next_volume(
        shard_root=args.shard_root,
        config=config,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        splits=_csv_values(args.splits),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
