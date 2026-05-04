from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm import (
    RVFMTransferConfig,
    load_train_config,
    run_hardcases_patch_transfer,
    run_hardcases_transfer,
)


def _csv_values(value: str | None) -> tuple[str, ...]:
    if value is None or not value.strip():
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _csv_floats(value: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if value is None or not value.strip():
        return default
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a frozen RVFM encoder transfer benchmark on HardCases RVFM shards."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/rvfm_next_channel_trend_base_no_gate_v0.json"))
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rvfm/hardcases_transfer"))
    parser.add_argument("--feature-sets", type=str, default="raw,rvfm,raw_rvfm")
    parser.add_argument("--train-splits", type=str, default="train")
    parser.add_argument("--validation-splits", type=str, default="validation")
    parser.add_argument("--test-splits", type=str, default="test")
    parser.add_argument("--event-fpr-targets", type=str, default="0.01,0.05,0.10")
    parser.add_argument("--include-daytime-insect-as-positive", action="store_true")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1.0e-2)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument(
        "--patch-level",
        action="store_true",
        help="Run sparse truth-aware patch-level transfer for synthetic injection/H0 shards.",
    )
    parser.add_argument(
        "--apply-data-filter",
        action="store_true",
        help="Apply the config data_filter before transfer. Defaults off so transfer scores all labeled shards.",
    )
    args = parser.parse_args()

    transfer_config = RVFMTransferConfig(
        feature_sets=_csv_values(args.feature_sets) or ("raw",),
        include_daytime_insect_as_positive=bool(args.include_daytime_insect_as_positive),
        train_splits=_csv_values(args.train_splits) or ("train",),
        validation_splits=_csv_values(args.validation_splits) or ("validation",),
        test_splits=_csv_values(args.test_splits) or ("test",),
        event_fpr_targets=_csv_floats(args.event_fpr_targets, (0.01, 0.05, 0.10)),
        epochs=max(1, int(args.epochs)),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        batch_size=max(1, int(args.batch_size)),
        apply_data_filter=bool(args.apply_data_filter),
    )
    if args.patch_level:
        result = run_hardcases_patch_transfer(
            shard_root=args.shard_root,
            config=load_train_config(args.config),
            checkpoint=args.checkpoint,
            out_dir=args.out_dir,
            transfer_config=transfer_config,
        )
    else:
        result = run_hardcases_transfer(
            shard_root=args.shard_root,
            config=load_train_config(args.config),
            checkpoint=args.checkpoint,
            out_dir=args.out_dir,
            transfer_config=transfer_config,
            max_batches=args.max_batches,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
