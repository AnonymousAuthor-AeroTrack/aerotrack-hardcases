from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.data import (  # noqa: E402
    RVFMShardFilterConfig,
    compute_npz_shard_quality,
    filter_npz_shards_by_metadata,
    find_npz_shards,
    shard_passes_quality_filter,
)


def _csv_values(value: str | None) -> tuple[str, ...] | None:
    if value is None or not value.strip():
        return None
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed and parsed not in {float("inf"), float("-inf")} else None


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p25": None, "median": None, "p75": None, "max": None}
    ordered = sorted(values)

    def q(frac: float) -> float:
        if len(ordered) == 1:
            return float(ordered[0])
        pos = frac * (len(ordered) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        weight = pos - lo
        return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)

    return {"min": q(0.0), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": q(1.0)}


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "valid_fraction",
        "target_valid_fraction",
        "target_physical_valid_fraction",
        "target_reflectivity_valid_fraction",
        "next_persistence_mse",
    )
    summary: dict[str, Any] = {
        "count": len(rows),
        "by_split": dict(Counter(str(row.get("split", "unknown")) for row in rows)),
        "by_case_class": dict(Counter(str(row.get("case_class", "unknown")) for row in rows)),
        "quality": {},
    }
    for field in fields:
        values = [_finite(row.get(field)) for row in rows]
        summary["quality"][field] = _percentiles([float(value) for value in values if value is not None])
    return summary


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "path",
        "case_id",
        "case_class",
        "radar_id",
        "split",
        "passes_filter",
        "valid_fraction",
        "target_valid_fraction",
        "target_physical_valid_fraction",
        "target_reflectivity_valid_fraction",
        "next_persistence_mse",
        "next_reflectivity_persistence_mse",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            channel_mse = row.get("next_persistence_mse_by_channel", {})
            writer.writerow(
                {
                    **{field: row.get(field) for field in fields if field != "next_reflectivity_persistence_mse"},
                    "next_reflectivity_persistence_mse": (
                        channel_mse.get("reflectivity_dbz") if isinstance(channel_mse, dict) else None
                    ),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen RVFM NPZ shards for next-volume data quality.")
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split filter.")
    parser.add_argument("--min-target-valid-fraction", type=float, default=None)
    parser.add_argument("--min-target-reflectivity-valid-fraction", type=float, default=None)
    parser.add_argument("--min-next-persistence-mse", type=float, default=None)
    parser.add_argument("--min-next-reflectivity-persistence-mse", type=float, default=None)
    parser.add_argument("--require-real-target", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--csv-out", type=Path, default=None)
    parser.add_argument("--include-rows", action="store_true", help="Embed per-shard rows in the JSON report.")
    args = parser.parse_args()

    shards = find_npz_shards(args.shard_root)
    splits = _csv_values(args.splits)
    if splits is not None:
        shards = filter_npz_shards_by_metadata(shards, splits=splits)

    config = RVFMShardFilterConfig(
        min_target_valid_fraction=args.min_target_valid_fraction,
        min_target_reflectivity_valid_fraction=args.min_target_reflectivity_valid_fraction,
        min_next_persistence_mse=args.min_next_persistence_mse,
        min_next_reflectivity_persistence_mse=args.min_next_reflectivity_persistence_mse,
        require_real_target=bool(args.require_real_target),
    )
    rows: list[dict[str, Any]] = []
    for shard in shards:
        quality = compute_npz_shard_quality(shard)
        quality["passes_filter"] = shard_passes_quality_filter(quality, config)
        rows.append(quality)

    passed = [row for row in rows if bool(row.get("passes_filter"))]
    failed = [row for row in rows if not bool(row.get("passes_filter"))]
    failures_by_reason: dict[str, int] = defaultdict(int)
    for row in failed:
        if (row.get("target_valid_fraction") or 0.0) < (args.min_target_valid_fraction or 0.0):
            failures_by_reason["target_valid_fraction"] += 1
        if (row.get("target_reflectivity_valid_fraction") or 0.0) < (
            args.min_target_reflectivity_valid_fraction or 0.0
        ):
            failures_by_reason["target_reflectivity_valid_fraction"] += 1
        if (row.get("next_persistence_mse") or 0.0) < (args.min_next_persistence_mse or 0.0):
            failures_by_reason["next_persistence_mse"] += 1
        channel_mse = row.get("next_persistence_mse_by_channel", {})
        reflectivity_mse = channel_mse.get("reflectivity_dbz") if isinstance(channel_mse, dict) else None
        if (reflectivity_mse or 0.0) < (args.min_next_reflectivity_persistence_mse or 0.0):
            failures_by_reason["next_reflectivity_persistence_mse"] += 1
        if args.require_real_target and bool(row.get("target_is_padded", False)):
            failures_by_reason["target_is_padded"] += 1

    result: dict[str, Any] = {
        "shard_root": str(args.shard_root),
        "splits": None if splits is None else list(splits),
        "filter": {
            "min_target_valid_fraction": args.min_target_valid_fraction,
            "min_target_reflectivity_valid_fraction": args.min_target_reflectivity_valid_fraction,
            "min_next_persistence_mse": args.min_next_persistence_mse,
            "min_next_reflectivity_persistence_mse": args.min_next_reflectivity_persistence_mse,
            "require_real_target": bool(args.require_real_target),
        },
        "total": _summarize(rows),
        "passed": _summarize(passed),
        "failed": _summarize(failed),
        "failures_by_reason": dict(sorted(failures_by_reason.items())),
    }
    if args.include_rows:
        result["rows"] = rows
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.csv_out is not None:
        _write_csv(rows, args.csv_out)
    print(text)


if __name__ == "__main__":
    main()
