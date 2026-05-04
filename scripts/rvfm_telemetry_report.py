from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _weighted_channel_losses(rows: list[dict[str, Any]], method: str, channels: list[str]) -> dict[str, float | None]:
    sums = {channel: 0.0 for channel in channels}
    counts = {channel: 0.0 for channel in channels}
    for row in rows:
        losses = row.get("channel_losses", {}).get(method, {})
        valid_counts = row.get("channel_valid_counts", {})
        for channel in channels:
            count = float(valid_counts.get(channel, 0.0) or 0.0)
            value = losses.get(channel)
            if value is None or count <= 0.0:
                continue
            sums[channel] += float(value) * count
            counts[channel] += count
    return {channel: (sums[channel] / counts[channel] if counts[channel] else None) for channel in channels}


def _channel_ratios(rows: list[dict[str, Any]], channels: list[str]) -> dict[str, float | None]:
    model = _weighted_channel_losses(rows, "model", channels)
    persistence = _weighted_channel_losses(rows, "persistence", channels)
    return {
        channel: (
            None
            if model[channel] is None or persistence[channel] is None or persistence[channel] == 0.0
            else float(model[channel]) / float(persistence[channel])
        )
        for channel in channels
    }


def _loss_ratio(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    if not rows:
        return {"num_batches": 0.0, "model_over_persistence": None}
    model = sum(float(row["model_loss"]) for row in rows) / len(rows)
    persistence = sum(float(row["persistence_baseline_loss"]) for row in rows) / len(rows)
    return {
        "num_batches": float(len(rows)),
        "model_loss": model,
        "persistence_loss": persistence,
        "model_over_persistence": None if persistence <= 0.0 else model / persistence,
    }


def _sort_ratio(row: dict[str, Any]) -> float:
    value = row.get("model_over_persistence_baseline")
    return float("-inf") if value is None else float(value)


def build_report(metrics: dict[str, Any], train_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    rows = list(metrics.get("batches", []))
    channels = sorted(metrics.get("channel_losses", {}).get("model", {}).keys())
    subsets = {
        "all": rows,
        "high_valid_ge_0.8": [row for row in rows if float(row.get("masked_valid_fraction") or 0.0) >= 0.8],
        "sparse_lt_0.8": [row for row in rows if float(row.get("masked_valid_fraction") or 0.0) < 0.8],
        "sparse_mid_0.3_to_0.5": [
            row for row in rows if 0.3 <= float(row.get("masked_valid_fraction") or 0.0) < 0.5
        ],
        "h1_synth_injected": [row for row in rows if (row.get("case_classes") or [""])[0] == "H1_SYNTH_INJECTED"],
        "h1_stressed_real": [row for row in rows if (row.get("case_classes") or [""])[0] == "H1_STRESSED_REAL"],
        "h0_clear": [row for row in rows if (row.get("case_classes") or [""])[0] == "H0_CLEAR"],
    }
    subset_summary = {
        name: {
            **_loss_ratio(subset_rows),
            "channel_model_over_persistence": _channel_ratios(subset_rows, channels),
        }
        for name, subset_rows in subsets.items()
    }
    worst_cases = [
        {
            "case_id": row["case_ids"][0],
            "case_class": row["case_classes"][0],
            "radar_id": row["radar_ids"][0],
            "model_over_persistence": row["model_over_persistence_baseline"],
            "masked_valid_fraction": row["masked_valid_fraction"],
            "model_loss": row["model_loss"],
            "persistence_loss": row["persistence_baseline_loss"],
        }
        for row in sorted(rows, key=_sort_ratio, reverse=True)[:20]
    ]
    train_summary: dict[str, Any] = {}
    if train_metrics:
        logs = list(train_metrics.get("logs", []))
        ratios = [
            (float(row["loss_over_persistence_baseline"]), int(row["step"]))
            for row in logs
            if row.get("loss_over_persistence_baseline") is not None
        ]
        train_summary = {
            "max_steps": train_metrics.get("max_steps"),
            "last_log": logs[-1] if logs else None,
            "best_logged_loss_over_persistence": min(ratios) if ratios else None,
        }
    return {
        "num_batches": metrics.get("num_batches"),
        "num_shards": metrics.get("num_shards"),
        "overall_model_over_persistence": metrics.get("model_over_persistence_baseline"),
        "subsets": subset_summary,
        "worst_cases": worst_cases,
        "train": train_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a deep RVFM telemetry report.")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--train-metrics", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    train = json.loads(args.train_metrics.read_text(encoding="utf-8")) if args.train_metrics else None
    report = build_report(metrics, train)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
