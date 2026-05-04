from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.data import find_npz_shards
from src.aerotrack.models.rvfm.tensorize import load_npz_shard_metadata


CASE_COLUMNS = [
    "case_id",
    "split",
    "case_class",
    "top_level_label",
    "radar_id",
    "source_case_id",
    "derived_from_case_id",
    "stressor_type",
    "truth_source",
    "clip_count",
    "source_window_file_count",
    "source_window_total_file_count",
    "local_file_count",
    "source_file_count",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _top_level_label(case_class: str) -> str:
    if case_class.startswith("H1"):
        return "H1"
    if case_class.startswith("H0"):
        return "H0"
    if case_class.startswith("U"):
        return "U"
    return "MIXED" if "MIXED" in case_class else "UNKNOWN"


def _uniq(values: Sequence[Any]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for value in values:
        key = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _canonical_line(record: Mapping[str, Any]) -> bytes:
    return (json.dumps(_json_safe(record), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _case_record(case_id: str, metas: Sequence[Mapping[str, Any]], *, config_path: Path) -> dict[str, Any]:
    first = dict(metas[0])
    local_paths = _uniq([path for meta in metas for path in (meta.get("local_paths") or [])])
    source_files = _uniq([path for meta in metas for path in (meta.get("source_files") or [])])
    clips = sorted({str(meta.get("clip_id", "")) for meta in metas if meta.get("clip_id") is not None})
    case_class = str(first.get("case_class", "unknown"))
    source_case_id = str(first.get("source_case_id", first.get("derived_from_case_id", case_id)))
    derived_from = first.get("derived_from_case_id")
    stressor_type = str(first.get("stressor_type", "none"))
    record = {
        "benchmark_name": "aerotrack_hardcases",
        "benchmark_version": "0.1-prototype",
        "manifest_schema": "rvfm_layer1_case_manifest_v1",
        "config_path": _display_path(config_path),
        "case_id": case_id,
        "split": str(first.get("split", "unknown")),
        "case_class": case_class,
        "top_level_label": _top_level_label(case_class),
        "radar_id": str(first.get("radar_id", first.get("site_id", "UNKNOWN"))),
        "site_id": str(first.get("site_id", first.get("radar_id", "UNKNOWN"))),
        "source_case_id": source_case_id,
        "derived_from_case_id": derived_from,
        "stressor_type": stressor_type,
        "stressor_parameters": first.get("stressor_parameters", {}),
        "truth_source": str(first.get("truth_source", "")),
        "tensorizer": str(first.get("tensorizer", "")),
        "source_schema": str(first.get("source_schema", "")),
        "window_read_mode": str(first.get("window_read_mode", "")),
        "short_clip_policy": str(first.get("short_clip_policy", "")),
        "clip_count": len(clips),
        "clip_ids": clips,
        "source_window_file_count": int(first.get("source_window_file_count", len(local_paths)) or 0),
        "source_window_total_file_count": int(first.get("source_window_total_file_count", len(source_files)) or 0),
        "local_paths": local_paths,
        "local_file_count": len(local_paths),
        "source_files": source_files,
        "source_file_count": len(source_files),
        "nyquist_velocity_mps": first.get("nyquist_velocity_mps"),
        "input_shape": first.get("input_shape"),
        "sweep_count": first.get("sweep_count"),
    }
    return _json_safe(record)


def _cross_split_derived_case_ids(records: Sequence[Mapping[str, Any]]) -> set[str]:
    split_by_case = {str(record["case_id"]): str(record.get("split", "unknown")) for record in records}
    out: set[str] = set()
    for record in records:
        case_id = str(record["case_id"])
        source_case = str(record.get("source_case_id") or record.get("derived_from_case_id") or "")
        if source_case and source_case != case_id and source_case in split_by_case:
            if split_by_case[source_case] != str(record.get("split", "unknown")):
                out.add(case_id)
    return out


def freeze_manifest(
    *,
    config_path: Path,
    out_dir: Path,
    exclude_cross_split_derived: bool = False,
) -> dict[str, Any]:
    config = _load_json(config_path)
    shard_root = ROOT / str(config["shard_root"])
    shards = find_npz_shards(shard_root)
    if not shards:
        raise ValueError(f"no shards found under {shard_root}")

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for shard in shards:
        meta = load_npz_shard_metadata(shard)
        case_id = str(meta.get("case_id", Path(shard).parent.name))
        grouped[case_id].append(meta)

    records = [_case_record(case_id, grouped[case_id], config_path=config_path) for case_id in sorted(grouped)]
    excluded_case_ids: list[str] = []
    if exclude_cross_split_derived:
        excluded = _cross_split_derived_case_ids(records)
        excluded_case_ids = sorted(excluded)
        records = [record for record in records if str(record["case_id"]) not in excluded]
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "hardcases_prototype_v0_1_manifest.jsonl"
    csv_path = out_dir / "hardcases_prototype_v0_1_manifest.csv"
    sha = hashlib.sha256()
    with jsonl_path.open("wb") as handle:
        for record in records:
            line = _canonical_line(record)
            handle.write(line)
            sha.update(line)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CASE_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({col: record.get(col) for col in CASE_COLUMNS})

    counts_by_split_class: dict[str, int] = {}
    counts_by_class: dict[str, int] = {}
    counts_by_split: dict[str, int] = {}
    radars: set[str] = set()
    for record in records:
        split = str(record["split"])
        case_class = str(record["case_class"])
        counts_by_split_class[f"{split}/{case_class}"] = counts_by_split_class.get(f"{split}/{case_class}", 0) + 1
        counts_by_class[case_class] = counts_by_class.get(case_class, 0) + 1
        counts_by_split[split] = counts_by_split.get(split, 0) + 1
        radars.add(str(record["radar_id"]))

    summary = {
        "config_path": _display_path(config_path),
        "shard_root": _display_path(shard_root),
        "shard_count": len(shards),
        "case_count": len(records),
        "excluded_cross_split_derived_case_count": len(excluded_case_ids),
        "excluded_cross_split_derived_case_ids": excluded_case_ids,
        "radar_count": len(radars),
        "radar_ids": sorted(radars),
        "counts_by_split": dict(sorted(counts_by_split.items())),
        "counts_by_class": dict(sorted(counts_by_class.items())),
        "counts_by_split_class": dict(sorted(counts_by_split_class.items())),
        "manifest_jsonl": _display_path(jsonl_path),
        "manifest_csv": _display_path(csv_path),
        "manifest_sha256": sha.hexdigest(),
    }
    (out_dir / "manifest_freeze_report.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze the Layer 1 HardCases prototype manifest and hash it.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exclude-cross-split-derived", action="store_true")
    args = parser.parse_args(argv)
    summary = freeze_manifest(
        config_path=args.config,
        out_dir=args.out_dir,
        exclude_cross_split_derived=bool(args.exclude_cross_split_derived),
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
