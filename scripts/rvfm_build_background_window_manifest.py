from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CASE_CLASS_PREFIXES = {
    "h0_clear": "H0_CLEAR",
    "h0_clutter": "H0_CLUTTER_AP",
    "h0_precip": "H0_PRECIP",
}
DEFAULT_CASE_CLASSES = ("H0_CLEAR", "H0_CLUTTER_AP", "H0_PRECIP")


def _parse_csv(value: str | None, *, default: Sequence[str] = ()) -> tuple[str, ...]:
    if value is None or not str(value).strip():
        return tuple(default)
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


def _load_manifest_rows(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        if path.suffix == ".csv":
            frame = pd.read_csv(path)
            rows = frame.to_dict(orient="records")
        elif path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload.get("cases", payload if isinstance(payload, list) else [])
        for row in rows:
            case_id = str(row.get("case_id", "")).strip()
            if case_id:
                out.setdefault(case_id, {}).update(dict(row))
    return out


def _infer_case_class(case_id: str, row: Mapping[str, Any] | None = None) -> str | None:
    if row is not None and row.get("case_class"):
        return str(row["case_class"])
    lowered = str(case_id).lower()
    for prefix, case_class in CASE_CLASS_PREFIXES.items():
        if lowered.startswith(prefix):
            return case_class
    return None


def _infer_radar_id(case_id: str, row: Mapping[str, Any] | None, files: Sequence[Path]) -> str:
    if row is not None and row.get("radar_id"):
        return str(row["radar_id"]).upper()
    for path in files:
        match = re.match(r"([A-Z]{4})\\d{8}_", path.name.upper())
        if match:
            return match.group(1)
    parts = str(case_id).split("_")
    for part in parts:
        if len(part) == 4 and part.upper().startswith("K"):
            return part.upper()
    return "UNKNOWN"


def _usable_files(raw_case_dir: Path, *, radar_id: str | None, min_file_size_bytes: int) -> list[Path]:
    radar_prefix = "" if radar_id is None or radar_id == "UNKNOWN" else str(radar_id).upper()
    files: list[Path] = []
    for path in sorted(raw_case_dir.iterdir()):
        if not path.is_file():
            continue
        if path.name.endswith(".part") or path.name.endswith("_MDM"):
            continue
        if int(min_file_size_bytes) > 0 and path.stat().st_size < int(min_file_size_bytes):
            continue
        if radar_prefix and not path.name.upper().startswith(radar_prefix):
            continue
        files.append(path)
    return files


def _window_starts(num_files: int, *, window_size: int, stride: int, max_windows: int | None) -> list[int]:
    size = max(1, int(window_size))
    if int(num_files) < size:
        return []
    starts = list(range(0, int(num_files) - size + 1, max(1, int(stride))))
    if max_windows is not None and len(starts) > int(max_windows):
        if int(max_windows) <= 1:
            return [starts[0]]
        indices = [round(idx) for idx in pd.Series(range(len(starts))).quantile(
            [idx / (int(max_windows) - 1) for idx in range(int(max_windows))]
        ).tolist()]
        starts = [starts[int(idx)] for idx in indices]
        starts = list(dict.fromkeys(starts))
    return starts


def _hash_fraction(text: str, *, seed: int) -> float:
    digest = hashlib.sha256(f"{int(seed)}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def _assign_split(
    *,
    window_case_id: str,
    source_split: str,
    split_policy: str,
    train_fraction: float,
    seed: int,
) -> str:
    if split_policy == "all_train":
        return "train"
    if split_policy == "preserve":
        return source_split if source_split in {"train", "validation", "test"} else "train"
    if split_policy == "hash_window":
        return "train" if _hash_fraction(window_case_id, seed=seed) < float(train_fraction) else "validation"
    raise ValueError(f"unknown split policy: {split_policy}")


def _jsonable_record(record: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, Path):
            out[str(key)] = str(value)
        elif isinstance(value, tuple):
            out[str(key)] = list(value)
        elif isinstance(value, list):
            out[str(key)] = [str(item) if isinstance(item, Path) else item for item in value]
        elif pd.isna(value):
            out[str(key)] = None
        else:
            out[str(key)] = value
    return out


def build_background_windows(
    *,
    raw_root: Path,
    manifest_rows: Mapping[str, Mapping[str, Any]],
    include_case_classes: Sequence[str] = DEFAULT_CASE_CLASSES,
    exclude_source_splits: Sequence[str] = ("test",),
    exclude_case_ids: Sequence[str] = (),
    window_size: int = 6,
    stride: int = 1,
    max_windows_per_source: int | None = 12,
    split_policy: str = "all_train",
    train_fraction: float = 0.75,
    seed: int = 20260427,
    min_file_size_bytes: int = 4096,
    allow_short_windows: bool = False,
    min_short_window_files: int = 1,
) -> list[dict[str, Any]]:
    include_classes = {str(value) for value in include_case_classes}
    excluded_splits = {str(value) for value in exclude_source_splits}
    excluded_cases = {str(value) for value in exclude_case_ids}
    rows: list[dict[str, Any]] = []
    for raw_case_dir in sorted(path for path in raw_root.iterdir() if path.is_dir()):
        source_case_id = raw_case_dir.name
        if source_case_id in excluded_cases:
            continue
        source_row = manifest_rows.get(source_case_id, {})
        case_class = _infer_case_class(source_case_id, source_row)
        if case_class not in include_classes:
            continue
        source_split = str(source_row.get("split", "unknown"))
        if source_split in excluded_splits:
            continue
        radar_id = _infer_radar_id(source_case_id, source_row, ())
        files = _usable_files(raw_case_dir, radar_id=radar_id, min_file_size_bytes=min_file_size_bytes)
        if radar_id == "UNKNOWN":
            radar_id = _infer_radar_id(source_case_id, source_row, files)
            files = _usable_files(raw_case_dir, radar_id=radar_id, min_file_size_bytes=min_file_size_bytes)
        starts = _window_starts(
            len(files),
            window_size=max(1, int(window_size)),
            stride=max(1, int(stride)),
            max_windows=max_windows_per_source,
        )
        if not starts and bool(allow_short_windows) and len(files) >= max(1, int(min_short_window_files)):
            starts = [0]
        for window_index, start in enumerate(starts):
            selected = files[int(start) : int(start) + int(window_size)]
            window_case_id = f"{source_case_id}_bgw{window_index:03d}"
            split = _assign_split(
                window_case_id=window_case_id,
                source_split=source_split,
                split_policy=split_policy,
                train_fraction=float(train_fraction),
                seed=int(seed),
            )
            rows.append(
                {
                    "case_id": window_case_id,
                    "benchmark_version": str(source_row.get("benchmark_version", "0.1.0")),
                    "radar_id": radar_id,
                    "split": split,
                    "source_split": source_split,
                    "source_case_id": source_case_id,
                    "derived_from_case_id": source_case_id,
                    "case_class": case_class,
                    "top_level_label": "H0",
                    "label_policy": str(source_row.get("label_policy", "calibration_only")),
                    "label_confidence": float(source_row.get("label_confidence", 0.65) or 0.65),
                    "expected_signal_type": str(source_row.get("expected_signal_type", "background_h0")),
                    "stressor_type": "none",
                    "stressor_parameters": {},
                    "truth_source": str(source_row.get("truth_source", "known_negative_protocol")),
                    "local_paths": [str(path) for path in selected],
                    "source_window_start_file_index": int(start),
                    "source_window_file_count": int(len(selected)),
                    "source_window_is_short": bool(len(selected) < int(window_size)),
                    "source_window_index": int(window_index),
                    "notes": f"Background-mining H0 window from {source_case_id}; source_split={source_split}.",
                }
            )
    return rows


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable_record(row), sort_keys=True) + "\n")


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(_jsonable_record(row))


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"num_windows": int(len(rows))}
    for key in ("split", "case_class", "source_split", "radar_id"):
        counts: dict[str, int] = {}
        for row in rows:
            value = str(row.get(key, ""))
            counts[value] = counts.get(value, 0) + 1
        summary[f"{key}_counts"] = counts
    summary["num_source_cases"] = len({str(row.get("source_case_id")) for row in rows})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an RVFM background-mining manifest from local H0 raw case windows.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/aerotrack/raw"))
    parser.add_argument("--source-manifest", action="append", type=Path, default=[])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--include-case-classes", default=",".join(DEFAULT_CASE_CLASSES))
    parser.add_argument("--exclude-source-splits", default="test")
    parser.add_argument("--exclude-case-ids", default="")
    parser.add_argument("--window-size", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-windows-per-source", type=int, default=12)
    parser.add_argument("--split-policy", choices=("all_train", "preserve", "hash_window"), default="all_train")
    parser.add_argument("--train-fraction", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=20260427)
    parser.add_argument("--min-file-size-bytes", type=int, default=4096)
    parser.add_argument(
        "--allow-short-windows",
        action="store_true",
        help="Emit one short window for sources with fewer files than --window-size; use with shard repeat_last padding.",
    )
    parser.add_argument("--min-short-window-files", type=int, default=1)
    args = parser.parse_args()

    manifest_rows = _load_manifest_rows(args.source_manifest)
    max_windows = None if int(args.max_windows_per_source) <= 0 else int(args.max_windows_per_source)
    rows = build_background_windows(
        raw_root=args.raw_root,
        manifest_rows=manifest_rows,
        include_case_classes=_parse_csv(args.include_case_classes, default=DEFAULT_CASE_CLASSES),
        exclude_source_splits=_parse_csv(args.exclude_source_splits),
        exclude_case_ids=_parse_csv(args.exclude_case_ids),
        window_size=max(1, int(args.window_size)),
        stride=max(1, int(args.stride)),
        max_windows_per_source=max_windows,
        split_policy=str(args.split_policy),
        train_fraction=float(args.train_fraction),
        seed=int(args.seed),
        min_file_size_bytes=max(0, int(args.min_file_size_bytes)),
        allow_short_windows=bool(args.allow_short_windows),
        min_short_window_files=max(1, int(args.min_short_window_files)),
    )
    write_jsonl(rows, args.out_jsonl)
    if args.out_csv is not None:
        write_csv(rows, args.out_csv)
    print(json.dumps({"out_jsonl": str(args.out_jsonl), "out_csv": str(args.out_csv) if args.out_csv else None, **summarize(rows)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
