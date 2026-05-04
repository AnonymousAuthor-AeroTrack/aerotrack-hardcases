from __future__ import annotations

import json
from pathlib import Path

from scripts.rvfm_build_background_window_manifest import build_background_windows, write_jsonl


def _write_radar_file(path: Path) -> None:
    path.write_bytes(b"radar" * 2048)


def test_build_background_windows_excludes_test_sources_and_windows_h0(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    train_dir = raw_root / "h0_clear_ktlx_20240120_1800"
    test_dir = raw_root / "h0_clear_ktlx_20240122_1800"
    ignored_dir = raw_root / "h1_weak_ktlx_20240120_0300"
    train_dir.mkdir()
    test_dir.mkdir()
    ignored_dir.mkdir()
    for idx in range(8):
        _write_radar_file(train_dir / f"KTLX20240120_18{idx:02d}00_V06")
        _write_radar_file(test_dir / f"KTLX20240122_18{idx:02d}00_V06")
        _write_radar_file(ignored_dir / f"KTLX20240120_03{idx:02d}00_V06")

    manifest_rows = {
        "h0_clear_ktlx_20240120_1800": {
            "case_id": "h0_clear_ktlx_20240120_1800",
            "case_class": "H0_CLEAR",
            "radar_id": "KTLX",
            "split": "validation",
        },
        "h0_clear_ktlx_20240122_1800": {
            "case_id": "h0_clear_ktlx_20240122_1800",
            "case_class": "H0_CLEAR",
            "radar_id": "KTLX",
            "split": "test",
        },
    }

    rows = build_background_windows(
        raw_root=raw_root,
        manifest_rows=manifest_rows,
        window_size=3,
        stride=2,
        max_windows_per_source=2,
        split_policy="all_train",
        exclude_source_splits=("test",),
        min_file_size_bytes=0,
    )

    assert len(rows) == 2
    assert {row["source_case_id"] for row in rows} == {"h0_clear_ktlx_20240120_1800"}
    assert {row["case_class"] for row in rows} == {"H0_CLEAR"}
    assert {row["split"] for row in rows} == {"train"}
    assert all(len(row["local_paths"]) == 3 for row in rows)
    assert rows[0]["case_id"].endswith("_bgw000")


def test_write_background_jsonl_is_rvfm_build_shards_compatible(tmp_path: Path) -> None:
    out = tmp_path / "background.jsonl"
    rows = [
        {
            "case_id": "h0_clear_ktlx_bgw000",
            "radar_id": "KTLX",
            "case_class": "H0_CLEAR",
            "split": "train",
            "local_paths": ["raw0", "raw1"],
            "stressor_parameters": {},
        }
    ]

    write_jsonl(rows, out)
    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    assert loaded == rows


def test_build_background_windows_can_emit_short_sources_for_repeat_padding(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    short_dir = raw_root / "h0_clear_klot_20240120_1800"
    short_dir.mkdir()
    for idx in range(3):
        _write_radar_file(short_dir / f"KLOT20240120_18{idx:02d}00_V06")

    rows = build_background_windows(
        raw_root=raw_root,
        manifest_rows={
            "h0_clear_klot_20240120_1800": {
                "case_id": "h0_clear_klot_20240120_1800",
                "case_class": "H0_CLEAR",
                "radar_id": "KLOT",
                "split": "validation",
            }
        },
        window_size=6,
        stride=1,
        max_windows_per_source=12,
        split_policy="all_train",
        exclude_source_splits=("test",),
        min_file_size_bytes=0,
        allow_short_windows=True,
        min_short_window_files=3,
    )

    assert len(rows) == 1
    assert rows[0]["case_id"] == "h0_clear_klot_20240120_1800_bgw000"
    assert rows[0]["source_window_file_count"] == 3
    assert rows[0]["source_window_is_short"] is True
