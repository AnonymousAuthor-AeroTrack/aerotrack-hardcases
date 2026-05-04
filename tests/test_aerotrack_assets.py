from __future__ import annotations

from pathlib import Path

import pytest

from src.aerotrack import DownloadAsset, build_download_plan, fetch_download_plan, parse_s3_objects


def test_parse_s3_objects_includes_size_and_url() -> None:
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <Contents>
        <Key>CONUS/PrecipRate_00.00/20230512/MRMS_PrecipRate_00.00_20230512-030000.grib2.gz</Key>
        <LastModified>2023-05-12T03:01:00.000Z</LastModified>
        <Size>123</Size>
      </Contents>
    </ListBucketResult>"""

    objects, truncated, token = parse_s3_objects(xml, bucket="noaa-mrms-pds")

    assert truncated is False
    assert token is None
    assert len(objects) == 1
    assert objects[0].size_bytes == 123
    assert objects[0].url.startswith("https://noaa-mrms-pds.s3.amazonaws.com/")


def test_download_plan_rejects_unknown_required_size(tmp_path: Path) -> None:
    asset = DownloadAsset(
        asset_id="required_unknown",
        provider="test",
        role="raw",
        source_url="https://example.test/file",
        local_path=str(tmp_path / "file"),
        size_bytes=None,
        required=True,
    )

    plan = build_download_plan([asset], data_root=tmp_path, allow_unknown_size=False)

    assert plan["ok_to_download"] is False
    assert "required_assets_have_unknown_size" in plan["failures"]
    assert plan["unknown_required_asset_ids"] == ["required_unknown"]


def test_download_plan_skips_existing_bytes_and_fetch_dry_run(tmp_path: Path) -> None:
    local = tmp_path / "file"
    local.write_bytes(b"already here")
    asset = DownloadAsset(
        asset_id="existing",
        provider="test",
        role="raw",
        source_url="https://example.test/file",
        local_path=str(local),
        size_bytes=10,
        required=True,
    )

    plan = build_download_plan([asset], data_root=tmp_path)
    results = fetch_download_plan(plan, dry_run=True)

    assert plan["ok_to_download"] is True
    assert plan["estimated_new_bytes"] == 0
    assert results["num_assets"] == 1
    assert results["rows"][0]["status"] == "dry_run"


def test_fetch_rechecks_storage_before_download(tmp_path: Path) -> None:
    asset = DownloadAsset(
        asset_id="would_download",
        provider="test",
        role="raw",
        source_url="https://example.test/file",
        local_path=str(tmp_path / "file"),
        size_bytes=1,
        required=True,
    )
    plan = build_download_plan([asset], data_root=tmp_path, allow_unknown_size=False)
    plan["ok_to_download"] = True
    plan["reserve_bytes"] = 10**18

    with pytest.raises(RuntimeError, match="no longer has enough verified space"):
        fetch_download_plan(plan, dry_run=False, require_ok_to_download=True)
