from __future__ import annotations

import datetime as dt
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schemas import AeroTrackCase


DEFAULT_NEXRAD_BUCKET = "unidata-nexrad-level2"
_NEXRAD_KEY_RE = re.compile(r"/?([A-Z0-9]{4})(\d{8})_(\d{6})(?:_V\d+)?(?:\.gz)?$")


@dataclass(frozen=True)
class S3ListResult:
    keys: tuple[str, ...]
    is_truncated: bool
    next_token: str | None = None


def parse_utc(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def date_prefix(site_id: str, when_utc: dt.datetime) -> str:
    when_utc = when_utc.astimezone(dt.timezone.utc)
    return f"{when_utc:%Y/%m/%d}/{site_id.upper()}/"


def s3_uri_to_bucket_key(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3":
        raise ValueError(f"expected s3:// URI, got {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def key_to_https_url(key: str, *, bucket: str = DEFAULT_NEXRAD_BUCKET) -> str:
    return f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key, safe='/._-')}"


def list_url(
    *,
    bucket: str,
    prefix: str,
    max_keys: int = 1000,
    continuation_token: str | None = None,
) -> str:
    params = {
        "list-type": "2",
        "prefix": prefix,
        "max-keys": str(int(max(1, max_keys))),
    }
    if continuation_token:
        params["continuation-token"] = continuation_token
    return f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(params)}"


def parse_s3_list_objects(xml_bytes: bytes) -> S3ListResult:
    root = ET.fromstring(xml_bytes)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"
    keys: list[str] = []
    for elem in root.findall(f".//{ns}Contents/{ns}Key"):
        if elem.text:
            keys.append(elem.text)
    trunc_text = root.findtext(f"{ns}IsTruncated", default="false")
    token = root.findtext(f"{ns}NextContinuationToken", default=None)
    return S3ListResult(
        keys=tuple(keys),
        is_truncated=str(trunc_text).strip().lower() == "true",
        next_token=token,
    )


def list_nexrad_keys(
    *,
    site_id: str,
    date: dt.datetime,
    bucket: str = DEFAULT_NEXRAD_BUCKET,
    max_keys: int = 1000,
    timeout_s: float = 30.0,
) -> tuple[str, ...]:
    prefix = date_prefix(site_id, date)
    keys: list[str] = []
    token: str | None = None
    while True:
        url = list_url(bucket=bucket, prefix=prefix, max_keys=max_keys, continuation_token=token)
        with urllib.request.urlopen(url, timeout=float(timeout_s)) as response:  # noqa: S310 - public NOAA bucket
            result = parse_s3_list_objects(response.read())
        keys.extend(result.keys)
        if not result.is_truncated or not result.next_token:
            break
        token = result.next_token
    return tuple(keys)


def nexrad_key_time_utc(key: str) -> dt.datetime | None:
    match = _NEXRAD_KEY_RE.search(key)
    if not match:
        return None
    _, ymd, hms = match.groups()
    return dt.datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)


def select_keys_for_window(
    keys: Iterable[str],
    *,
    start_utc: dt.datetime | None,
    end_utc: dt.datetime | None,
    max_files: int,
) -> tuple[str, ...]:
    rows: list[tuple[dt.datetime, str]] = []
    for key in keys:
        key_time = nexrad_key_time_utc(key)
        if key_time is None:
            continue
        if start_utc is not None and key_time < start_utc:
            continue
        if end_utc is not None and key_time > end_utc:
            continue
        rows.append((key_time, key))
    rows.sort(key=lambda row: row[0])
    return tuple(key for _, key in rows[: int(max(1, max_files))])


def candidate_source_prefix(case: AeroTrackCase, *, bucket: str = DEFAULT_NEXRAD_BUCKET) -> tuple[str, str]:
    for uri in case.source_uris:
        if uri.startswith("s3://"):
            return s3_uri_to_bucket_key(uri)
    start = parse_utc(case.start_utc)
    if start is None:
        raise ValueError("case start_utc is required when no s3:// source prefix is provided")
    return bucket, date_prefix(case.site_id, start)


def download_file(url: str, dest: Path, *, timeout_s: float = 120.0, skip_existing: bool = True) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=float(timeout_s)) as response:  # noqa: S310 - public data URL
        with tmp.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    tmp.replace(dest)
    return dest


def materialize_case_sources(
    case: AeroTrackCase,
    *,
    out_dir: str | Path = "data/aerotrack/raw",
    bucket: str = DEFAULT_NEXRAD_BUCKET,
    max_files: int = 2,
    dry_run: bool = False,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    source_bucket, prefix = candidate_source_prefix(case, bucket=bucket)
    start = parse_utc(case.start_utc)
    end = parse_utc(case.end_utc)
    keys = list_nexrad_keys(site_id=case.site_id, date=start or dt.datetime.now(dt.timezone.utc), bucket=source_bucket)
    selected = select_keys_for_window(keys, start_utc=start, end_utc=end, max_files=max_files)
    out_root = Path(out_dir) / case.case_id
    local_paths: list[str] = []
    urls: list[str] = []
    for key in selected:
        url = key_to_https_url(key, bucket=source_bucket)
        urls.append(url)
        dest = out_root / Path(key).name
        if not dry_run:
            download_file(url, dest, timeout_s=timeout_s)
        local_paths.append(str(dest))
    return {
        "case": case.as_dict(),
        "bucket": source_bucket,
        "prefix": prefix,
        "selected_keys": list(selected),
        "source_urls": urls,
        "local_paths": local_paths,
        "dry_run": bool(dry_run),
    }


def write_materialized_manifest(rows: list[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_id": "aerotrack_materialized_local",
        "cases": [
            {
                **dict(row["case"]),
                "source_uris": list(row.get("source_urls", [])),
                "local_paths": list(row.get("local_paths", [])),
            }
            for row in rows
        ],
        "fetch_rows": [dict(row) for row in rows],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
