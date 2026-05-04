from __future__ import annotations

import json
import shutil
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .fetch import download_file, key_to_https_url, list_url


GB = 1024**3


@dataclass(frozen=True)
class S3ObjectInfo:
    bucket: str
    key: str
    size_bytes: int | None = None
    last_modified: str | None = None

    @property
    def url(self) -> str:
        return key_to_https_url(self.key, bucket=self.bucket)

    def as_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "key": self.key,
            "size_bytes": self.size_bytes,
            "last_modified": self.last_modified,
            "url": self.url,
        }


@dataclass(frozen=True)
class DownloadAsset:
    asset_id: str
    provider: str
    role: str
    source_url: str
    local_path: str
    case_id: str | None = None
    size_bytes: int | None = None
    required: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "DownloadAsset":
        return cls(
            asset_id=str(row["asset_id"]),
            provider=str(row.get("provider", "unknown")),
            role=str(row.get("role", "unknown")),
            source_url=str(row["source_url"]),
            local_path=str(row["local_path"]),
            case_id=(None if row.get("case_id") is None else str(row.get("case_id"))),
            size_bytes=(None if row.get("size_bytes") is None else int(row["size_bytes"])),
            required=bool(row.get("required", True)),
            metadata=dict(row.get("metadata", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "provider": self.provider,
            "role": self.role,
            "case_id": self.case_id,
            "source_url": self.source_url,
            "local_path": self.local_path,
            "size_bytes": self.size_bytes,
            "required": self.required,
            "metadata": dict(self.metadata),
        }


def _xml_namespace(root: ET.Element) -> str:
    return root.tag.split("}", 1)[0] + "}" if root.tag.startswith("{") else ""


def parse_s3_objects(xml_bytes: bytes, *, bucket: str) -> tuple[tuple[S3ObjectInfo, ...], bool, str | None]:
    root = ET.fromstring(xml_bytes)
    ns = _xml_namespace(root)
    objects: list[S3ObjectInfo] = []
    for elem in root.findall(f".//{ns}Contents"):
        key = elem.findtext(f"{ns}Key")
        if not key:
            continue
        size_text = elem.findtext(f"{ns}Size")
        objects.append(
            S3ObjectInfo(
                bucket=bucket,
                key=key,
                size_bytes=(int(size_text) if size_text not in {None, ""} else None),
                last_modified=elem.findtext(f"{ns}LastModified"),
            )
        )
    truncated = root.findtext(f"{ns}IsTruncated", default="false").strip().lower() == "true"
    token = root.findtext(f"{ns}NextContinuationToken", default=None)
    return tuple(objects), truncated, token


def list_s3_objects(
    *,
    bucket: str,
    prefix: str,
    max_keys: int = 1000,
    limit: int | None = None,
    timeout_s: float = 30.0,
) -> tuple[S3ObjectInfo, ...]:
    rows: list[S3ObjectInfo] = []
    token: str | None = None
    while True:
        url = list_url(bucket=bucket, prefix=prefix, max_keys=max_keys, continuation_token=token)
        with urllib.request.urlopen(url, timeout=float(timeout_s)) as response:  # noqa: S310 - public bucket
            objects, truncated, token = parse_s3_objects(response.read(), bucket=bucket)
        rows.extend(objects)
        if limit is not None and len(rows) >= int(limit):
            rows = rows[: int(limit)]
            break
        if not truncated or not token:
            break
    return tuple(rows)


def content_length_for_url(url: str, *, timeout_s: float = 30.0) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:  # noqa: S310 - public URL
            value = response.headers.get("Content-Length")
            return int(value) if value not in {None, ""} else None
    except Exception:
        return None


def _existing_size(path: str | Path) -> int:
    p = Path(path)
    return int(p.stat().st_size) if p.exists() and p.is_file() else 0


def _dedupe_assets(assets: Iterable[DownloadAsset]) -> tuple[DownloadAsset, ...]:
    by_path: dict[str, DownloadAsset] = {}
    for asset in assets:
        key = str(asset.local_path)
        existing = by_path.get(key)
        if existing is None:
            by_path[key] = asset
            continue
        required = bool(existing.required or asset.required)
        size = existing.size_bytes if existing.size_bytes is not None else asset.size_bytes
        metadata = {**dict(existing.metadata), **dict(asset.metadata)}
        by_path[key] = DownloadAsset(
            asset_id=existing.asset_id,
            provider=existing.provider,
            role=existing.role,
            source_url=existing.source_url,
            local_path=existing.local_path,
            case_id=existing.case_id,
            size_bytes=size,
            required=required,
            metadata=metadata,
        )
    return tuple(by_path.values())


def build_download_plan(
    assets: Iterable[DownloadAsset],
    *,
    data_root: str | Path = "data/aerotrack",
    reserve_bytes: int = 25 * GB,
    max_download_bytes: int = 250 * GB,
    allow_unknown_size: bool = False,
    resolve_http_sizes: bool = False,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    planned = list(_dedupe_assets(assets))
    if resolve_http_sizes:
        resolved: list[DownloadAsset] = []
        for asset in planned:
            size = asset.size_bytes
            if size is None and urllib.parse.urlparse(asset.source_url).scheme in {"http", "https"}:
                size = content_length_for_url(asset.source_url, timeout_s=timeout_s)
            resolved.append(
                DownloadAsset(
                    asset_id=asset.asset_id,
                    provider=asset.provider,
                    role=asset.role,
                    source_url=asset.source_url,
                    local_path=asset.local_path,
                    case_id=asset.case_id,
                    size_bytes=size,
                    required=asset.required,
                    metadata=asset.metadata,
                )
            )
        planned = resolved

    rows = []
    unknown_required: list[str] = []
    new_bytes = 0
    existing_bytes = 0
    for asset in planned:
        existing = _existing_size(asset.local_path)
        existing_bytes += existing
        needed = existing <= 0
        if needed:
            if asset.size_bytes is None:
                if asset.required:
                    unknown_required.append(asset.asset_id)
            else:
                new_bytes += int(asset.size_bytes)
        rows.append(
            {
                **asset.as_dict(),
                "exists": bool(existing > 0),
                "existing_size_bytes": existing,
                "planned_new_bytes": (None if asset.size_bytes is None or not needed else int(asset.size_bytes)),
            }
        )

    usage = shutil.disk_usage(str(Path(data_root).resolve().parent if not Path(data_root).exists() else data_root))
    required_with_margin = int(new_bytes * 1.25)
    available_after_reserve = max(0, int(usage.free) - int(reserve_bytes))
    size_ok = required_with_margin <= int(max_download_bytes)
    storage_ok = required_with_margin <= available_after_reserve
    unknown_ok = bool(allow_unknown_size or not unknown_required)
    ok_to_download = bool(size_ok and storage_ok and unknown_ok)
    failures: list[str] = []
    if not size_ok:
        failures.append("estimated_new_bytes_exceeds_max_download_bytes")
    if not storage_ok:
        failures.append("insufficient_free_space_after_reserve")
    if not unknown_ok:
        failures.append("required_assets_have_unknown_size")

    return {
        "data_root": str(data_root),
        "num_assets": len(rows),
        "num_missing_assets": int(sum(1 for row in rows if not row["exists"])),
        "estimated_new_bytes": int(new_bytes),
        "estimated_existing_bytes": int(existing_bytes),
        "required_with_25pct_margin_bytes": required_with_margin,
        "reserve_bytes": int(reserve_bytes),
        "max_download_bytes": int(max_download_bytes),
        "free_bytes": int(usage.free),
        "available_after_reserve_bytes": int(available_after_reserve),
        "allow_unknown_size": bool(allow_unknown_size),
        "unknown_required_asset_ids": unknown_required,
        "ok_to_download": ok_to_download,
        "failures": failures,
        "assets": rows,
    }


def write_download_plan(plan: Mapping[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(plan), indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_download_plan(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch_download_plan(
    plan: Mapping[str, Any],
    *,
    dry_run: bool = False,
    skip_existing: bool = True,
    timeout_s: float = 120.0,
    require_ok_to_download: bool = True,
) -> dict[str, Any]:
    if require_ok_to_download and not bool(plan.get("ok_to_download")):
        raise RuntimeError(f"download plan is not safe to execute: {plan.get('failures', [])}")
    if require_ok_to_download and not dry_run:
        current = build_download_plan(
            (DownloadAsset.from_mapping(row) for row in plan.get("assets", ())),
            data_root=str(plan.get("data_root", "data/aerotrack")),
            reserve_bytes=int(plan.get("reserve_bytes", 25 * GB)),
            max_download_bytes=int(plan.get("max_download_bytes", 250 * GB)),
            allow_unknown_size=bool(plan.get("allow_unknown_size", False)),
            resolve_http_sizes=False,
            timeout_s=timeout_s,
        )
        if not current["ok_to_download"]:
            raise RuntimeError(f"download plan no longer has enough verified space: {current.get('failures', [])}")

    rows: list[dict[str, Any]] = []
    for raw in plan.get("assets", ()):
        asset = DownloadAsset.from_mapping(raw)
        dest = Path(asset.local_path)
        before = _existing_size(dest)
        status = "dry_run"
        error = None
        try:
            if dry_run:
                pass
            elif skip_existing and before > 0:
                status = "skipped_existing"
            else:
                download_file(asset.source_url, dest, timeout_s=timeout_s, skip_existing=skip_existing)
                status = "downloaded"
        except Exception as exc:  # pragma: no cover - network failure path
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
        after = _existing_size(dest)
        rows.append(
            {
                "asset_id": asset.asset_id,
                "provider": asset.provider,
                "role": asset.role,
                "case_id": asset.case_id,
                "source_url": asset.source_url,
                "local_path": asset.local_path,
                "status": status,
                "error": error,
                "bytes_before": before,
                "bytes_after": after,
            }
        )
    return {
        "dry_run": bool(dry_run),
        "num_assets": len(rows),
        "num_failed": sum(1 for row in rows if row["status"] == "failed"),
        "num_downloaded": sum(1 for row in rows if row["status"] == "downloaded"),
        "num_skipped_existing": sum(1 for row in rows if row["status"] == "skipped_existing"),
        "rows": rows,
    }


def write_fetch_results(results: Mapping[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(results), indent=2, sort_keys=True), encoding="utf-8")
    return out
