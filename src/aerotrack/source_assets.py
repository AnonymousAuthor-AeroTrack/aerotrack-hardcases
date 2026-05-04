from __future__ import annotations

import datetime as dt
import re
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, Mapping

from .assets import DownloadAsset, S3ObjectInfo, list_s3_objects
from .fetch import DEFAULT_NEXRAD_BUCKET, key_to_https_url, parse_utc
from .schemas import AeroTrackCase


MRMS_BUCKET = "noaa-mrms-pds"
HRRR_BUCKET = "noaa-hrrr-bdp-pds"
GFS_BUCKET = "noaa-gfs-bdp-pds"
DEFAULT_MRMS_PRODUCTS = (
    "PrecipRate_00.00",
    "MergedReflectivityQCComposite_00.50",
    "RadarQualityIndex_00.00",
    "ReflectivityAtLowestAltitude_00.50",
)

_NEXRAD_TIME_RE = re.compile(r"([A-Z0-9]{4})(\d{8})_(\d{6})")
_MRMS_TIME_RE = re.compile(r"_(\d{8})-(\d{6})\.grib2")


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _asset_id(provider: str, case_id: str, role: str, source: str) -> str:
    return f"{provider}:{case_id}:{role}:{_safe_id(Path(urllib.parse.urlparse(source).path).name or source)}"


def _object_time_utc(obj: S3ObjectInfo, pattern: re.Pattern[str]) -> dt.datetime | None:
    match = pattern.search(obj.key)
    if not match:
        return None
    ymd, hms = match.groups()[-2:]
    return dt.datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)


def _select_objects_for_window(
    objects: Iterable[S3ObjectInfo],
    *,
    start_utc: dt.datetime | None,
    end_utc: dt.datetime | None,
    pattern: re.Pattern[str],
    max_files: int,
) -> tuple[S3ObjectInfo, ...]:
    rows: list[tuple[dt.datetime, S3ObjectInfo]] = []
    for obj in objects:
        when = _object_time_utc(obj, pattern)
        if when is None:
            continue
        if start_utc is not None and when < start_utc:
            continue
        if end_utc is not None and when > end_utc:
            continue
        rows.append((when, obj))
    rows.sort(key=lambda row: row[0])
    return tuple(obj for _, obj in rows[: int(max(1, max_files))])


def _case_times(case: AeroTrackCase | Mapping[str, Any]) -> tuple[dt.datetime | None, dt.datetime | None]:
    start = parse_utc(case.start_utc if isinstance(case, AeroTrackCase) else case.get("start_utc"))
    end = parse_utc(case.end_utc if isinstance(case, AeroTrackCase) else case.get("end_utc"))
    return start, end


def _case_id_site(case: AeroTrackCase | Mapping[str, Any]) -> tuple[str, str]:
    if isinstance(case, AeroTrackCase):
        return case.case_id, case.site_id
    return str(case["case_id"]), str(case.get("site_id", case.get("radar_id", "UNKNOWN")))


def nexrad_assets_for_case(
    case: AeroTrackCase | Mapping[str, Any],
    *,
    data_root: str | Path = "data/aerotrack",
    bucket: str = DEFAULT_NEXRAD_BUCKET,
    max_files: int = 24,
    timeout_s: float = 30.0,
) -> tuple[DownloadAsset, ...]:
    case_id, site_id = _case_id_site(case)
    start, end = _case_times(case)
    if start is None:
        return ()
    prefix = f"{start:%Y/%m/%d}/{site_id.upper()}/"
    objects = list_s3_objects(bucket=bucket, prefix=prefix, timeout_s=timeout_s)
    selected = _select_objects_for_window(
        objects,
        start_utc=start,
        end_utc=end,
        pattern=_NEXRAD_TIME_RE,
        max_files=max_files,
    )
    assets: list[DownloadAsset] = []
    for obj in selected:
        url = obj.url
        local = Path(data_root) / "raw" / case_id / Path(obj.key).name
        assets.append(
            DownloadAsset(
                asset_id=_asset_id("nexrad", case_id, "level2", url),
                provider="nexrad",
                role="level2",
                case_id=case_id,
                source_url=url,
                local_path=str(local),
                size_bytes=obj.size_bytes,
                required=True,
                metadata={"bucket": obj.bucket, "key": obj.key, "site_id": site_id},
            )
        )
    return tuple(assets)


def mrms_assets_for_case(
    case: AeroTrackCase | Mapping[str, Any],
    *,
    data_root: str | Path = "data/aerotrack",
    bucket: str = MRMS_BUCKET,
    products: Iterable[str] = DEFAULT_MRMS_PRODUCTS,
    max_files_per_product: int = 2,
    timeout_s: float = 30.0,
) -> tuple[DownloadAsset, ...]:
    case_id, _ = _case_id_site(case)
    start, end = _case_times(case)
    if start is None:
        return ()
    assets: list[DownloadAsset] = []
    for product in products:
        prefix = f"CONUS/{product}/{start:%Y%m%d}/"
        objects = list_s3_objects(bucket=bucket, prefix=prefix, timeout_s=timeout_s)
        selected = _select_objects_for_window(
            objects,
            start_utc=start,
            end_utc=end,
            pattern=_MRMS_TIME_RE,
            max_files=max_files_per_product,
        )
        for obj in selected:
            url = obj.url
            local = Path(data_root) / "external" / "mrms" / case_id / product / Path(obj.key).name
            assets.append(
                DownloadAsset(
                    asset_id=_asset_id("mrms", case_id, product, url),
                    provider="mrms",
                    role=product,
                    case_id=case_id,
                    source_url=url,
                    local_path=str(local),
                    size_bytes=obj.size_bytes,
                    required=False,
                    metadata={"bucket": obj.bucket, "key": obj.key, "product": product},
                )
            )
    return tuple(assets)


def _floor_cycle(when: dt.datetime, hours: int = 1) -> dt.datetime:
    when = when.astimezone(dt.timezone.utc)
    hour = when.hour - (when.hour % int(max(1, hours)))
    return when.replace(hour=hour, minute=0, second=0, microsecond=0)


def hrrr_assets_for_case(
    case: AeroTrackCase | Mapping[str, Any],
    *,
    data_root: str | Path = "data/aerotrack",
    bucket: str = HRRR_BUCKET,
    include_index: bool = True,
) -> tuple[DownloadAsset, ...]:
    case_id, _ = _case_id_site(case)
    start, _ = _case_times(case)
    if start is None:
        return ()
    cycle = _floor_cycle(start)
    key = f"hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.wrfsfcf00.grib2"
    keys = (key, f"{key}.idx") if include_index else (key,)
    return tuple(
        DownloadAsset(
            asset_id=_asset_id("hrrr", case_id, "wind_context", key_name),
            provider="hrrr",
            role="wind_context",
            case_id=case_id,
            source_url=key_to_https_url(key_name, bucket=bucket),
            local_path=str(Path(data_root) / "external" / "hrrr" / case_id / Path(key_name).name),
            size_bytes=None,
            required=False,
            metadata={"bucket": bucket, "key": key_name, "cycle_utc": cycle.isoformat().replace("+00:00", "Z")},
        )
        for key_name in keys
    )


def gfs_assets_for_case(
    case: AeroTrackCase | Mapping[str, Any],
    *,
    data_root: str | Path = "data/aerotrack",
    bucket: str = GFS_BUCKET,
    include_index: bool = True,
) -> tuple[DownloadAsset, ...]:
    case_id, _ = _case_id_site(case)
    start, _ = _case_times(case)
    if start is None:
        return ()
    cycle = _floor_cycle(start, hours=6)
    key = f"gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p25.f000"
    keys = (key, f"{key}.idx") if include_index else (key,)
    return tuple(
        DownloadAsset(
            asset_id=_asset_id("gfs", case_id, "wind_context_fallback", key_name),
            provider="gfs",
            role="wind_context_fallback",
            case_id=case_id,
            source_url=key_to_https_url(key_name, bucket=bucket),
            local_path=str(Path(data_root) / "external" / "gfs" / case_id / Path(key_name).name),
            size_bytes=None,
            required=False,
            metadata={"bucket": bucket, "key": key_name, "cycle_utc": cycle.isoformat().replace("+00:00", "Z")},
        )
        for key_name in keys
    )


def configured_url_assets_for_case(
    case: AeroTrackCase | Mapping[str, Any],
    *,
    provider: str,
    role: str,
    urls: Iterable[str],
    data_root: str | Path = "data/aerotrack",
    required: bool = False,
) -> tuple[DownloadAsset, ...]:
    case_id, _ = _case_id_site(case)
    assets: list[DownloadAsset] = []
    for idx, url in enumerate(urls):
        name = Path(urllib.parse.urlparse(url).path).name or f"{provider}_{idx}.dat"
        local = Path(data_root) / "external" / provider / case_id / name
        assets.append(
            DownloadAsset(
                asset_id=_asset_id(provider, case_id, role, f"{idx}_{url}"),
                provider=provider,
                role=role,
                case_id=case_id,
                source_url=url,
                local_path=str(local),
                required=required,
                metadata={"configured_url_index": idx},
            )
        )
    return tuple(assets)


def assets_for_cases(
    cases: Iterable[AeroTrackCase | Mapping[str, Any]],
    *,
    data_root: str | Path = "data/aerotrack",
    providers: Iterable[str] = ("nexrad", "mrms", "hrrr", "gfs"),
    nexrad_max_files: int = 24,
    mrms_max_files_per_product: int = 2,
    mrms_products: Iterable[str] = DEFAULT_MRMS_PRODUCTS,
    timeout_s: float = 30.0,
) -> tuple[DownloadAsset, ...]:
    selected = {str(provider).lower() for provider in providers}
    rows: list[DownloadAsset] = []
    for case in cases:
        if "nexrad" in selected:
            rows.extend(
                nexrad_assets_for_case(case, data_root=data_root, max_files=nexrad_max_files, timeout_s=timeout_s)
            )
        if "mrms" in selected:
            rows.extend(
                mrms_assets_for_case(
                    case,
                    data_root=data_root,
                    products=mrms_products,
                    max_files_per_product=mrms_max_files_per_product,
                    timeout_s=timeout_s,
                )
            )
        if "hrrr" in selected:
            rows.extend(hrrr_assets_for_case(case, data_root=data_root))
        if "gfs" in selected:
            rows.extend(gfs_assets_for_case(case, data_root=data_root))

        if not isinstance(case, AeroTrackCase):
            context = dict(case.get("external_context", {}))
            for provider in ("birdcast", "aloft"):
                urls = context.get(f"{provider}_urls", ())
                if urls:
                    rows.extend(
                        configured_url_assets_for_case(
                            case,
                            provider=provider,
                            role="external_context",
                            urls=urls,
                            data_root=data_root,
                            required=False,
                        )
                    )
    return tuple(rows)
