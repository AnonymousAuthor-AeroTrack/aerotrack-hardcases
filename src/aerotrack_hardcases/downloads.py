from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    from aerotrack import AeroTrackCase, build_download_plan, fetch_download_plan, load_download_plan, write_download_plan, write_fetch_results
    from aerotrack.source_assets import DEFAULT_MRMS_PRODUCTS, assets_for_cases
except ImportError:  # pragma: no cover - repo-root fallback
    from src.aerotrack import AeroTrackCase, build_download_plan, fetch_download_plan, load_download_plan, write_download_plan, write_fetch_results
    from src.aerotrack.source_assets import DEFAULT_MRMS_PRODUCTS, assets_for_cases

from .manifest import HardCase, validate_manifest, write_manifest_csv, write_manifest_jsonl


def case_to_aerotrack(case: HardCase) -> AeroTrackCase:
    return AeroTrackCase(
        case_id=case.case_id,
        site_id=case.radar_id,
        start_utc=case.start_time_utc,
        end_utc=case.end_time_utc,
        category=case.case_class,
        source_uris=case.source_files,
        local_paths=case.local_paths,
        label_policy=case.label_policy or "unlabeled",
        notes=case.notes,
    )


def source_cases_for_download(cases: Iterable[HardCase], *, source_only: bool = True) -> list[HardCase]:
    rows = list(cases)
    if not source_only:
        return rows
    return [
        case
        for case in rows
        if not (case.derived_from_case_id and case.stressor_type in {"injection", "dropout", "attenuation", "sector_mask", "range_degradation", "mixed_weather_mask", "velocity_perturbation", "reduced_cadence", "partial_occlusion"})
    ]


def plan_case_downloads(
    cases: Iterable[HardCase],
    *,
    data_root: str | Path,
    providers: Iterable[str] = ("nexrad", "mrms"),
    nexrad_max_files: int = 24,
    mrms_max_files_per_product: int = 2,
    mrms_products: Iterable[str] = DEFAULT_MRMS_PRODUCTS,
    reserve_gb: float = 25.0,
    max_download_gb: float = 250.0,
    allow_unknown_size: bool = False,
    resolve_http_sizes: bool = False,
    timeout_s: float = 30.0,
    source_only: bool = True,
) -> dict[str, Any]:
    selected = source_cases_for_download(cases, source_only=source_only)
    assets = assets_for_cases(
        [case_to_aerotrack(case) for case in selected],
        data_root=data_root,
        providers=providers,
        nexrad_max_files=nexrad_max_files,
        mrms_max_files_per_product=mrms_max_files_per_product,
        mrms_products=mrms_products,
        timeout_s=timeout_s,
    )
    plan = build_download_plan(
        assets,
        data_root=data_root,
        reserve_bytes=int(float(reserve_gb) * 1024**3),
        max_download_bytes=int(float(max_download_gb) * 1024**3),
        allow_unknown_size=allow_unknown_size,
        resolve_http_sizes=resolve_http_sizes,
        timeout_s=timeout_s,
    )
    plan["providers"] = list(providers)
    plan["source_only"] = bool(source_only)
    plan["download_case_ids"] = [case.case_id for case in selected]
    return plan


def write_case_download_plan(plan: Mapping[str, Any], path: str | Path) -> Path:
    return write_download_plan(plan, path)


def fetch_case_download_plan(
    plan_path: str | Path,
    *,
    out_results: str | Path,
    dry_run: bool = False,
    skip_existing: bool = True,
    timeout_s: float = 120.0,
    require_ok_to_download: bool = True,
) -> dict[str, Any]:
    plan = load_download_plan(plan_path)
    results = fetch_download_plan(
        plan,
        dry_run=dry_run,
        skip_existing=skip_existing,
        timeout_s=timeout_s,
        require_ok_to_download=require_ok_to_download,
    )
    write_fetch_results(results, out_results)
    return results


def attach_downloaded_paths(cases: Iterable[HardCase], plan: Mapping[str, Any]) -> list[HardCase]:
    by_case: dict[str, dict[str, list[str]]] = {}
    for row in plan.get("assets", ()):
        if str(row.get("provider")) != "nexrad":
            continue
        case_id = str(row.get("case_id"))
        by_case.setdefault(case_id, {"source_files": [], "local_paths": []})
        by_case[case_id]["source_files"].append(str(row["source_url"]))
        by_case[case_id]["local_paths"].append(str(row["local_path"]))

    case_map: dict[str, HardCase] = {}
    updated: list[HardCase] = []
    for case in cases:
        paths = by_case.get(case.case_id)
        if paths:
            new_case = replace(
                case,
                source_files=tuple(paths["source_files"]),
                local_paths=tuple(paths["local_paths"]),
                volume_count_expected=len(paths["local_paths"]),
            )
        elif case.derived_from_case_id and case.derived_from_case_id in case_map:
            source = case_map[case.derived_from_case_id]
            new_case = replace(
                case,
                source_files=source.source_files,
                local_paths=source.local_paths,
                volume_count_expected=source.volume_count_expected,
            )
        else:
            new_case = case
        case_map[new_case.case_id] = new_case
        updated.append(new_case)
    validate_manifest(updated)
    return updated


def write_attached_manifest(cases: Iterable[HardCase], *, out_jsonl: str | Path, out_csv: str | Path | None = None) -> None:
    rows = list(cases)
    write_manifest_jsonl(rows, out_jsonl)
    if out_csv is not None:
        write_manifest_csv(rows, out_csv)
