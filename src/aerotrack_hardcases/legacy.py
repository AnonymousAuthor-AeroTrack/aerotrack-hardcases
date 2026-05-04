from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .manifest import HardCase, manifest_summary, validate_manifest, write_manifest_csv, write_manifest_jsonl


DERIVED_SUFFIXES = (
    "_inj_validation",
    "_inj_test",
    "_dropout",
    "_sector_mask",
    "_attenuation",
    "_range_degradation",
    "_mixed_weather_mask",
    "_velocity_perturbation",
    "_reduced_cadence",
    "_partial_occlusion",
)


def lineage_from_legacy_id(case_id: str) -> str:
    value = str(case_id)
    for suffix in DERIVED_SUFFIXES:
        if value.endswith(suffix):
            return value[: -len(suffix)]
    return value


def _duration_minutes(start: str, end: str) -> int:
    try:
        a = dt.datetime.fromisoformat(start.replace("Z", "+00:00"))
        b = dt.datetime.fromisoformat(end.replace("Z", "+00:00"))
    except Exception:
        return 0
    return int(round((b - a).total_seconds() / 60.0))


def _risk(value: Any) -> str:
    text = str(value or "unknown")
    return text if text in {"low", "medium", "high", "unknown", "case_dependent"} else "unknown"


def _converted_case_class(row: Mapping[str, Any]) -> str:
    case_class = str(row.get("case_class", "U_AMBIG"))
    stressor = str(row.get("stressor_type", "none"))
    if case_class == "H1_REAL_WEAK" and stressor not in {"none", "injection"}:
        return "H1_STRESSED_REAL"
    return case_class


def import_legacy_stress_rows(rows: Iterable[Mapping[str, Any]]) -> list[HardCase]:
    legacy = [dict(row) for row in rows]
    base_split: dict[str, str] = {}
    for row in legacy:
        lineage = lineage_from_legacy_id(str(row["case_id"]))
        if str(row.get("stressor_type", "none")) == "none":
            base_split[lineage] = str(row.get("split", "validation"))
    for row in legacy:
        lineage = lineage_from_legacy_id(str(row["case_id"]))
        base_split.setdefault(lineage, str(row.get("split", "validation")))

    cases: list[HardCase] = []
    for row in legacy:
        case_id = str(row["case_id"])
        lineage = lineage_from_legacy_id(case_id)
        case_class = _converted_case_class(row)
        split = base_split[lineage]
        stressor = str(row.get("stressor_type", "none"))
        cases.append(
            HardCase(
                case_id=case_id,
                radar_id=str(row.get("radar_id", "UNKNOWN")),
                start_time_utc=str(row.get("start_time_utc", "")),
                end_time_utc=str(row.get("end_time_utc", "")),
                duration_minutes=_duration_minutes(str(row.get("start_time_utc", "")), str(row.get("end_time_utc", ""))),
                split=split,
                source_case_id=lineage,
                derived_from_case_id=(None if lineage == case_id else lineage),
                case_class=case_class,
                label_policy=str(row.get("label_policy", "hard")),
                label_confidence=float(row.get("label_confidence", 0.5)),
                expected_signal_type=str(row.get("expected_signal_type", "unknown")),
                weather_risk=_risk(row.get("weather_risk")),
                insect_risk=_risk(row.get("insect_risk")),
                clutter_risk=_risk(row.get("clutter_risk")),
                beam_geometry_risk=_risk(row.get("beam_geometry_risk")),
                coverage_risk="unknown",
                source_files=tuple(str(v) for v in row.get("source_files", ())),
                local_paths=tuple(str(v) for v in row.get("local_paths", ())),
                external_context=dict(row.get("external_context", {})),
                valid_scoring_regions=tuple(dict(v) for v in row.get("valid_scoring_regions", ())),
                excluded_regions=tuple(dict(v) for v in row.get("excluded_regions", ())),
                stressor_type=stressor,
                stressor_parameters=dict(row.get("stressor_parameters", {})),
                truth_source=str(row.get("truth_source", "legacy_stress_manifest")),
                truth_files=dict(row.get("truth_files", {})),
                usable_for_calibration=bool(case_class.startswith("H0") and split == "train"),
                usable_for_detection_metrics=bool(row.get("usable_for_detection_metrics", True)),
                usable_for_density_metrics=bool(case_class == "H1_SYNTH_INJECTED"),
                usable_for_velocity_metrics=bool(case_class == "H1_SYNTH_INJECTED"),
                usable_for_calibration_metrics=bool(row.get("usable_for_calibration_metrics", True)),
                usable_for_no_harm_metrics=case_class == "H1_REAL_STRONG",
                review_status={"reviewed_by_human": False, "reviewer_ids": [], "agreement": "not_reviewed"},
                notes=str(row.get("notes", "")),
            )
        )
    return cases


def gap_report(cases: Iterable[HardCase], targets: Mapping[str, int]) -> dict[str, Any]:
    summary = manifest_summary(cases)
    counts = summary["counts_by_case_class"]
    gaps = {
        case_class: {"target": int(target), "actual": int(counts.get(case_class, 0)), "missing": max(0, int(target) - int(counts.get(case_class, 0)))}
        for case_class, target in targets.items()
    }
    missing_total_by_class = int(sum(row["missing"] for row in gaps.values()))
    surplus_by_case_class = {
        case_class: {"target": int(target), "actual": int(counts.get(case_class, 0)), "surplus": max(0, int(counts.get(case_class, 0)) - int(target))}
        for case_class, target in targets.items()
        if int(counts.get(case_class, 0)) > int(target)
    }
    return {
        "summary": summary,
        "target_total": int(sum(int(v) for v in targets.values())),
        "actual_total": int(summary["num_cases"]),
        "net_missing_total": max(0, int(sum(int(v) for v in targets.values())) - int(summary["num_cases"])),
        "missing_total_by_class": missing_total_by_class,
        "gaps_by_case_class": gaps,
        "surplus_by_case_class": surplus_by_case_class,
        "ready_to_freeze_full_v0": all(row["missing"] == 0 for row in gaps.values()),
    }


def import_legacy_stress_manifest(
    legacy_manifest: str | Path,
    *,
    out_jsonl: str | Path,
    out_csv: str | Path | None = None,
    out_gap_report: str | Path | None = None,
    targets: Mapping[str, int] | None = None,
) -> list[HardCase]:
    payload = json.loads(Path(legacy_manifest).read_text(encoding="utf-8"))
    rows = payload.get("cases", payload if isinstance(payload, list) else [])
    cases = import_legacy_stress_rows(rows)
    validate_manifest(cases)
    write_manifest_jsonl(cases, out_jsonl)
    if out_csv is not None:
        write_manifest_csv(cases, out_csv)
    if out_gap_report is not None:
        defaults = targets or {
            "H1_REAL_STRONG": 8,
            "H1_REAL_WEAK": 8,
            "H1_STRESSED_REAL": 8,
            "H1_SYNTH_INJECTED": 12,
            "MIXED_PRECIP_BIO": 6,
            "DAYTIME_INSECT": 6,
            "H0_CLEAR": 10,
            "H0_PRECIP": 6,
            "H0_CLUTTER_AP": 4,
            "U_AMBIG": 4,
        }
        Path(out_gap_report).parent.mkdir(parents=True, exist_ok=True)
        Path(out_gap_report).write_text(json.dumps(gap_report(cases, defaults), indent=2, sort_keys=True), encoding="utf-8")
    return cases
