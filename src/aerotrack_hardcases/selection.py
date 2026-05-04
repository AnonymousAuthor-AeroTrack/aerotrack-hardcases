from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .manifest import HardCase, default_label_policy, infer_top_level_label


def classify_season(date: dt.date) -> str:
    if date.month in {3, 4, 5}:
        return "spring_migration"
    if date.month in {8, 9, 10, 11}:
        return "fall_migration"
    if date.month in {5, 6, 7, 8, 9}:
        return "warm_season"
    if date.month in {12, 1, 2}:
        return "cold_season"
    return "shoulder"


def assign_preliminary_class(row: Mapping[str, Any]) -> str:
    season = str(row.get("season_class", "unknown"))
    tod = str(row.get("time_of_day_class", "unknown"))
    precip = float(row.get("mrms_precip_score", 0.0))
    bio = float(row.get("baseline_bio_score", 0.0))
    clutter = float(row.get("clutter_score", 0.0))
    insect = float(row.get("insect_risk_score", 0.0))

    if tod == "nocturnal" and season in {"spring_migration", "fall_migration"} and precip < 0.2:
        if bio > 0.8:
            return "H1_REAL_STRONG"
        if 0.3 <= bio <= 0.65:
            return "H1_REAL_WEAK"
    if tod == "nocturnal" and season in {"spring_migration", "fall_migration"} and precip >= 0.4 and bio >= 0.3:
        return "MIXED_PRECIP_BIO"
    if tod == "daytime" and season == "warm_season" and precip < 0.2 and bio >= 0.3 and insect >= 0.5:
        return "DAYTIME_INSECT"
    if precip >= 0.7 and bio < 0.3:
        return "H0_PRECIP"
    if clutter >= 0.7:
        return "H0_CLUTTER_AP"
    if precip < 0.2 and bio < 0.15 and clutter < 0.4:
        return "H0_CLEAR"
    return "U_AMBIG"


def stratified_sample(rows: Iterable[Mapping[str, Any]], target_counts: Mapping[str, int], *, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    data = [dict(row) for row in rows]
    for row in data:
        row.setdefault("prelim_class", assign_preliminary_class(row))
    selected: list[dict[str, Any]] = []
    for case_class, count in target_counts.items():
        bucket = [row for row in data if str(row.get("prelim_class")) == str(case_class)]
        if len(bucket) < int(count):
            raise ValueError(f"not enough candidates for {case_class}: {len(bucket)} < {count}")
        indices = rng.choice(len(bucket), size=int(count), replace=False)
        selected.extend(bucket[int(i)] for i in indices)
    return selected


def split_by_group(rows: Iterable[Mapping[str, Any]], split_counts: Mapping[str, int], *, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(int(seed))
    groups = sorted({str(row.get("group_id") or f"{row.get('radar_id')}_{str(row.get('start_time_utc', ''))[:10]}") for row in rows})
    rng.shuffle(groups)
    assignment: dict[str, str] = {}
    cursor = 0
    for split, count in split_counts.items():
        for group in groups[cursor : cursor + int(count)]:
            assignment[group] = str(split)
        cursor += int(count)
    for group in groups[cursor:]:
        assignment[group] = "validation"
    return assignment


def hardcases_from_candidates(
    rows: Iterable[Mapping[str, Any]],
    *,
    split_counts: Mapping[str, int] | None = None,
    seed: int = 20260424,
) -> list[HardCase]:
    data = [dict(row) for row in rows]
    groups = split_by_group(data, split_counts or {"train": 28, "validation": 18, "test": 26}, seed=seed)
    cases: list[HardCase] = []
    for idx, row in enumerate(data):
        case_class = str(row.get("prelim_class") or assign_preliminary_class(row))
        group_id = str(row.get("group_id") or f"{row.get('radar_id')}_{str(row.get('start_time_utc', ''))[:10]}")
        split = str(row.get("split") or groups.get(group_id, "validation"))
        case_id = str(
            row.get("case_id")
            or f"v0_{row.get('radar_id','KUNK')}_{str(row.get('start_time_utc','')).replace(':','').replace('-','')}_{case_class}_{idx:03d}"
        )
        cases.append(
            HardCase(
                case_id=case_id,
                radar_id=str(row["radar_id"]),
                radar_lat=float(row.get("radar_lat", 0.0)),
                radar_lon=float(row.get("radar_lon", 0.0)),
                radar_alt_m=float(row.get("radar_alt_m", 0.0)),
                start_time_utc=str(row["start_time_utc"]),
                end_time_utc=str(row["end_time_utc"]),
                duration_minutes=int(row.get("duration_minutes", 180)),
                local_timezone=str(row.get("local_timezone", "UTC")),
                local_sunset_time_utc=row.get("local_sunset_time_utc"),
                local_sunrise_time_utc=row.get("local_sunrise_time_utc"),
                season_class=str(row.get("season_class", "unknown")),
                time_of_day_class=str(row.get("time_of_day_class", "unknown")),
                split=split,
                source_case_id=case_id,
                case_class=case_class,
                top_level_label=infer_top_level_label(case_class),
                label_policy=default_label_policy(case_class),
                label_confidence=float(row.get("label_confidence", 0.65)),
                expected_signal_type=str(row.get("expected_signal_type", "unknown")),
                weather_risk=str(row.get("weather_risk", "unknown")),
                insect_risk=str(row.get("insect_risk", "unknown")),
                clutter_risk=str(row.get("clutter_risk", "unknown")),
                beam_geometry_risk=str(row.get("beam_geometry_risk", "case_dependent")),
                coverage_risk=str(row.get("coverage_risk", "unknown")),
                volume_count_expected=int(row.get("volume_count_expected", 0)),
                volume_count_available=int(row.get("volume_count_available", 0)),
                missing_volume_fraction=float(row.get("missing_volume_fraction", 0.0)),
                source_files=tuple(str(v) for v in row.get("source_files", ())),
                local_paths=tuple(str(v) for v in row.get("local_paths", ())),
                truth_source=str(row.get("truth_source", "candidate_protocol")),
                usable_for_calibration=bool(case_class.startswith("H0") and split == "train"),
                usable_for_no_harm_metrics=case_class == "H1_REAL_STRONG",
                review_status={"reviewed_by_human": False, "reviewer_ids": [], "agreement": "not_reviewed"},
                notes=str(row.get("notes", "")),
            )
        )
    return cases


def load_candidate_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_insufficiency_report(error: Exception, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"status": "insufficient_candidates", "error": str(error)}, indent=2), encoding="utf-8")
    return out
