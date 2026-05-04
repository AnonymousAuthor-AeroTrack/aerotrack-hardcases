from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

BENCHMARK_NAME = "aerotrack_hardcases"
BENCHMARK_VERSION = "0.1.0"

CASE_CLASSES = {
    "H1_REAL_STRONG",
    "H1_REAL_WEAK",
    "H1_STRESSED_REAL",
    "H1_SYNTH_INJECTED",
    "MIXED_PRECIP_BIO",
    "DAYTIME_INSECT",
    "ROOST_EMERGENCE",
    "H0_CLEAR",
    "H0_PRECIP",
    "H0_CLUTTER_AP",
    "U_AMBIG",
}
TOP_LEVEL_LABELS = {"H1", "H0", "U", "MIXED"}
LABEL_POLICIES = {"hard", "soft", "masked", "ambiguous", "calibration_only"}
SPLITS = {"train", "validation", "test", "blind_test", "review"}
RISK_LEVELS = {"low", "medium", "high", "unknown", "case_dependent"}
STRESSOR_TYPES = {
    "none",
    "injection",
    "dropout",
    "attenuation",
    "range_degradation",
    "sector_mask",
    "mixed_weather_mask",
    "velocity_perturbation",
    "reduced_cadence",
    "partial_occlusion",
}


def infer_top_level_label(case_class: str) -> str:
    if case_class.startswith("H1") or case_class in {"DAYTIME_INSECT", "ROOST_EMERGENCE"}:
        return "H1"
    if case_class.startswith("H0"):
        return "H0"
    if case_class.startswith("MIXED"):
        return "MIXED"
    return "U"


def default_label_policy(case_class: str) -> str:
    if case_class == "U_AMBIG":
        return "ambiguous"
    if case_class.startswith("H0"):
        return "calibration_only"
    if case_class.startswith("MIXED"):
        return "masked"
    if case_class in {"H1_REAL_WEAK", "DAYTIME_INSECT"}:
        return "soft"
    return "hard"


@dataclass(frozen=True)
class HardCase:
    case_id: str
    radar_id: str
    start_time_utc: str
    end_time_utc: str
    split: str
    case_class: str
    benchmark_name: str = BENCHMARK_NAME
    benchmark_version: str = BENCHMARK_VERSION
    radar_lat: float = 0.0
    radar_lon: float = 0.0
    radar_alt_m: float = 0.0
    duration_minutes: int = 0
    local_timezone: str = "UTC"
    local_sunset_time_utc: str | None = None
    local_sunrise_time_utc: str | None = None
    season_class: str = "unknown"
    time_of_day_class: str = "unknown"
    source_case_id: str | None = None
    derived_from_case_id: str | None = None
    top_level_label: str | None = None
    label_policy: str | None = None
    label_confidence: float = 0.5
    expected_signal_type: str = "unknown"
    expected_taxon_level: str = "broad_class_only"
    species_claim_allowed: bool = False
    weather_risk: str = "unknown"
    insect_risk: str = "unknown"
    clutter_risk: str = "unknown"
    beam_geometry_risk: str = "unknown"
    coverage_risk: str = "unknown"
    vcp_modes_observed: tuple[str, ...] = ()
    volume_count_expected: int = 0
    volume_count_available: int = 0
    missing_volume_fraction: float = 0.0
    source_files: tuple[str, ...] = ()
    local_paths: tuple[str, ...] = ()
    external_context: Mapping[str, Any] = field(default_factory=dict)
    valid_scoring_regions: tuple[Mapping[str, Any], ...] = ()
    excluded_regions: tuple[Mapping[str, Any], ...] = ()
    stressor_type: str = "none"
    stressor_parameters: Mapping[str, Any] = field(default_factory=dict)
    stressor_random_seed: int | None = None
    truth_source: str = "unknown"
    truth_files: Mapping[str, Any] = field(default_factory=dict)
    usable_for_calibration: bool = False
    usable_for_detection_metrics: bool = True
    usable_for_density_metrics: bool = False
    usable_for_velocity_metrics: bool = False
    usable_for_calibration_metrics: bool = True
    usable_for_no_harm_metrics: bool = False
    usable_for_bird_insect_metrics: bool = False
    review_status: Mapping[str, Any] = field(default_factory=dict)
    exclusion_reason: str | None = None
    notes: str = ""

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "HardCase":
        case_class = str(row["case_class"])
        top = str(row.get("top_level_label") or infer_top_level_label(case_class))
        policy = str(row.get("label_policy") or default_label_policy(case_class))
        return cls(
            case_id=str(row["case_id"]),
            benchmark_name=str(row.get("benchmark_name", BENCHMARK_NAME)),
            benchmark_version=str(row.get("benchmark_version", BENCHMARK_VERSION)),
            radar_id=str(row["radar_id"]),
            radar_lat=float(row.get("radar_lat", 0.0)),
            radar_lon=float(row.get("radar_lon", 0.0)),
            radar_alt_m=float(row.get("radar_alt_m", 0.0)),
            start_time_utc=str(row["start_time_utc"]),
            end_time_utc=str(row["end_time_utc"]),
            duration_minutes=int(row.get("duration_minutes", 0)),
            local_timezone=str(row.get("local_timezone", "UTC")),
            local_sunset_time_utc=row.get("local_sunset_time_utc"),
            local_sunrise_time_utc=row.get("local_sunrise_time_utc"),
            season_class=str(row.get("season_class", "unknown")),
            time_of_day_class=str(row.get("time_of_day_class", "unknown")),
            split=str(row["split"]),
            source_case_id=None if row.get("source_case_id") is None else str(row.get("source_case_id")),
            derived_from_case_id=None if row.get("derived_from_case_id") is None else str(row.get("derived_from_case_id")),
            case_class=case_class,
            top_level_label=top,
            label_policy=policy,
            label_confidence=float(row.get("label_confidence", 0.5)),
            expected_signal_type=str(row.get("expected_signal_type", "unknown")),
            expected_taxon_level=str(row.get("expected_taxon_level", "broad_class_only")),
            species_claim_allowed=bool(row.get("species_claim_allowed", False)),
            weather_risk=str(row.get("weather_risk", "unknown")),
            insect_risk=str(row.get("insect_risk", "unknown")),
            clutter_risk=str(row.get("clutter_risk", "unknown")),
            beam_geometry_risk=str(row.get("beam_geometry_risk", "unknown")),
            coverage_risk=str(row.get("coverage_risk", "unknown")),
            vcp_modes_observed=tuple(str(v) for v in row.get("vcp_modes_observed", ())),
            volume_count_expected=int(row.get("volume_count_expected", 0)),
            volume_count_available=int(row.get("volume_count_available", 0)),
            missing_volume_fraction=float(row.get("missing_volume_fraction", 0.0)),
            source_files=tuple(str(v) for v in row.get("source_files", ())),
            local_paths=tuple(str(v) for v in row.get("local_paths", ())),
            external_context=dict(row.get("external_context", {})),
            valid_scoring_regions=tuple(dict(v) for v in row.get("valid_scoring_regions", ())),
            excluded_regions=tuple(dict(v) for v in row.get("excluded_regions", ())),
            stressor_type=str(row.get("stressor_type", "none")),
            stressor_parameters=dict(row.get("stressor_parameters", {})),
            stressor_random_seed=None if row.get("stressor_random_seed") is None else int(row.get("stressor_random_seed")),
            truth_source=str(row.get("truth_source", "unknown")),
            truth_files=dict(row.get("truth_files", {})),
            usable_for_calibration=bool(row.get("usable_for_calibration", False)),
            usable_for_detection_metrics=bool(row.get("usable_for_detection_metrics", True)),
            usable_for_density_metrics=bool(row.get("usable_for_density_metrics", False)),
            usable_for_velocity_metrics=bool(row.get("usable_for_velocity_metrics", False)),
            usable_for_calibration_metrics=bool(row.get("usable_for_calibration_metrics", True)),
            usable_for_no_harm_metrics=bool(row.get("usable_for_no_harm_metrics", False)),
            usable_for_bird_insect_metrics=bool(row.get("usable_for_bird_insect_metrics", False)),
            review_status=dict(row.get("review_status", {})),
            exclusion_reason=None if row.get("exclusion_reason") is None else str(row.get("exclusion_reason")),
            notes=str(row.get("notes", "")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "benchmark_name": self.benchmark_name,
            "benchmark_version": self.benchmark_version,
            "radar_id": self.radar_id,
            "radar_lat": self.radar_lat,
            "radar_lon": self.radar_lon,
            "radar_alt_m": self.radar_alt_m,
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "duration_minutes": self.duration_minutes,
            "local_timezone": self.local_timezone,
            "local_sunset_time_utc": self.local_sunset_time_utc,
            "local_sunrise_time_utc": self.local_sunrise_time_utc,
            "season_class": self.season_class,
            "time_of_day_class": self.time_of_day_class,
            "split": self.split,
            "source_case_id": self.source_case_id,
            "derived_from_case_id": self.derived_from_case_id,
            "case_class": self.case_class,
            "top_level_label": self.top_level_label or infer_top_level_label(self.case_class),
            "label_policy": self.label_policy or default_label_policy(self.case_class),
            "label_confidence": self.label_confidence,
            "expected_signal_type": self.expected_signal_type,
            "expected_taxon_level": self.expected_taxon_level,
            "species_claim_allowed": self.species_claim_allowed,
            "weather_risk": self.weather_risk,
            "insect_risk": self.insect_risk,
            "clutter_risk": self.clutter_risk,
            "beam_geometry_risk": self.beam_geometry_risk,
            "coverage_risk": self.coverage_risk,
            "vcp_modes_observed": list(self.vcp_modes_observed),
            "volume_count_expected": self.volume_count_expected,
            "volume_count_available": self.volume_count_available,
            "missing_volume_fraction": self.missing_volume_fraction,
            "source_files": list(self.source_files),
            "local_paths": list(self.local_paths),
            "external_context": dict(self.external_context),
            "valid_scoring_regions": [dict(v) for v in self.valid_scoring_regions],
            "excluded_regions": [dict(v) for v in self.excluded_regions],
            "stressor_type": self.stressor_type,
            "stressor_parameters": dict(self.stressor_parameters),
            "stressor_random_seed": self.stressor_random_seed,
            "truth_source": self.truth_source,
            "truth_files": dict(self.truth_files),
            "usable_for_calibration": self.usable_for_calibration,
            "usable_for_detection_metrics": self.usable_for_detection_metrics,
            "usable_for_density_metrics": self.usable_for_density_metrics,
            "usable_for_velocity_metrics": self.usable_for_velocity_metrics,
            "usable_for_calibration_metrics": self.usable_for_calibration_metrics,
            "usable_for_no_harm_metrics": self.usable_for_no_harm_metrics,
            "usable_for_bird_insect_metrics": self.usable_for_bird_insect_metrics,
            "review_status": dict(self.review_status),
            "exclusion_reason": self.exclusion_reason,
            "notes": self.notes,
        }


def load_manifest(path: str | Path) -> list[HardCase]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        return [HardCase.from_mapping(json.loads(line)) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    rows = payload.get("cases", payload if isinstance(payload, list) else [])
    return [HardCase.from_mapping(row) for row in rows]


def validate_manifest(
    cases: Iterable[HardCase | Mapping[str, Any]],
    *,
    require_train_h0: bool = True,
    require_no_species_claims: bool = True,
    require_runnable_data: bool = False,
) -> None:
    rows = [case if isinstance(case, HardCase) else HardCase.from_mapping(case) for case in cases]
    ids: set[str] = set()
    train_h0 = 0
    lineage_split: dict[str, str] = {}
    for case in rows:
        row = case.as_dict()
        if case.case_id in ids:
            raise ValueError(f"duplicate case_id: {case.case_id}")
        ids.add(case.case_id)
        if case.benchmark_name != BENCHMARK_NAME:
            raise ValueError(f"{case.case_id}: benchmark_name must be {BENCHMARK_NAME!r}")
        if case.split not in SPLITS:
            raise ValueError(f"{case.case_id}: invalid split {case.split!r}")
        if case.case_class not in CASE_CLASSES:
            raise ValueError(f"{case.case_id}: invalid case_class {case.case_class!r}")
        if row["top_level_label"] not in TOP_LEVEL_LABELS:
            raise ValueError(f"{case.case_id}: invalid top_level_label {row['top_level_label']!r}")
        if row["label_policy"] not in LABEL_POLICIES:
            raise ValueError(f"{case.case_id}: invalid label_policy {row['label_policy']!r}")
        if case.stressor_type not in STRESSOR_TYPES:
            raise ValueError(f"{case.case_id}: invalid stressor_type {case.stressor_type!r}")
        for key in ("weather_risk", "insect_risk", "clutter_risk", "beam_geometry_risk", "coverage_risk"):
            if str(row[key]) not in RISK_LEVELS:
                raise ValueError(f"{case.case_id}: invalid {key} {row[key]!r}")
        if not 0.0 <= float(case.label_confidence) <= 1.0:
            raise ValueError(f"{case.case_id}: label_confidence must be in [0,1]")
        if require_no_species_claims and case.species_claim_allowed:
            raise ValueError(f"{case.case_id}: species_claim_allowed must remain false for v0")
        if require_runnable_data:
            if not case.local_paths:
                raise ValueError(f"{case.case_id}: local_paths are required for runnable benchmark data")
            for local_path in case.local_paths:
                path = Path(local_path)
                if not path.exists():
                    raise ValueError(f"{case.case_id}: local_path does not exist: {local_path}")
                if not path.is_file():
                    raise ValueError(f"{case.case_id}: local_path is not a file: {local_path}")
                if path.stat().st_size <= 0:
                    raise ValueError(f"{case.case_id}: local_path is empty: {local_path}")
        if case.usable_for_calibration and case.split == "train" and row["top_level_label"] == "H0":
            train_h0 += 1
        lineage = case.derived_from_case_id or case.source_case_id or case.case_id
        prior = lineage_split.get(lineage)
        if prior is not None and prior != case.split:
            raise ValueError(f"lineage {lineage!r} appears in both {prior!r} and {case.split!r}")
        lineage_split[lineage] = case.split
    if require_train_h0 and train_h0 <= 0:
        raise ValueError("manifest requires at least one train H0 calibration case")


def manifest_summary(cases: Iterable[HardCase | Mapping[str, Any]]) -> dict[str, Any]:
    rows = [case.as_dict() if isinstance(case, HardCase) else HardCase.from_mapping(case).as_dict() for case in cases]
    counts: dict[str, dict[str, int]] = {key: {} for key in ("case_class", "split", "stressor_type", "radar_id")}
    for row in rows:
        for key in counts:
            value = str(row.get(key, ""))
            counts[key][value] = counts[key].get(value, 0) + 1
    return {
        "benchmark_name": BENCHMARK_NAME,
        "benchmark_version": BENCHMARK_VERSION,
        "num_cases": len(rows),
        "counts_by_case_class": dict(sorted(counts["case_class"].items())),
        "counts_by_split": dict(sorted(counts["split"].items())),
        "counts_by_stressor_type": dict(sorted(counts["stressor_type"].items())),
        "counts_by_radar_id": dict(sorted(counts["radar_id"].items())),
    }


def write_manifest_jsonl(cases: Iterable[HardCase | Mapping[str, Any]], path: str | Path) -> Path:
    rows = [case.as_dict() if isinstance(case, HardCase) else HardCase.from_mapping(case).as_dict() for case in cases]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")
    return out


def write_manifest_csv(cases: Iterable[HardCase | Mapping[str, Any]], path: str | Path) -> Path:
    rows = [case.as_dict() if isinstance(case, HardCase) else HardCase.from_mapping(case).as_dict() for case in cases]
    fieldnames = [
        "case_id",
        "benchmark_version",
        "radar_id",
        "start_time_utc",
        "end_time_utc",
        "duration_minutes",
        "split",
        "case_class",
        "top_level_label",
        "label_policy",
        "label_confidence",
        "expected_signal_type",
        "weather_risk",
        "insect_risk",
        "clutter_risk",
        "beam_geometry_risk",
        "stressor_type",
        "truth_source",
        "usable_for_calibration",
        "usable_for_detection_metrics",
        "usable_for_density_metrics",
        "usable_for_velocity_metrics",
        "notes",
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out
