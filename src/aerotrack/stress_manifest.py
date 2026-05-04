from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schemas import AeroTrackCase


STRESS_CASE_CLASSES = {
    "H1_REAL_STRONG",
    "H1_REAL_WEAK",
    "H1_SYNTH_INJECTED",
    "H0_CLEAR",
    "H0_PRECIP",
    "H0_CLUTTER_AP",
    "U_AMBIG",
    "MIXED_REGION",
}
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
SPLITS = {"train", "validation", "test", "blind_test", "review"}


@dataclass(frozen=True)
class StressBenchmarkCase:
    case_id: str
    radar_id: str
    start_time_utc: str
    end_time_utc: str
    split: str
    case_class: str
    label_policy: str = "hard"
    label_confidence: float = 0.5
    expected_signal_type: str = "unknown"
    weather_risk: str = "unknown"
    insect_risk: str = "unknown"
    clutter_risk: str = "unknown"
    beam_geometry_risk: str = "unknown"
    stressor_type: str = "none"
    stressor_parameters: Mapping[str, Any] = field(default_factory=dict)
    source_files: tuple[str, ...] = ()
    local_paths: tuple[str, ...] = ()
    source_case_id: str | None = None
    truth_source: str = "unknown"
    truth_files: Mapping[str, Any] = field(default_factory=dict)
    external_context: Mapping[str, Any] = field(default_factory=dict)
    valid_scoring_regions: tuple[Mapping[str, Any], ...] = ()
    excluded_regions: tuple[Mapping[str, Any], ...] = ()
    usable_for_calibration: bool = False
    usable_for_detection_metrics: bool = True
    usable_for_density_metrics: bool = False
    usable_for_velocity_metrics: bool = False
    usable_for_calibration_metrics: bool = True
    notes: str = ""

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "StressBenchmarkCase":
        radar = str(row.get("radar_id", row.get("site_id", "UNKNOWN")))
        return cls(
            case_id=str(row["case_id"]),
            radar_id=radar,
            start_time_utc=str(row.get("start_time_utc", row.get("start_utc", ""))),
            end_time_utc=str(row.get("end_time_utc", row.get("end_utc", ""))),
            split=str(row.get("split", "review")),
            case_class=str(row.get("case_class", row.get("curated_label", "U_AMBIG"))),
            label_policy=str(row.get("label_policy", "hard")),
            label_confidence=float(row.get("label_confidence", 0.5)),
            expected_signal_type=str(row.get("expected_signal_type", "unknown")),
            weather_risk=str(row.get("weather_risk", "unknown")),
            insect_risk=str(row.get("insect_risk", "unknown")),
            clutter_risk=str(row.get("clutter_risk", "unknown")),
            beam_geometry_risk=str(row.get("beam_geometry_risk", "unknown")),
            stressor_type=str(row.get("stressor_type", "none")),
            stressor_parameters=dict(row.get("stressor_parameters", {})),
            source_files=tuple(str(v) for v in row.get("source_files", row.get("source_uris", ()))),
            local_paths=tuple(str(v) for v in row.get("local_paths", ())),
            source_case_id=(None if row.get("source_case_id") is None else str(row.get("source_case_id"))),
            truth_source=str(row.get("truth_source", "unknown")),
            truth_files=dict(row.get("truth_files", {})),
            external_context=dict(row.get("external_context", {})),
            valid_scoring_regions=tuple(dict(v) for v in row.get("valid_scoring_regions", ())),
            excluded_regions=tuple(dict(v) for v in row.get("excluded_regions", ())),
            usable_for_calibration=bool(row.get("usable_for_calibration", False)),
            usable_for_detection_metrics=bool(row.get("usable_for_detection_metrics", True)),
            usable_for_density_metrics=bool(row.get("usable_for_density_metrics", False)),
            usable_for_velocity_metrics=bool(row.get("usable_for_velocity_metrics", False)),
            usable_for_calibration_metrics=bool(row.get("usable_for_calibration_metrics", True)),
            notes=str(row.get("notes", "")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "radar_id": self.radar_id,
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "split": self.split,
            "case_class": self.case_class,
            "label_policy": self.label_policy,
            "label_confidence": self.label_confidence,
            "expected_signal_type": self.expected_signal_type,
            "weather_risk": self.weather_risk,
            "insect_risk": self.insect_risk,
            "clutter_risk": self.clutter_risk,
            "beam_geometry_risk": self.beam_geometry_risk,
            "stressor_type": self.stressor_type,
            "stressor_parameters": dict(self.stressor_parameters),
            "source_files": list(self.source_files),
            "local_paths": list(self.local_paths),
            "source_case_id": self.source_case_id,
            "truth_source": self.truth_source,
            "truth_files": dict(self.truth_files),
            "external_context": dict(self.external_context),
            "valid_scoring_regions": [dict(v) for v in self.valid_scoring_regions],
            "excluded_regions": [dict(v) for v in self.excluded_regions],
            "usable_for_calibration": self.usable_for_calibration,
            "usable_for_detection_metrics": self.usable_for_detection_metrics,
            "usable_for_density_metrics": self.usable_for_density_metrics,
            "usable_for_velocity_metrics": self.usable_for_velocity_metrics,
            "usable_for_calibration_metrics": self.usable_for_calibration_metrics,
            "notes": self.notes,
        }

    def to_aerotrack_case(self) -> AeroTrackCase:
        return AeroTrackCase(
            case_id=self.case_id,
            site_id=self.radar_id,
            start_utc=self.start_time_utc,
            end_utc=self.end_time_utc,
            category=self.case_class,
            source_uris=self.source_files,
            local_paths=self.local_paths,
            label_policy=self.label_policy,
            notes=self.notes,
        )


def load_stress_cases(path: str | Path) -> list[StressBenchmarkCase]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [StressBenchmarkCase.from_mapping(json.loads(line)) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    rows = payload.get("cases", payload if isinstance(payload, list) else [])
    return [StressBenchmarkCase.from_mapping(row) for row in rows]


def write_stress_cases(
    cases: Iterable[StressBenchmarkCase | Mapping[str, Any]],
    path: str | Path,
    *,
    benchmark_id: str = "aerotrack_stress_publication_v0",
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [case.as_dict() if isinstance(case, StressBenchmarkCase) else dict(case) for case in cases]
    if out.suffix.lower() == ".jsonl":
        out.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")
    else:
        payload = {
            "benchmark_id": benchmark_id,
            "cases": rows,
            "summary": stress_manifest_summary(rows),
        }
        out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out


def validate_stress_cases(cases: Iterable[StressBenchmarkCase | Mapping[str, Any]]) -> None:
    rows = [case if isinstance(case, StressBenchmarkCase) else StressBenchmarkCase.from_mapping(case) for case in cases]
    ids: set[str] = set()
    train_h0 = 0
    source_split: dict[str, str] = {}
    for case in rows:
        if case.case_id in ids:
            raise ValueError(f"duplicate stress case_id: {case.case_id}")
        ids.add(case.case_id)
        if case.split not in SPLITS:
            raise ValueError(f"{case.case_id}: unsupported split {case.split!r}")
        if case.case_class not in STRESS_CASE_CLASSES:
            raise ValueError(f"{case.case_id}: unsupported case_class {case.case_class!r}")
        if case.stressor_type not in STRESSOR_TYPES:
            raise ValueError(f"{case.case_id}: unsupported stressor_type {case.stressor_type!r}")
        if case.usable_for_calibration and case.split == "train" and case.case_class.startswith("H0"):
            train_h0 += 1
        source_id = case.source_case_id or case.case_id
        prior_split = source_split.get(source_id)
        if prior_split is not None and prior_split != case.split:
            raise ValueError(f"source_case_id {source_id!r} appears in multiple splits")
        source_split[source_id] = case.split
    if train_h0 <= 0:
        raise ValueError("stress benchmark requires at least one train H0 calibration case")


def stress_manifest_summary(cases: Iterable[StressBenchmarkCase | Mapping[str, Any]]) -> dict[str, Any]:
    rows = [case.as_dict() if isinstance(case, StressBenchmarkCase) else dict(case) for case in cases]
    counts: dict[str, dict[str, int]] = {
        "case_class": {},
        "split": {},
        "stressor_type": {},
        "radar_id": {},
    }
    for row in rows:
        for key in counts:
            value = str(row.get(key, ""))
            counts[key][value] = counts[key].get(value, 0) + 1
    return {
        "num_cases": len(rows),
        "counts_by_case_class": dict(sorted(counts["case_class"].items())),
        "counts_by_split": dict(sorted(counts["split"].items())),
        "counts_by_stressor_type": dict(sorted(counts["stressor_type"].items())),
        "counts_by_radar_id": dict(sorted(counts["radar_id"].items())),
    }


def build_stress_cases_from_materialized(
    materialized_cases: Iterable[AeroTrackCase],
    *,
    max_cases: int | None = 72,
) -> list[StressBenchmarkCase]:
    rows: list[StressBenchmarkCase] = []
    split_cycle = ("train", "validation", "test")
    h0_idx = 0
    for idx, case in enumerate(materialized_cases):
        is_h0 = "h0" in case.category.lower() or "control" in case.category.lower()
        if is_h0:
            split = ("train", "validation", "test")[h0_idx % 3]
            h0_idx += 1
        else:
            split = split_cycle[(idx % 2) + 1]
        base_class = "H0_CLEAR" if is_h0 else "H1_REAL_WEAK"
        rows.append(
            StressBenchmarkCase(
                case_id=case.case_id,
                radar_id=case.site_id,
                start_time_utc=case.start_utc or "",
                end_time_utc=case.end_utc or "",
                split=split,
                case_class=base_class,
                label_policy=("calibration_only" if is_h0 else "soft"),
                label_confidence=0.65 if is_h0 else 0.6,
                expected_signal_type=("clear_air" if is_h0 else "nocturnal_migration"),
                weather_risk="low",
                insect_risk="medium" if not is_h0 else "low",
                clutter_risk="medium",
                beam_geometry_risk="medium",
                stressor_type="none",
                source_files=case.source_uris,
                local_paths=case.local_paths,
                source_case_id=case.case_id,
                truth_source=("known_negative_protocol" if is_h0 else "candidate_diagnostics"),
                usable_for_calibration=is_h0 and split == "train",
                usable_for_detection_metrics=True,
                usable_for_calibration_metrics=True,
                notes=case.notes,
            )
        )
        if is_h0:
            for amp, target_split in ((2.5, "validation"), (4.0, "test")):
                source_id = f"{case.case_id}_inj_{target_split}"
                rows.append(
                    StressBenchmarkCase(
                        case_id=source_id,
                        radar_id=case.site_id,
                        start_time_utc=case.start_utc or "",
                        end_time_utc=case.end_utc or "",
                        split=target_split,
                        case_class="H1_SYNTH_INJECTED",
                        label_policy="hard",
                        label_confidence=1.0,
                        expected_signal_type="synthetic_low_snr_bioscatter",
                        weather_risk="low",
                        insect_risk="unknown",
                        clutter_risk="medium",
                        beam_geometry_risk="medium",
                        stressor_type="injection",
                        stressor_parameters={"amplitude_dbz": amp, "neighborhood_radius": 1, "random_seed": 1000 + idx},
                        source_files=case.source_uris,
                        local_paths=case.local_paths,
                        source_case_id=source_id,
                        truth_source="synthetic_injection",
                        usable_for_detection_metrics=True,
                        usable_for_calibration_metrics=True,
                        notes="Low-SNR synthetic bioscatter injected into real H0 background.",
                    )
                )
        else:
            for stressor, target_split, params in (
                ("dropout", split, {"dropout_fraction": 0.25, "random_seed": 2000 + idx}),
                ("sector_mask", split, {"masked_azimuth_deg": [80, 130]}),
                ("attenuation", split, {"attenuation_factor": 0.5}),
            ):
                source_id = f"{case.case_id}_{stressor}"
                rows.append(
                    StressBenchmarkCase(
                        case_id=source_id,
                        radar_id=case.site_id,
                        start_time_utc=case.start_utc or "",
                        end_time_utc=case.end_utc or "",
                        split=target_split,
                        case_class="H1_REAL_WEAK",
                        label_policy="soft",
                        label_confidence=0.55,
                        expected_signal_type="nocturnal_migration",
                        weather_risk="low",
                        insect_risk="medium",
                        clutter_risk="medium",
                        beam_geometry_risk="medium",
                        stressor_type=stressor,
                        stressor_parameters=params,
                        source_files=case.source_uris,
                        local_paths=case.local_paths,
                        source_case_id=source_id,
                        truth_source="baseline_proxy_from_unstressed_case",
                        usable_for_detection_metrics=True,
                        usable_for_calibration_metrics=True,
                        notes="Stress transform generated from candidate real biological case.",
                    )
                )
        if max_cases is not None and len(rows) >= int(max_cases):
            return rows[: int(max_cases)]
    return rows
