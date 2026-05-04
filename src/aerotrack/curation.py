from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schemas import AeroTrackCase


LABEL_POLICIES = {
    "positive_candidate",
    "h0_control_candidate",
    "mixed_review_required",
    "exclude_for_now",
}

POSITIVE_DECISIONS = {
    "probable_broad_bioscatter_event": "positive_broad_bioscatter_candidate",
    "probable_localized_bioscatter_event": "positive_localized_bioscatter_candidate",
}

EXCLUDE_DECISIONS = {
    "likely_weather_contamination": "weather_contamination_candidate",
    "likely_range_or_geometry_artifact": "range_or_geometry_artifact_candidate",
}


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stable_row_id(*parts: str) -> str:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def label_from_assessment(assessment: Mapping[str, Any]) -> tuple[str, str]:
    decision = str(assessment.get("decision", ""))
    if decision in POSITIVE_DECISIONS:
        return POSITIVE_DECISIONS[decision], "positive_candidate"
    if decision == "control_like_or_no_strong_event":
        return "h0_control_candidate", "h0_control_candidate"
    if decision in EXCLUDE_DECISIONS:
        return EXCLUDE_DECISIONS[decision], "exclude_for_now"
    return "mixed_review_required", "mixed_review_required"


def split_for_label_policy(label_policy: str) -> str:
    if label_policy == "positive_candidate":
        return "validation"
    if label_policy == "h0_control_candidate":
        return "train"
    return "review"


def evidence_value(assessment: Mapping[str, Any], name: str) -> float | None:
    for row in assessment.get("evidence", ()):
        if row.get("name") == name:
            value = row.get("value")
            return float(value) if value is not None else None
    return None


def curated_case_from_assessment(
    *,
    case: AeroTrackCase,
    calibration_case: AeroTrackCase,
    assessment: Mapping[str, Any],
    assessment_artifact: str,
    split: str | None = None,
) -> dict[str, Any]:
    label, label_policy = label_from_assessment(assessment)
    return {
        "curated_id": stable_row_id(case.case_id, calibration_case.case_id, str(assessment.get("decision", ""))),
        "case_id": case.case_id,
        "site_id": case.site_id,
        "start_utc": case.start_utc,
        "end_utc": case.end_utc,
        "source_category": case.category,
        "curated_label": label,
        "label_policy": label_policy,
        "label_confidence": str(assessment.get("confidence", "low")),
        "taxon_hint": str(assessment.get("taxon_hint", "unknown")),
        "split": split or split_for_label_policy(label_policy),
        "calibration_case_id": calibration_case.case_id,
        "assessment_decision": str(assessment.get("decision", "")),
        "assessment_artifact": assessment_artifact,
        "target_exceedance_at_h0_operating_point": evidence_value(
            assessment, "target_exceedance_at_calibrated_operating_point"
        ),
        "target_to_calibration_exceedance_ratio": evidence_value(
            assessment, "target_to_calibration_exceedance_ratio"
        ),
        "caveats": [
            "candidate label from AeroTrack diagnostics, not independent field truth",
            "taxon hint is class-level and not species-level",
        ],
        "notes": str(assessment.get("recommended_next_step", "")),
    }


def control_case_row(
    *,
    case: AeroTrackCase,
    supporting_assessment_artifact: str,
    split: str = "train",
    confidence: str = "medium",
) -> dict[str, Any]:
    return {
        "curated_id": stable_row_id(case.case_id, "h0_control_candidate"),
        "case_id": case.case_id,
        "site_id": case.site_id,
        "start_utc": case.start_utc,
        "end_utc": case.end_utc,
        "source_category": case.category,
        "curated_label": "h0_control_candidate",
        "label_policy": "h0_control_candidate",
        "label_confidence": confidence,
        "taxon_hint": "none_expected",
        "split": split,
        "calibration_case_id": None,
        "assessment_decision": "assigned_control_candidate",
        "assessment_artifact": supporting_assessment_artifact,
        "target_exceedance_at_h0_operating_point": None,
        "target_to_calibration_exceedance_ratio": None,
        "caveats": [
            "candidate H0 control from paired diagnostics, not exhaustive external biological truth",
        ],
        "notes": "Use as H0/control candidate; do not promote to final negative without broader checks.",
    }


def validate_curated_cases(rows: Iterable[Mapping[str, Any]]) -> None:
    by_case: dict[str, set[str]] = {}
    for row in rows:
        case_id = str(row["case_id"])
        label_policy = str(row["label_policy"])
        if label_policy not in LABEL_POLICIES:
            raise ValueError(f"unsupported label_policy for {case_id}: {label_policy}")
        by_case.setdefault(case_id, set()).add(label_policy)
    for case_id, policies in by_case.items():
        if "positive_candidate" in policies and "h0_control_candidate" in policies:
            raise ValueError(f"case {case_id} cannot be both positive_candidate and h0_control_candidate")


def split_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    splits = {"train": [], "validation": [], "test": [], "review": []}
    for row in sorted(rows, key=lambda item: str(item["case_id"])):
        split = str(row.get("split", "review"))
        if split not in splits:
            splits[split] = []
        splits[split].append(str(row["case_id"]))
    return splits


def case_assessment_csv_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        output.append(
            {
                "case_id": row["case_id"],
                "curated_label": row["curated_label"],
                "label_policy": row["label_policy"],
                "label_confidence": row["label_confidence"],
                "taxon_hint": row["taxon_hint"],
                "split": row["split"],
                "calibration_case_id": row["calibration_case_id"],
                "assessment_decision": row["assessment_decision"],
                "target_exceedance_at_h0_operating_point": row[
                    "target_exceedance_at_h0_operating_point"
                ],
                "target_to_calibration_exceedance_ratio": row[
                    "target_to_calibration_exceedance_ratio"
                ],
                "assessment_artifact": row["assessment_artifact"],
            }
        )
    return output


def _count_by(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _numeric_summary(values: Iterable[Any]) -> dict[str, float | int | None]:
    finite = sorted(float(value) for value in values if value is not None)
    if not finite:
        return {"count": 0, "min": None, "median": None, "max": None, "mean": None}
    mid = len(finite) // 2
    median = finite[mid] if len(finite) % 2 else 0.5 * (finite[mid - 1] + finite[mid])
    return {
        "count": len(finite),
        "min": finite[0],
        "median": median,
        "max": finite[-1],
        "mean": sum(finite) / len(finite),
    }


def curation_summary(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    row_list = [dict(row) for row in rows]
    return {
        "num_cases": len(row_list),
        "counts_by_label": _count_by(row_list, "curated_label"),
        "counts_by_label_policy": _count_by(row_list, "label_policy"),
        "counts_by_split": _count_by(row_list, "split"),
        "counts_by_assessment_decision": _count_by(row_list, "assessment_decision"),
        "counts_by_taxon_hint": _count_by(row_list, "taxon_hint"),
        "target_exceedance_summary": _numeric_summary(
            row.get("target_exceedance_at_h0_operating_point") for row in row_list
        ),
        "target_to_calibration_ratio_summary": _numeric_summary(
            row.get("target_to_calibration_exceedance_ratio") for row in row_list
        ),
    }


def curation_summary_csv_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.append({"section": "total", "name": "num_cases", "value": summary.get("num_cases")})
    for section in (
        "counts_by_label",
        "counts_by_label_policy",
        "counts_by_split",
        "counts_by_assessment_decision",
        "counts_by_taxon_hint",
    ):
        for name, value in dict(summary.get(section, {})).items():
            rows.append({"section": section, "name": name, "value": value})
    for section in ("target_exceedance_summary", "target_to_calibration_ratio_summary"):
        for name, value in dict(summary.get(section, {})).items():
            rows.append({"section": section, "name": name, "value": value})
    return rows
