from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.aerotrack_hardcases.manifest import HardCase, manifest_summary, validate_manifest
from src.aerotrack_hardcases.legacy import import_legacy_stress_rows, lineage_from_legacy_id


def _case(case_id: str, case_class: str, split: str, *, lineage: str | None = None) -> HardCase:
    return HardCase(
        case_id=case_id,
        radar_id="KTLX",
        start_time_utc="2023-09-15T02:00:00Z",
        end_time_utc="2023-09-15T05:00:00Z",
        split=split,
        source_case_id=lineage or case_id,
        derived_from_case_id=lineage,
        case_class=case_class,
        weather_risk="low",
        insect_risk="low",
        clutter_risk="low",
        beam_geometry_risk="medium",
        coverage_risk="low",
        usable_for_calibration=case_class.startswith("H0") and split == "train",
    )


def test_manifest_validation_accepts_train_h0_and_h1() -> None:
    cases = [
        _case("h0", "H0_CLEAR", "train"),
        _case("h1", "H1_SYNTH_INJECTED", "test"),
    ]

    validate_manifest(cases)
    summary = manifest_summary(cases)

    assert summary["num_cases"] == 2
    assert summary["counts_by_case_class"]["H0_CLEAR"] == 1


def test_manifest_validation_rejects_lineage_split_leakage() -> None:
    cases = [
        _case("src", "H0_CLEAR", "train", lineage="source-a"),
        _case("src_inj", "H1_SYNTH_INJECTED", "test", lineage="source-a"),
    ]

    with pytest.raises(ValueError, match="appears in both"):
        validate_manifest(cases, require_train_h0=False)


def test_species_claims_are_not_allowed_for_v0() -> None:
    case = HardCase(
        case_id="bad",
        radar_id="KTLX",
        start_time_utc="2023-09-15T02:00:00Z",
        end_time_utc="2023-09-15T05:00:00Z",
        split="train",
        case_class="H0_CLEAR",
        species_claim_allowed=True,
        usable_for_calibration=True,
    )

    with pytest.raises(ValueError, match="species_claim_allowed"):
        validate_manifest([case])


def test_runnable_data_validation_requires_existing_nonempty_local_files(tmp_path: Path) -> None:
    missing = _case("h0", "H0_CLEAR", "train")

    with pytest.raises(ValueError, match="local_paths are required"):
        validate_manifest([missing], require_runnable_data=True)

    empty_file = tmp_path / "empty"
    empty_file.touch()
    empty = replace(_case("h0", "H0_CLEAR", "train"), local_paths=(str(empty_file),))

    with pytest.raises(ValueError, match="local_path is empty"):
        validate_manifest([empty], require_runnable_data=True)

    radar_file = tmp_path / "radar"
    radar_file.write_bytes(b"radar")
    runnable = replace(_case("h0", "H0_CLEAR", "train"), local_paths=(str(radar_file),))

    validate_manifest([runnable], require_runnable_data=True)


def test_legacy_import_maps_derivatives_to_same_lineage_and_split() -> None:
    rows = [
        {
            "case_id": "base",
            "radar_id": "KTLX",
            "start_time_utc": "2023-01-15T18:00:00Z",
            "end_time_utc": "2023-01-15T18:30:00Z",
            "split": "train",
            "case_class": "H0_CLEAR",
            "stressor_type": "none",
            "weather_risk": "low",
        },
        {
            "case_id": "base_inj_test",
            "radar_id": "KTLX",
            "start_time_utc": "2023-01-15T18:00:00Z",
            "end_time_utc": "2023-01-15T18:30:00Z",
            "split": "test",
            "case_class": "H1_SYNTH_INJECTED",
            "stressor_type": "injection",
            "weather_risk": "low",
        },
    ]

    cases = import_legacy_stress_rows(rows)

    assert lineage_from_legacy_id("base_inj_test") == "base"
    assert {case.split for case in cases} == {"train"}
    assert cases[1].derived_from_case_id == "base"
    validate_manifest(cases)
