from __future__ import annotations

from src.aerotrack_hardcases.manifest import HardCase, validate_manifest
from src.aerotrack_hardcases.splits import freeze_splits, split_report


def _case(case_id: str, case_class: str, lineage: str | None = None) -> HardCase:
    return HardCase(
        case_id=case_id,
        radar_id="KTLX",
        start_time_utc="2023-01-15T00:00:00Z",
        end_time_utc="2023-01-15T01:00:00Z",
        split="validation",
        case_class=case_class,
        source_case_id=lineage or case_id,
        derived_from_case_id=lineage,
        weather_risk="low",
        insect_risk="low",
        clutter_risk="low",
        beam_geometry_risk="low",
        coverage_risk="low",
    )


def test_freeze_splits_preserves_lineage_and_exact_counts() -> None:
    cases = [
        _case("a", "H0_CLEAR", lineage="g1"),
        _case("a_inj", "H1_SYNTH_INJECTED", lineage="g1"),
        _case("b", "H1_REAL_WEAK", lineage="g2"),
        _case("b_dropout", "H1_STRESSED_REAL", lineage="g2"),
        _case("c", "H0_PRECIP"),
        _case("d", "H1_REAL_STRONG"),
    ]

    frozen, report = freeze_splits(cases, split_counts={"train": 2, "validation": 2, "test": 2}, beam_width=50)

    validate_manifest(frozen)
    assert report["actual_split_counts"] == {"test": 2, "train": 2, "validation": 2}
    by_id = {case.case_id: case for case in frozen}
    assert by_id["a"].split == by_id["a_inj"].split
    assert by_id["b"].split == by_id["b_dropout"].split
    assert split_report(frozen, split_counts={"train": 2, "validation": 2, "test": 2})["num_lineage_groups"] == 4
