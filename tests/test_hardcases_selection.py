from __future__ import annotations

from src.aerotrack_hardcases.selection import assign_preliminary_class, hardcases_from_candidates, stratified_sample


def test_assign_preliminary_class_covers_core_taxonomy() -> None:
    assert (
        assign_preliminary_class(
            {
                "season_class": "fall_migration",
                "time_of_day_class": "nocturnal",
                "mrms_precip_score": 0.1,
                "baseline_bio_score": 0.9,
            }
        )
        == "H1_REAL_STRONG"
    )
    assert assign_preliminary_class({"mrms_precip_score": 0.9, "baseline_bio_score": 0.1}) == "H0_PRECIP"


def test_stratified_sample_and_manifest_builder() -> None:
    rows = []
    for idx in range(4):
        rows.append(
            {
                "radar_id": "KTLX",
                "start_time_utc": f"2023-09-1{idx}T02:00:00Z",
                "end_time_utc": f"2023-09-1{idx}T05:00:00Z",
                "season_class": "fall_migration",
                "time_of_day_class": "nocturnal",
                "mrms_precip_score": 0.1,
                "baseline_bio_score": 0.9 if idx < 2 else 0.01,
                "clutter_score": 0.1,
                "prelim_class": "H1_REAL_STRONG" if idx < 2 else "H0_CLEAR",
            }
        )

    sampled = stratified_sample(rows, {"H1_REAL_STRONG": 1, "H0_CLEAR": 1}, seed=7)
    cases = hardcases_from_candidates(sampled, split_counts={"train": 1, "test": 1}, seed=7)

    assert len(cases) == 2
    assert {case.case_class for case in cases} == {"H1_REAL_STRONG", "H0_CLEAR"}
