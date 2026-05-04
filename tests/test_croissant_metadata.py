from __future__ import annotations

from pathlib import Path

from scripts.validate_croissant_metadata import validate_metadata


def test_croissant_metadata_validates() -> None:
    summary = validate_metadata(Path("paper/artifact/croissant_hardcases_prototype_v0_1.json"))

    assert summary["name"] == "aerotrack_hardcases_prototype_v0_1"
    assert summary["distribution_count"] >= 2
    assert summary["record_set_count"] >= 3
