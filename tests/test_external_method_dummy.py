from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from examples.external_method_dummy import dummy_output_from_case_json
from src.aerotrack_hardcases.schemas import MethodOutput


def test_external_method_dummy_builds_zero_probability_output(tmp_path: Path) -> None:
    case_json = tmp_path / "case.json"
    case_json.write_text(
        json.dumps(
            {
                "case_id": "case_a",
                "radar_id": "KAAA",
                "start_time_utc": "2026-01-01T00:00:00Z",
                "end_time_utc": "2026-01-01T00:10:00Z",
                "volumes": [{"shape": [2, 3, 4], "field_names": ["reflectivity"]}],
            }
        ),
        encoding="utf-8",
    )

    output = dummy_output_from_case_json(case_json)

    assert output.case_id == "case_a"
    assert output.p_bio.shape == (2, 3, 4)
    assert np.all(output.p_bio == 0.0)


def test_external_method_dummy_cli_writes_method_output(tmp_path: Path) -> None:
    case_json = tmp_path / "case.json"
    out_npz = tmp_path / "out.npz"
    case_json.write_text(
        json.dumps({"case_id": "case_b", "volumes": [{"shape": [1, 2, 3]}]}),
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            "examples/external_method_dummy.py",
            "--case-json",
            str(case_json),
            "--output",
            str(out_npz),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    loaded = MethodOutput.load_npz(out_npz)
    assert loaded.case_id == "case_b"
    assert loaded.method_name == "external_dummy"
    assert loaded.p_bio.shape == (1, 2, 3)
