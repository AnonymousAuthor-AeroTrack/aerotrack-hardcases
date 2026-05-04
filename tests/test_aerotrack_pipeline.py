from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.aerotrack import AeroTrackConfig, DecisionFlag, run_case


def test_run_case_synthetic_smoke_produces_event_and_metrics() -> None:
    result = run_case(
        {
            "case_id": "synthetic_smoke",
            "site_id": "SYN",
            "category": "synthetic_low_snr_bioscatter",
            "label_policy": "synthetic_cell_mask",
        },
        AeroTrackConfig(),
    )

    summary = result.as_dict()
    flags = set(summary["posterior"]["decision_flags"])
    assert DecisionFlag.PROBABLE_BIO_EVENT.value in flags
    assert summary["metrics"]["brier_score"] is not None
    assert summary["posterior"]["event_tracks"]


def test_run_aerotrack_case_cli_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "aerotrack"
    cmd = [
        sys.executable,
        "-m",
        "scripts.run_aerotrack_case",
        "--config",
        "configs/aerotrack/default_v0.json",
        "--case",
        "synthetic_smoke",
        "--out-dir",
        str(out_dir),
        "--save-arrays",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)
    summary_path = Path(payload["summary_json"])

    assert summary_path.exists()
    assert (out_dir / "posterior_arrays.npz").exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["case"]["case_id"] == "synthetic_smoke"
