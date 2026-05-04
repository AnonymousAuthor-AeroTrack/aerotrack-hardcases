from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.rvfm_real_h1_sanity import build_real_h1_sanity, summarize_probability_grid


def test_summarize_probability_grid_uses_cell_mass_rule() -> None:
    p_bio = np.array([[0.1, 0.6, 0.7], [np.nan, 0.95, 0.2]], dtype=np.float32)

    summary = summarize_probability_grid(p_bio, detection_threshold=0.5, min_cells=3)

    assert summary["valid_cell_count"] == 5
    assert summary["cells_gt_threshold"] == 3
    assert summary["cells_gt_0_9"] == 1
    assert summary["sanity_alert"] is True


def test_build_real_h1_sanity_writes_manifest_scores_and_summary(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "case_id": "h1_strong_demo",
                "radar_id": "KXXX",
                "case_class": "H1_REAL_STRONG_SANITY",
                "usable_for_main_metrics": False,
            }
        ]
    ).to_csv(manifest, index=False)

    output_root = tmp_path / "outputs"
    method_dir = output_root / "fixed_threshold"
    method_dir.mkdir(parents=True)
    np.savez_compressed(method_dir / "h1_strong_demo.npz", p_bio=np.full((2, 4, 4), 0.8, dtype=np.float32))

    raw_root = tmp_path / "raw"
    raw_case = raw_root / "h1_strong_demo"
    raw_case.mkdir(parents=True)
    (raw_case / "KXXX20230101_000000_V06").write_text("demo", encoding="utf-8")

    out_dir = tmp_path / "sanity"
    payload = build_real_h1_sanity(
        manifest_path=manifest,
        output_root=output_root,
        out_dir=out_dir,
        raw_root=raw_root,
        methods=["fixed_threshold", "missing_method"],
        detection_threshold=0.5,
        min_cells=10,
    )

    assert payload["case_count"] == 1
    assert payload["missing_output_count"] == 1
    assert (out_dir / "real_h1_sanity_manifest.csv").exists()
    assert (out_dir / "real_h1_sanity_scores.csv").exists()
    assert (out_dir / "real_h1_sanity_summary.csv").exists()
    summary = pd.read_csv(out_dir / "real_h1_sanity_summary.csv")
    row = summary[summary["method"] == "fixed_threshold"].iloc[0]
    assert row["available_case_count"] == 1
    assert row["sanity_alert_count"] == 1
