from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


REVIEW_COLUMNS = (
    "reviewer_id",
    "reviewed_utc",
    "case_id",
    "selection_bucket",
    "case_class",
    "split",
    "radar_id",
    "event_role",
    "expected_label",
    "expected_label_supported",
    "signal_class",
    "confidence_0_1",
    "weather_risk",
    "clutter_ap_risk",
    "insect_risk",
    "data_quality",
    "injection_plausible",
    "keep_for_paper_panel",
    "notes",
)


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _expected_label(row: dict[str, Any]) -> str:
    if str(row.get("event_role")) == "synthetic_injection":
        return "synthetic_injection_positive"
    if str(row.get("case_class", "")).startswith("H0"):
        return "h0_control"
    return "ambiguous_or_other"


def _review_prompt(row: dict[str, Any]) -> str:
    expected = _expected_label(row)
    if expected == "synthetic_injection_positive":
        return (
            "Does the highlighted/overlaid injected region look like a weak but plausible radar echo, "
            "rather than an obvious artifact? Mark injection_plausible."
        )
    return (
        "Does this negative/control case contain obvious precipitation, clutter/AP, biological signal, "
        "ambiguous structure, or no obvious signal? Mark expected_label_supported."
    )


def _copy_panel(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copy2(src, dst)
    return dst


def _write_review_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in REVIEW_COLUMNS})


def _write_cases_csv(rows: list[dict[str, Any]], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_readme(out_dir: Path, *, case_count: int) -> None:
    text = f"""# AeroTrack Prototype Review Packet

This packet contains {case_count} cases for quick technical review.

Open `index.html` in a browser, inspect each panel image, and fill `review_form.csv`.

## What You Are Reviewing

This is a **prototype qualitative review**, not expert ecological adjudication.

The goal is to decide whether the current paper examples look reasonable:

- H0 source/control cases should not obviously contain a biological event.
- Boundary H0 cases should be plausible hard negatives, not mislabeled positives.
- Synthetic-in-real H1 cases should look like plausible weak injected echo, not an obviously fake artifact.

## Fields To Fill

- `reviewer_id`: your initials or a short stable ID.
- `reviewed_utc`: optional; ISO timestamp if you want.
- `expected_label_supported`: `yes`, `no`, or `ambiguous`.
- `signal_class`: one of `no_obvious_signal`, `biological`, `precipitation`, `clutter_ap`, `insect_likely`, `mixed`, `ambiguous`, `unusable`.
- `confidence_0_1`: your confidence, from `0` to `1`.
- `weather_risk`, `clutter_ap_risk`, `insect_risk`: `low`, `medium`, `high`, or `unknown`.
- `data_quality`: `ok`, `problem`, or `unusable`.
- `injection_plausible`: for synthetic positives use `yes`, `no`, or `uncertain`; for H0 use `na`.
- `keep_for_paper_panel`: `yes`, `no`, or `maybe`.
- `notes`: anything useful.

## Important Interpretation

Use this review as qualitative sanity checking only. It should not be described as expert-labeled ecological ground truth unless a domain expert independently reviews it.
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def _write_html(rows: list[dict[str, Any]], out_dir: Path) -> None:
    sections: list[str] = []
    for idx, row in enumerate(rows, start=1):
        image = html.escape(str(row["panel_relpath"]))
        case_id = html.escape(str(row["case_id"]))
        bucket = html.escape(str(row["selection_bucket"]))
        case_class = html.escape(str(row["case_class"]))
        split = html.escape(str(row["split"]))
        radar = html.escape(str(row["radar_id"]))
        score = html.escape(str(row.get("event_score", "")))
        threshold = html.escape(str(row.get("event_threshold", "")))
        margin = html.escape(str(row.get("margin", "")))
        expected = html.escape(_expected_label(row))
        prompt = html.escape(_review_prompt(row))
        sections.append(
            f"""
<section class="case">
  <h2>{idx}. {case_id}</h2>
  <p><b>Bucket:</b> {bucket} &nbsp; <b>Class:</b> {case_class} &nbsp; <b>Split:</b> {split} &nbsp; <b>Radar:</b> {radar}</p>
  <p><b>Expected:</b> {expected}</p>
  <p><b>Review prompt:</b> {prompt}</p>
  <p><b>Event score:</b> {score} &nbsp; <b>Threshold:</b> {threshold} &nbsp; <b>Margin:</b> {margin}</p>
  <img src="{image}" alt="{case_id}">
</section>
"""
        )
    body = "\n".join(sections)
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>AeroTrack Prototype Review Packet</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 24px; line-height: 1.35; }}
    .instructions {{ max-width: 980px; padding: 16px; border: 1px solid #bbb; background: #f7f7f7; }}
    .case {{ max-width: 1200px; margin: 28px 0 44px; padding-top: 12px; border-top: 2px solid #ddd; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #aaa; }}
    code {{ background: #eee; padding: 1px 4px; }}
  </style>
</head>
<body>
  <h1>AeroTrack Prototype Review Packet</h1>
  <div class="instructions">
    <p>Fill <code>review_form.csv</code> while inspecting these panels. This is qualitative sanity checking, not expert ecological ground truth.</p>
    <p>Recommended labels: <code>no_obvious_signal</code>, <code>biological</code>, <code>precipitation</code>, <code>clutter_ap</code>, <code>insect_likely</code>, <code>mixed</code>, <code>ambiguous</code>, <code>unusable</code>.</p>
  </div>
  {body}
</body>
</html>
"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def make_review_packet(boundary_cases: Path, out_dir: Path) -> dict[str, Any]:
    rows_df = pd.read_csv(boundary_cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_dir = out_dir / "panels"
    rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    now = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    for row in rows_df.to_dict(orient="records"):
        src = ROOT / str(row["panel_path"])
        if not src.exists():
            raise FileNotFoundError(src)
        dst = _copy_panel(src, panel_dir)
        merged = dict(row)
        merged["panel_relpath"] = _rel(dst, out_dir)
        merged["expected_label"] = _expected_label(merged)
        merged["review_prompt"] = _review_prompt(merged)
        rows.append(merged)
        review_rows.append(
            {
                "reviewer_id": "",
                "reviewed_utc": "",
                "case_id": str(merged["case_id"]),
                "selection_bucket": str(merged["selection_bucket"]),
                "case_class": str(merged["case_class"]),
                "split": str(merged["split"]),
                "radar_id": str(merged["radar_id"]),
                "event_role": str(merged["event_role"]),
                "expected_label": str(merged["expected_label"]),
                "expected_label_supported": "",
                "signal_class": "",
                "confidence_0_1": "",
                "weather_risk": "",
                "clutter_ap_risk": "",
                "insect_risk": "",
                "data_quality": "",
                "injection_plausible": "na" if str(merged["event_role"]) != "synthetic_injection" else "",
                "keep_for_paper_panel": "",
                "notes": "",
            }
        )

    _write_cases_csv(rows, out_dir / "cases_to_review.csv")
    _write_review_csv(review_rows, out_dir / "review_form.csv")
    _write_readme(out_dir, case_count=len(rows))
    _write_html(rows, out_dir)
    summary = {
        "created_utc": now,
        "boundary_cases": str(boundary_cases),
        "out_dir": str(out_dir),
        "case_count": len(rows),
        "buckets": pd.DataFrame(rows).groupby("selection_bucket").size().to_dict(),
        "index_html": str(out_dir / "index.html"),
        "review_form": str(out_dir / "review_form.csv"),
        "cases_to_review": str(out_dir / "cases_to_review.csv"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a simple human-review packet from RVFM event panels.")
    parser.add_argument("--boundary-cases", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = make_review_packet(args.boundary_cases, args.out_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
