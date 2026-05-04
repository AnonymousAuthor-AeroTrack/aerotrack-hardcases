from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


REQUIRED_REVIEW_FIELDS = (
    "case_id",
    "selection_bucket",
    "case_class",
    "event_role",
    "expected_label_supported",
    "signal_class",
    "confidence_0_1",
    "data_quality",
    "keep_for_paper_panel",
)


def summarize_review(review_csv: Path, out_dir: Path) -> dict[str, Any]:
    rows = pd.read_csv(review_csv)
    missing_columns = sorted(set(REQUIRED_REVIEW_FIELDS) - set(rows.columns))
    if missing_columns:
        raise ValueError(f"{review_csv} missing required columns: {missing_columns}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def nonempty(series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).str.strip() != ""

    required_filled = pd.Series(True, index=rows.index)
    for col in REQUIRED_REVIEW_FIELDS:
        required_filled &= nonempty(rows[col])

    rows["review_complete"] = required_filled
    rows["confidence_0_1_numeric"] = pd.to_numeric(rows["confidence_0_1"], errors="coerce")

    summary: dict[str, Any] = {
        "review_csv": str(review_csv),
        "case_count": int(len(rows)),
        "completed_case_count": int(rows["review_complete"].sum()),
        "incomplete_case_count": int((~rows["review_complete"]).sum()),
        "counts_by_bucket": rows.groupby("selection_bucket").size().to_dict(),
        "counts_by_signal_class": rows[rows["review_complete"]].groupby("signal_class").size().to_dict(),
        "counts_by_expected_label_supported": rows[rows["review_complete"]]
        .groupby("expected_label_supported")
        .size()
        .to_dict(),
        "counts_by_keep_for_paper_panel": rows[rows["review_complete"]]
        .groupby("keep_for_paper_panel")
        .size()
        .to_dict(),
        "mean_confidence_completed": float(rows.loc[rows["review_complete"], "confidence_0_1_numeric"].mean())
        if rows["review_complete"].any()
        else None,
        "incomplete_case_ids": rows.loc[~rows["review_complete"], "case_id"].astype(str).tolist(),
    }

    summary_path = out_dir / "review_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    md = [
        "# AeroTrack Review Summary",
        "",
        f"- review file: `{review_csv}`",
        f"- cases: `{summary['case_count']}`",
        f"- complete: `{summary['completed_case_count']}`",
        f"- incomplete: `{summary['incomplete_case_count']}`",
        "",
        "## Expected Label Support",
        "",
    ]
    for key, value in sorted(summary["counts_by_expected_label_supported"].items()):
        md.append(f"- `{key}`: {value}")
    md.extend(["", "## Signal Classes", ""])
    for key, value in sorted(summary["counts_by_signal_class"].items()):
        md.append(f"- `{key}`: {value}")
    md.extend(["", "## Keep For Paper Panel", ""])
    for key, value in sorted(summary["counts_by_keep_for_paper_panel"].items()):
        md.append(f"- `{key}`: {value}")
    if summary["incomplete_case_ids"]:
        md.extend(["", "## Incomplete Cases", ""])
        for case_id in summary["incomplete_case_ids"]:
            md.append(f"- `{case_id}`")
    (out_dir / "review_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    rows.to_csv(out_dir / "review_rows_with_completion.csv", index=False)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize a completed AeroTrack review packet CSV.")
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = summarize_review(args.review_csv, args.out_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
