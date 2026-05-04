from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .manifest import HardCase, manifest_summary


def write_markdown_report(
    *,
    cases: list[HardCase],
    leaderboard: list[Mapping[str, Any]],
    artifact_paths: Mapping[str, str],
    path: str | Path,
) -> Path:
    summary = manifest_summary(cases)
    lines = [
        "# AeroTrack HardCases v0.1 Report",
        "",
        "## Dataset Summary",
        "",
        f"- Cases: {summary['num_cases']}",
        f"- Splits: {summary['counts_by_split']}",
        f"- Case classes: {summary['counts_by_case_class']}",
        "",
        "## Leaderboard",
        "",
    ]
    if leaderboard:
        fields = list(leaderboard[0].keys())
        lines.append("| " + " | ".join(fields) + " |")
        lines.append("| " + " | ".join(["---"] * len(fields)) + " |")
        for row in leaderboard:
            lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    else:
        lines.append("No leaderboard rows were produced.")
    lines.extend(["", "## Artifacts", ""])
    for name, value in artifact_paths.items():
        lines.append(f"- `{name}`: `{value}`")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- v0 scoring is a benchmark harness, not an ecological claim.",
            "- Synthetic injection results must be reported separately from real weak cases.",
            "- Species-level identification is out of scope.",
        ]
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
