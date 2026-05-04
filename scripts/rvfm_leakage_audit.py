from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.data import find_npz_shards
from src.aerotrack.models.rvfm.tensorize import load_npz_shard_metadata

RADAR_FILE_RE = re.compile(r"(?P<radar>[A-Z0-9]{4})(?P<date>\d{8})_(?P<time>\d{6})")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"manifest is empty: {path}")
    return records


def _build_manifest_from_config(config_path: Path) -> list[dict[str, Any]]:
    config = _load_json(config_path)
    shard_root = ROOT / str(config["shard_root"])
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for shard in find_npz_shards(shard_root):
        meta = load_npz_shard_metadata(shard)
        grouped[str(meta.get("case_id", Path(shard).parent.name))].append(meta)
    records: list[dict[str, Any]] = []
    for case_id, metas in sorted(grouped.items()):
        first = metas[0]
        local_paths = sorted({str(path) for meta in metas for path in (meta.get("local_paths") or [])})
        source_files = sorted({str(path) for meta in metas for path in (meta.get("source_files") or [])})
        records.append(
            {
                "case_id": case_id,
                "split": str(first.get("split", "unknown")),
                "case_class": str(first.get("case_class", "unknown")),
                "top_level_label": "H1" if str(first.get("case_class", "")).startswith("H1") else "H0",
                "radar_id": str(first.get("radar_id", first.get("site_id", "UNKNOWN"))),
                "source_case_id": str(first.get("source_case_id", first.get("derived_from_case_id", case_id))),
                "derived_from_case_id": first.get("derived_from_case_id"),
                "stressor_type": str(first.get("stressor_type", "none")),
                "local_paths": local_paths,
                "source_files": source_files,
            }
        )
    return records


def _radar_day_keys(record: Mapping[str, Any]) -> set[str]:
    keys: set[str] = set()
    paths = list(record.get("local_paths") or []) + list(record.get("source_files") or [])
    for path in paths:
        match = RADAR_FILE_RE.search(str(path))
        if match:
            keys.add(f"{match.group('radar')}/{match.group('date')}")
    if not keys:
        radar = str(record.get("radar_id", "UNKNOWN"))
        case_id = str(record.get("case_id", ""))
        match = re.search(r"(\d{8})", case_id)
        if match:
            keys.add(f"{radar}/{match.group(1)}")
    return keys


def _issue(severity: str, code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"severity": severity, "code": code, "message": message, "details": _json_safe(details)}


def run_leakage_audit(
    *,
    config_path: Path,
    out_dir: Path,
    manifest_jsonl: Path | None = None,
) -> dict[str, Any]:
    config = _load_json(config_path)
    records = _load_manifest(manifest_jsonl) if manifest_jsonl is not None else _build_manifest_from_config(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    issues: list[dict[str, Any]] = []
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_case[str(record["case_id"])].append(record)
    for case_id, rows in sorted(by_case.items()):
        signatures = {(str(r.get("split")), str(r.get("case_class")), str(r.get("source_case_id"))) for r in rows}
        if len(signatures) > 1:
            issues.append(_issue("error", "duplicate_case_conflict", f"case {case_id} has conflicting manifest rows", signatures=sorted(signatures)))

    split_by_case = {str(record["case_id"]): str(record.get("split", "unknown")) for record in records}
    class_by_case = {str(record["case_id"]): str(record.get("case_class", "unknown")) for record in records}
    for record in records:
        case_id = str(record["case_id"])
        source_case = str(record.get("source_case_id") or record.get("derived_from_case_id") or "")
        if source_case and source_case != case_id and source_case in split_by_case:
            if split_by_case[source_case] != str(record.get("split")):
                issues.append(
                    _issue(
                        "error",
                        "derived_source_cross_split",
                        f"derived case {case_id} and source {source_case} are in different splits",
                        case_id=case_id,
                        case_split=record.get("split"),
                        source_case_id=source_case,
                        source_split=split_by_case[source_case],
                    )
                )

    by_radar_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for key in _radar_day_keys(record):
            by_radar_day[key].append(record)
    cross_split_days: list[dict[str, Any]] = []
    for key, rows in sorted(by_radar_day.items()):
        splits = sorted({str(row.get("split", "unknown")) for row in rows})
        if len(splits) > 1:
            cross_split_days.append(
                {
                    "radar_day": key,
                    "splits": splits,
                    "case_count": len({str(row["case_id"]) for row in rows}),
                    "case_ids": sorted({str(row["case_id"]) for row in rows})[:20],
                }
            )
    if cross_split_days:
        issues.append(
            _issue(
                "prototype_warning",
                "same_radar_day_cross_split",
                "one or more radar-days appear in multiple splits; disclose this for prototype-only reporting",
                groups=cross_split_days,
            )
        )

    boundary_cases_path = ROOT / str(config.get("boundary_cases", ""))
    boundary_ids: set[str] = set()
    boundary_rows = 0
    if boundary_cases_path.exists():
        boundary = pd.read_csv(boundary_cases_path)
        boundary_rows = int(len(boundary))
        if "case_label" in boundary.columns:
            boundary = boundary[boundary["case_label"].astype(int) == 0]
        boundary_ids = set(boundary["case_id"].astype(str).tolist())
        bad = sorted([case_id for case_id in boundary_ids if class_by_case.get(case_id, "").startswith("H1")])
        missing = sorted([case_id for case_id in boundary_ids if case_id not in class_by_case])
        if bad:
            issues.append(_issue("error", "boundary_contains_h1", "boundary H0 file contains H1 cases", case_ids=bad))
        if missing:
            issues.append(_issue("warning", "boundary_not_in_manifest", "boundary cases are not present in frozen manifest", case_ids=missing))
    else:
        issues.append(_issue("warning", "missing_boundary_cases", "configured boundary_cases CSV was not found", path=str(boundary_cases_path)))

    selected = config.get("selected", {})
    scorer_sweep_summary = ROOT / str(config.get("transfer_run_dir", "")) / "boundary_scorer_sweep" / "summary.json"
    selection_uses_test_h1_metric = False
    scorer_sweep_rows = None
    if scorer_sweep_summary.exists():
        sweep = _load_json(scorer_sweep_summary)
        scorer_sweep_rows = sweep.get("num_candidates")
        # The current sweep's selection_score uses test H1 margin/Pd by construction.
        selection_uses_test_h1_metric = True
        issues.append(
            _issue(
                "prototype_warning",
                "selection_uses_test_h1_metric",
                "scorer selection uses test-H1 detection/margin; treat current result as prototype closeout, not blind test performance",
                summary=_display_path(scorer_sweep_summary),
            )
        )

    error_count = sum(1 for issue in issues if issue["severity"] == "error")
    warning_count = sum(1 for issue in issues if issue["severity"] in {"warning", "prototype_warning"})
    summary = {
        "config_path": _display_path(config_path),
        "manifest_jsonl": _display_path(manifest_jsonl) if manifest_jsonl is not None else None,
        "case_count": len(records),
        "boundary_cases_csv": _display_path(boundary_cases_path),
        "boundary_rows": boundary_rows,
        "boundary_h0_case_count": len(boundary_ids),
        "selected": selected,
        "scorer_sweep_rows": scorer_sweep_rows,
        "selection_uses_test_h1_metric": selection_uses_test_h1_metric,
        "issue_count": len(issues),
        "error_count": error_count,
        "warning_count": warning_count,
        "passed_for_prototype_reporting": error_count == 0,
        "issues": issues,
    }
    json_path = out_dir / "leakage_audit_report.json"
    md_path = out_dir / "leakage_audit_report.md"
    json_path.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Layer 1 Leakage and Selection Audit",
        "",
        f"- case_count: {len(records)}",
        f"- boundary_h0_case_count: {len(boundary_ids)}",
        f"- error_count: {error_count}",
        f"- warning_count: {warning_count}",
        f"- passed_for_prototype_reporting: {error_count == 0}",
        "",
        "## Issues",
        "",
    ]
    for issue in issues:
        lines.append(f"- **{issue['severity']} / {issue['code']}**: {issue['message']}")
    if not issues:
        lines.append("- No issues found.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {**summary, "audit_json": _display_path(json_path), "audit_markdown": _display_path(md_path)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit Layer 1 prototype manifest leakage and scorer-selection caveats.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest-jsonl", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = run_leakage_audit(config_path=args.config, out_dir=args.out_dir, manifest_jsonl=args.manifest_jsonl)
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
