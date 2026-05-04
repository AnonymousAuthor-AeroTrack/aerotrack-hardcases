from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from .io import case_bundle_to_json, load_case_bundle
from .downloads import (
    attach_downloaded_paths,
    fetch_case_download_plan,
    plan_case_downloads,
    write_attached_manifest,
    write_case_download_plan,
)
from .legacy import import_legacy_stress_manifest
from .manifest import load_manifest, manifest_summary, validate_manifest, write_manifest_csv, write_manifest_jsonl
from .methods import run_named_method
from .report import write_markdown_report
from .scoring import aggregate_leaderboard, calibrate_thresholds, score_outputs, write_score_artifacts
from .selection import hardcases_from_candidates, load_candidate_csv, stratified_sample, write_insufficiency_report
from .schemas import MethodOutput
from .splits import DEFAULT_SPLIT_COUNTS, freeze_manifest_file


def _parse_targets(values: list[str] | None) -> tuple[float, ...]:
    return tuple(float(v) for v in (values or ["0.01", "0.05", "0.10"]))


def cmd_validate_manifest(args: argparse.Namespace) -> None:
    cases = load_manifest(args.manifest)
    validate_manifest(
        cases,
        require_train_h0=not args.allow_no_train_h0,
        require_runnable_data=args.require_runnable_data,
    )
    print(json.dumps(manifest_summary(cases), indent=2, sort_keys=True))


def cmd_build_manifest(args: argparse.Namespace) -> None:
    candidates = load_candidate_csv(args.candidates)
    try:
        if args.target_counts:
            selected = stratified_sample(candidates, json.loads(args.target_counts), seed=args.seed)
        else:
            selected = candidates
        cases = hardcases_from_candidates(selected, seed=args.seed)
        validate_manifest(cases)
    except Exception as exc:
        if args.insufficiency_report:
            write_insufficiency_report(exc, args.insufficiency_report)
        raise
    write_manifest_jsonl(cases, args.out_jsonl)
    if args.out_csv:
        write_manifest_csv(cases, args.out_csv)
    print(json.dumps(manifest_summary(cases), indent=2, sort_keys=True))


def cmd_build_config_manifest(args: argparse.Namespace) -> None:
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cases = [load_manifest_row(row) for row in payload.get("cases", payload if isinstance(payload, list) else [])]
    validate_manifest(cases, require_train_h0=not args.allow_no_train_h0)
    write_manifest_jsonl(cases, args.out_jsonl)
    if args.out_csv:
        write_manifest_csv(cases, args.out_csv)
    print(json.dumps(manifest_summary(cases), indent=2, sort_keys=True))


def load_manifest_row(row: dict) -> object:
    from .manifest import HardCase

    return HardCase.from_mapping(row)


def cmd_import_legacy(args: argparse.Namespace) -> None:
    cases = import_legacy_stress_manifest(
        args.legacy_manifest,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
        out_gap_report=args.out_gap_report,
    )
    print(json.dumps(manifest_summary(cases), indent=2, sort_keys=True))


def _csv(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(text).split(",") if part.strip())


def cmd_plan_downloads(args: argparse.Namespace) -> None:
    cases = load_manifest(args.manifest)
    plan = plan_case_downloads(
        cases,
        data_root=args.data_root,
        providers=_csv(args.providers),
        nexrad_max_files=args.nexrad_max_files,
        mrms_max_files_per_product=args.mrms_max_files_per_product,
        reserve_gb=args.reserve_gb,
        max_download_gb=args.max_download_gb,
        allow_unknown_size=args.allow_unknown_size,
        resolve_http_sizes=args.resolve_http_sizes,
        timeout_s=args.timeout_s,
        source_only=not args.include_derived,
    )
    plan["source_manifest"] = str(args.manifest)
    write_case_download_plan(plan, args.out_plan)
    print(
        json.dumps(
            {
                "out_plan": str(args.out_plan),
                "num_assets": plan["num_assets"],
                "num_missing_assets": plan["num_missing_assets"],
                "estimated_new_bytes": plan["estimated_new_bytes"],
                "required_with_25pct_margin_bytes": plan["required_with_25pct_margin_bytes"],
                "free_bytes": plan["free_bytes"],
                "available_after_reserve_bytes": plan["available_after_reserve_bytes"],
                "ok_to_download": plan["ok_to_download"],
                "failures": plan["failures"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def cmd_fetch_downloads(args: argparse.Namespace) -> None:
    results = fetch_case_download_plan(
        args.download_plan,
        out_results=args.out_results,
        dry_run=args.dry_run,
        skip_existing=not args.no_skip_existing,
        timeout_s=args.timeout_s,
        require_ok_to_download=not args.allow_unsafe_plan,
    )
    print(
        json.dumps(
            {
                "out_results": str(args.out_results),
                "dry_run": results["dry_run"],
                "num_assets": results["num_assets"],
                "num_downloaded": results["num_downloaded"],
                "num_skipped_existing": results["num_skipped_existing"],
                "num_failed": results["num_failed"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def cmd_attach_downloads(args: argparse.Namespace) -> None:
    cases = load_manifest(args.manifest)
    plan = json.loads(Path(args.download_plan).read_text(encoding="utf-8"))
    attached = attach_downloaded_paths(cases, plan)
    write_attached_manifest(attached, out_jsonl=args.out_jsonl, out_csv=args.out_csv)
    print(json.dumps(manifest_summary(attached), indent=2, sort_keys=True))


def _default_v0_targets() -> dict[str, int]:
    return {
        "H1_REAL_STRONG": 8,
        "H1_REAL_WEAK": 8,
        "H1_STRESSED_REAL": 8,
        "H1_SYNTH_INJECTED": 12,
        "MIXED_PRECIP_BIO": 6,
        "DAYTIME_INSECT": 6,
        "H0_CLEAR": 10,
        "H0_PRECIP": 6,
        "H0_CLUTTER_AP": 4,
        "U_AMBIG": 4,
    }


def _case_priority(case) -> tuple[int, str]:
    stressor_priority = {
        "dropout": 0,
        "attenuation": 1,
        "sector_mask": 2,
        "none": 3,
    }
    return (stressor_priority.get(case.stressor_type, 9), case.case_id)


def cmd_combine_manifests(args: argparse.Namespace) -> None:
    targets = json.loads(Path(args.targets).read_text(encoding="utf-8")) if args.targets else _default_v0_targets()
    all_cases = []
    for path in args.manifests:
        all_cases.extend(load_manifest(path))
    selected = []
    for case_class, target in targets.items():
        bucket = [case for case in all_cases if case.case_class == case_class]
        bucket.sort(key=_case_priority)
        if len(bucket) < int(target):
            raise ValueError(f"not enough cases for {case_class}: {len(bucket)} < {target}")
        selected.extend(bucket[: int(target)])
    selected.sort(key=lambda case: (case.split, case.case_class, case.radar_id, case.case_id))
    validate_manifest(selected)
    write_manifest_jsonl(selected, args.out_jsonl)
    if args.out_csv:
        write_manifest_csv(selected, args.out_csv)
    print(json.dumps(manifest_summary(selected), indent=2, sort_keys=True))


def _split_counts(text: str | None) -> dict[str, int]:
    if not text:
        return dict(DEFAULT_SPLIT_COUNTS)
    raw = json.loads(text)
    return {str(key): int(value) for key, value in raw.items()}


def cmd_freeze_splits(args: argparse.Namespace) -> None:
    frozen = freeze_manifest_file(
        args.manifest,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
        out_report=args.out_report,
        split_counts=_split_counts(args.split_counts),
        beam_width=args.beam_width,
    )
    print(json.dumps(manifest_summary(frozen), indent=2, sort_keys=True))


def cmd_write_case_json(args: argparse.Namespace) -> None:
    cases = {case.case_id: case for case in load_manifest(args.manifest)}
    bundle = load_case_bundle(
        cases[args.case_id],
        max_files=args.max_files,
        max_times=args.max_times,
        max_azimuth=args.max_azimuth,
        max_range=args.max_range,
        azimuth_stride=args.azimuth_stride,
        range_stride=args.range_stride,
    )
    case_bundle_to_json(bundle, args.output)
    print(json.dumps({"case_id": args.case_id, "output": str(args.output)}, sort_keys=True))


def cmd_run_baselines(args: argparse.Namespace) -> None:
    cases = load_manifest(args.manifest)
    methods = args.methods or ["fixed_threshold", "scan_local", "naive_smoother", "aerotrack_current"]
    if args.max_cases is not None:
        cases = cases[: max(1, int(args.max_cases))]
    out_root = Path(args.output_dir)
    rows = []
    for case in cases:
        bundle = load_case_bundle(
            case,
            max_files=args.max_files,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )
        truth = bundle.masks.get("truth_bio")
        if truth is not None:
            truth_path = out_root / "_truth" / case.case_id / "cell_mask.npz"
            truth_path.parent.mkdir(parents=True, exist_ok=True)
            import numpy as np

            np.savez_compressed(truth_path, cell_mask=truth)
        for method in methods:
            output = run_named_method(method, bundle)
            path = out_root / method / f"{case.case_id}.npz"
            output.save_npz(path)
            rows.append({"case_id": case.case_id, "method": method, "output": str(path)})
    print(json.dumps({"num_outputs": len(rows), "outputs": rows[:20]}, indent=2, sort_keys=True))


def cmd_run_external(args: argparse.Namespace) -> None:
    cases = load_manifest(args.manifest)
    selected = [case for case in cases if args.case_id is None or case.case_id == args.case_id]
    if args.max_cases is not None:
        selected = selected[: max(1, int(args.max_cases))]
    if args.case_id is not None and not selected:
        raise ValueError(f"case_id {args.case_id!r} was not found in {args.manifest}")
    out_root = Path(args.output_dir)
    case_json_dir = out_root / "_case_json"
    rows = []
    for case in selected:
        bundle = load_case_bundle(
            case,
            max_files=args.max_files,
            max_times=args.max_times,
            max_azimuth=args.max_azimuth,
            max_range=args.max_range,
            azimuth_stride=args.azimuth_stride,
            range_stride=args.range_stride,
        )
        case_json = case_json_dir / f"{case.case_id}.json"
        method_output = out_root / args.method_name / f"{case.case_id}.npz"
        case_bundle_to_json(bundle, case_json)
        command = args.command.format(case_json=str(case_json), output=str(method_output), case_id=case.case_id)
        proc = subprocess.run(shlex.split(command), check=False, capture_output=True, text=True)
        rows.append(
            {
                "case_id": case.case_id,
                "method": args.method_name,
                "case_json": str(case_json),
                "output": str(method_output),
                "returncode": proc.returncode,
                "stdout": proc.stdout[-1000:],
                "stderr": proc.stderr[-1000:],
            }
        )
        if proc.returncode != 0:
            raise RuntimeError(f"external method failed for {case.case_id}: {proc.stderr[-1000:]}")
    print(json.dumps({"num_outputs": len(rows), "outputs": rows}, indent=2, sort_keys=True))


def _load_outputs(cases: list, methods: list[str], root: str | Path) -> dict[str, dict[str, MethodOutput]]:
    out: dict[str, dict[str, MethodOutput]] = {}
    root_path = Path(root)
    for case in cases:
        by_method: dict[str, MethodOutput] = {}
        for method in methods:
            path = root_path / method / f"{case.case_id}.npz"
            if path.exists():
                by_method[method] = MethodOutput.load_npz(path)
        if by_method:
            out[case.case_id] = by_method
    return out


def cmd_aggregate_results(args: argparse.Namespace) -> None:
    cases = load_manifest(args.manifest)
    methods = args.methods or ["fixed_threshold", "scan_local", "naive_smoother", "aerotrack_current"]
    outputs = _load_outputs(cases, methods, args.outputs_root)
    thresholds = calibrate_thresholds(cases, outputs, fpr_targets=_parse_targets(args.fpr_targets))
    rows = score_outputs(cases, outputs, thresholds, truth_root=args.truth_root or Path(args.outputs_root) / "_truth")
    leaderboard = aggregate_leaderboard(rows, split=args.leaderboard_split, target_fpr=0.05)
    artifacts = write_score_artifacts(rows, thresholds, args.out_dir, leaderboard=leaderboard)
    report = write_markdown_report(
        cases=cases,
        leaderboard=leaderboard,
        artifact_paths=artifacts,
        path=Path(args.out_dir) / "benchmark_v0_report.md",
    )
    artifacts["report_md"] = str(report)
    print(json.dumps({"summary": manifest_summary(cases), "artifacts": artifacts}, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aerotrack-hardcases")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-manifest")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--allow-no-train-h0", action="store_true")
    validate.add_argument("--require-runnable-data", action="store_true")
    validate.set_defaults(func=cmd_validate_manifest)

    build = sub.add_parser("build-manifest")
    build.add_argument("--candidates", required=True)
    build.add_argument("--out-jsonl", required=True)
    build.add_argument("--out-csv")
    build.add_argument("--target-counts", help="JSON object of case class counts")
    build.add_argument("--seed", type=int, default=20260424)
    build.add_argument("--insufficiency-report")
    build.set_defaults(func=cmd_build_manifest)

    build_config = sub.add_parser("build-config-manifest")
    build_config.add_argument("--config", required=True)
    build_config.add_argument("--out-jsonl", required=True)
    build_config.add_argument("--out-csv")
    build_config.add_argument("--allow-no-train-h0", action="store_true")
    build_config.set_defaults(func=cmd_build_config_manifest)

    legacy = sub.add_parser("import-legacy-stress")
    legacy.add_argument("--legacy-manifest", required=True)
    legacy.add_argument("--out-jsonl", required=True)
    legacy.add_argument("--out-csv")
    legacy.add_argument("--out-gap-report")
    legacy.set_defaults(func=cmd_import_legacy)

    plan_downloads = sub.add_parser("plan-downloads")
    plan_downloads.add_argument("--manifest", required=True)
    plan_downloads.add_argument("--data-root", default="data/aerotrack")
    plan_downloads.add_argument("--out-plan", required=True)
    plan_downloads.add_argument("--providers", default="nexrad,mrms")
    plan_downloads.add_argument("--nexrad-max-files", type=int, default=24)
    plan_downloads.add_argument("--mrms-max-files-per-product", type=int, default=2)
    plan_downloads.add_argument("--reserve-gb", type=float, default=25.0)
    plan_downloads.add_argument("--max-download-gb", type=float, default=250.0)
    plan_downloads.add_argument("--allow-unknown-size", action="store_true")
    plan_downloads.add_argument("--resolve-http-sizes", action="store_true")
    plan_downloads.add_argument("--include-derived", action="store_true")
    plan_downloads.add_argument("--timeout-s", type=float, default=30.0)
    plan_downloads.set_defaults(func=cmd_plan_downloads)

    fetch_downloads = sub.add_parser("fetch-downloads")
    fetch_downloads.add_argument("--download-plan", required=True)
    fetch_downloads.add_argument("--out-results", required=True)
    fetch_downloads.add_argument("--dry-run", action="store_true")
    fetch_downloads.add_argument("--no-skip-existing", action="store_true")
    fetch_downloads.add_argument("--timeout-s", type=float, default=120.0)
    fetch_downloads.add_argument("--allow-unsafe-plan", action="store_true")
    fetch_downloads.set_defaults(func=cmd_fetch_downloads)

    attach = sub.add_parser("attach-downloads")
    attach.add_argument("--manifest", required=True)
    attach.add_argument("--download-plan", required=True)
    attach.add_argument("--out-jsonl", required=True)
    attach.add_argument("--out-csv")
    attach.set_defaults(func=cmd_attach_downloads)

    combine = sub.add_parser("combine-manifests")
    combine.add_argument("--manifests", nargs="+", required=True)
    combine.add_argument("--out-jsonl", required=True)
    combine.add_argument("--out-csv")
    combine.add_argument("--targets")
    combine.set_defaults(func=cmd_combine_manifests)

    freeze = sub.add_parser("freeze-splits")
    freeze.add_argument("--manifest", required=True)
    freeze.add_argument("--out-jsonl", required=True)
    freeze.add_argument("--out-csv")
    freeze.add_argument("--out-report")
    freeze.add_argument("--split-counts", help='JSON object, default {"train":28,"validation":18,"test":26}')
    freeze.add_argument("--beam-width", type=int, default=50)
    freeze.set_defaults(func=cmd_freeze_splits)

    case_json = sub.add_parser("write-case-json")
    case_json.add_argument("--manifest", required=True)
    case_json.add_argument("--case-id", required=True)
    case_json.add_argument("--output", required=True)
    case_json.add_argument("--max-files", type=int)
    case_json.add_argument("--max-times", type=int)
    case_json.add_argument("--max-azimuth", type=int)
    case_json.add_argument("--max-range", type=int)
    case_json.add_argument("--azimuth-stride", type=int, default=1)
    case_json.add_argument("--range-stride", type=int, default=1)
    case_json.set_defaults(func=cmd_write_case_json)

    run = sub.add_parser("run-baselines")
    run.add_argument("--manifest", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--methods", nargs="*")
    run.add_argument("--max-cases", type=int)
    run.add_argument("--max-files", type=int)
    run.add_argument("--max-times", type=int)
    run.add_argument("--max-azimuth", type=int)
    run.add_argument("--max-range", type=int)
    run.add_argument("--azimuth-stride", type=int, default=1)
    run.add_argument("--range-stride", type=int, default=1)
    run.set_defaults(func=cmd_run_baselines)

    external = sub.add_parser("run-external")
    external.add_argument("--manifest", required=True)
    external.add_argument("--method-name", required=True)
    external.add_argument("--output-dir", required=True)
    external.add_argument("--command", required=True, help="Command template using {case_json}, {output}, and {case_id}")
    external.add_argument("--case-id")
    external.add_argument("--max-cases", type=int)
    external.add_argument("--max-files", type=int)
    external.add_argument("--max-times", type=int)
    external.add_argument("--max-azimuth", type=int)
    external.add_argument("--max-range", type=int)
    external.add_argument("--azimuth-stride", type=int, default=1)
    external.add_argument("--range-stride", type=int, default=1)
    external.set_defaults(func=cmd_run_external)

    aggregate = sub.add_parser("aggregate-results")
    aggregate.add_argument("--manifest", required=True)
    aggregate.add_argument("--outputs-root", required=True)
    aggregate.add_argument("--out-dir", required=True)
    aggregate.add_argument("--methods", nargs="*")
    aggregate.add_argument("--fpr-targets", nargs="*")
    aggregate.add_argument("--truth-root")
    aggregate.add_argument("--leaderboard-split", default="test")
    aggregate.set_defaults(func=cmd_aggregate_results)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
