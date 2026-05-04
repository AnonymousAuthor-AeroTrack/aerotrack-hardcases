from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rvfm_baseline_event_scores import run_baseline_event_scores
from src.aerotrack.models.rvfm.data import find_npz_shards
from src.aerotrack.models.rvfm.tensorize import RVFMClipTensor, load_npz_shard, load_npz_shard_metadata, save_npz_shard
from src.aerotrack.models.rvfm.train import load_train_config
from src.aerotrack.models.rvfm.transfer import RVFMTransferConfig, run_hardcases_patch_transfer


VARIANTS = ("reflectivity_only", "reflectivity_velocity", "full_current")
DEFAULT_RUN_ROOT = Path("runs/rvfm/layer1_paper_gap_closeout_20260427")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(raw) for key, raw in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _resolve_rooted(path: str | Path) -> Path:
    parsed = Path(path)
    return parsed if parsed.is_absolute() else ROOT / parsed


def _allowed_case_ids(manifest_path: Path | None) -> set[str] | None:
    if manifest_path is None:
        return None
    if manifest_path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {str(row["case_id"]) for row in rows}
    frame = pd.read_csv(manifest_path)
    return {str(case_id) for case_id in frame["case_id"]}


def _channel_indices(channels: Sequence[str], names: Sequence[str]) -> list[int]:
    index = {str(name): idx for idx, name in enumerate(channels)}
    missing = [name for name in names if name not in index]
    if missing:
        raise ValueError(f"missing channels {missing}; available={tuple(channels)}")
    return [index[name] for name in names]


def moment_variant_channel_indices(channels: Sequence[str], variant: str) -> list[int]:
    variant = str(variant)
    if variant == "reflectivity_only":
        return _channel_indices(channels, ("reflectivity_dbz",))
    if variant == "reflectivity_velocity":
        return _channel_indices(channels, ("reflectivity_dbz", "velocity_sin", "velocity_cos"))
    if variant == "full_current":
        return list(range(len(tuple(channels))))
    raise ValueError(f"unknown injection moment variant: {variant}")


def make_injection_moment_variant(
    *,
    source: RVFMClipTensor,
    injected: RVFMClipTensor,
    variant: str,
) -> RVFMClipTensor:
    if tuple(source.data_channels) != tuple(injected.data_channels):
        raise ValueError("source and injected clips must have matching data channels")
    if tuple(source.aux_channels) != tuple(injected.aux_channels):
        raise ValueError("source and injected clips must have matching auxiliary channels")
    if source.x_data.shape != injected.x_data.shape:
        raise ValueError(f"source/injected data shape mismatch: {source.x_data.shape} vs {injected.x_data.shape}")
    variant = str(variant)
    keep = moment_variant_channel_indices(injected.data_channels, variant)

    if variant == "full_current":
        x_data = np.asarray(injected.x_data, dtype=np.float32).copy()
        valid_mask = np.asarray(injected.valid_mask, dtype=bool).copy()
        missing_mask = np.asarray(injected.missing_mask, dtype=bool).copy()
        x_aux = np.asarray(injected.x_aux, dtype=np.float32).copy()
    else:
        x_data = np.asarray(source.x_data, dtype=np.float32).copy()
        valid_mask = np.asarray(source.valid_mask, dtype=bool).copy()
        missing_mask = np.asarray(source.missing_mask, dtype=bool).copy()
        x_aux = np.asarray(source.x_aux, dtype=np.float32).copy()
        for idx in keep:
            x_data[..., idx] = injected.x_data[..., idx]
            valid_mask[..., idx] = injected.valid_mask[..., idx]
            missing_mask[..., idx] = injected.missing_mask[..., idx]

    metadata = dict(injected.metadata)
    metadata["injection_moment_variant"] = variant
    metadata["injection_moment_variant_channels"] = [str(injected.data_channels[idx]) for idx in keep]
    metadata["injection_moment_variant_source_case_id"] = str(
        injected.metadata.get("source_case_id", injected.metadata.get("derived_from_case_id", ""))
    )
    return replace(
        injected,
        x_data=x_data.astype(np.float32),
        x_aux=x_aux.astype(np.float32),
        valid_mask=valid_mask.astype(bool),
        missing_mask=missing_mask.astype(bool),
        truth_mask=None if injected.truth_mask is None else np.asarray(injected.truth_mask, dtype=bool).copy(),
        metadata=metadata,
    )


def _case_id(meta: Mapping[str, Any], fallback: Path) -> str:
    return str(meta.get("case_id", fallback.parent.name))


def _source_case_id(meta: Mapping[str, Any]) -> str:
    return str(meta.get("source_case_id", meta.get("derived_from_case_id", "")) or "")


def _window_key(meta: Mapping[str, Any]) -> str:
    for key in ("source_window_start_index", "window_start_index", "time_start_index", "clip_index"):
        if key in meta:
            return str(meta.get(key))
    return "0"


def _source_index(shards: Sequence[Path]) -> dict[tuple[str, str], Path]:
    index: dict[tuple[str, str], Path] = {}
    for shard in shards:
        meta = load_npz_shard_metadata(shard)
        case_id = _case_id(meta, shard)
        case_class = str(meta.get("case_class", ""))
        if not case_class.startswith("H0_"):
            continue
        keys = {
            (case_id, _window_key(meta)),
            (case_id, str(meta.get("clip_index", 0))),
        }
        for key in keys:
            index.setdefault(key, shard)
    return index


def _link_or_copy(src: Path, dst: Path, *, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def build_variant_shard_roots(
    *,
    shard_root: Path,
    out_root: Path,
    variants: Sequence[str] = VARIANTS,
    allowed_cases: set[str] | None = None,
    copy_h0: bool = False,
) -> dict[str, dict[str, Any]]:
    shards = find_npz_shards(shard_root)
    if not shards:
        raise ValueError(f"no shards found under {shard_root}")
    source_index = _source_index(shards)
    reports: dict[str, dict[str, Any]] = {}
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
        variant_root = out_root / "variant_shards" / str(variant)
        if variant_root.exists():
            shutil.rmtree(variant_root)
        created = 0
        symlinked_h0 = 0
        skipped: list[dict[str, Any]] = []
        for shard in shards:
            meta = load_npz_shard_metadata(shard)
            case_id = _case_id(meta, shard)
            if allowed_cases is not None and case_id not in allowed_cases:
                continue
            rel = shard.relative_to(shard_root)
            dst = variant_root / rel
            case_class = str(meta.get("case_class", ""))
            if case_class.startswith("H0_"):
                _link_or_copy(shard, dst, copy=copy_h0)
                symlinked_h0 += 1
                continue
            if case_class != "H1_SYNTH_INJECTED":
                _link_or_copy(shard, dst, copy=copy_h0)
                continue
            source_id = _source_case_id(meta)
            source_path = source_index.get((source_id, _window_key(meta))) or source_index.get(
                (source_id, str(meta.get("clip_index", 0)))
            )
            if source_path is None:
                skipped.append({"case_id": case_id, "source_case_id": source_id, "reason": "missing_source_clip"})
                continue
            injected = load_npz_shard(shard)
            source = load_npz_shard(source_path)
            variant_clip = make_injection_moment_variant(source=source, injected=injected, variant=str(variant))
            save_npz_shard(variant_clip, dst)
            created += 1
        reports[str(variant)] = {
            "variant_root": str(variant_root),
            "created_h1_variant_shards": int(created),
            "linked_or_copied_h0_shards": int(symlinked_h0),
            "skipped": skipped,
        }
    return reports


def _write_variant_config(*, base_config: Mapping[str, Any], variant_root: Path, out_path: Path) -> Path:
    config = dict(base_config)
    config["shard_root"] = str(variant_root)
    config["transfer_run_dir"] = str(out_path.parent / "selected_transfer")
    config["event_scores"] = str(out_path.parent / "selected_transfer" / "patch_transfer_event_scores.csv")
    config["patch_scores"] = str(out_path.parent / "selected_transfer" / "patch_transfer_patch_scores.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_json_safe(config), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def _selected_rows(
    frame: pd.DataFrame,
    *,
    event_scorer: str,
    target_fpr: float,
) -> pd.DataFrame:
    rows = frame[
        (frame["event_scorer"].astype(str) == str(event_scorer))
        & np.isclose(frame["target_fpr"].astype(float), float(target_fpr))
    ].copy()
    rows["event_alert_bool"] = rows["event_alert"].map(lambda value: str(value).strip().lower() in {"1", "true", "yes", "y"})
    rows["case_label_int"] = rows["case_label"].astype(int)
    return rows


def _split_counts(rows: pd.DataFrame, *, split: str, label: int) -> tuple[int, int]:
    group = rows[(rows["split"].astype(str) == split) & (rows["case_label_int"] == int(label))]
    return int(group["event_alert_bool"].sum()), int(group["case_id"].nunique())


def summarize_injection_moment_ablation(
    *,
    variant_event_tables: Mapping[str, pd.DataFrame],
    event_scorer: str = "large_component_mass_top3",
    target_fpr: float = 0.05,
) -> pd.DataFrame:
    out: list[dict[str, Any]] = []
    for variant, frame in variant_event_tables.items():
        selected = _selected_rows(frame, event_scorer=event_scorer, target_fpr=target_fpr)
        for feature_set, group in selected.groupby("feature_set"):
            train_h0_alerts, train_h0_count = _split_counts(group, split="train", label=0)
            val_h0_alerts, val_h0_count = _split_counts(group, split="validation", label=0)
            test_h0_alerts, test_h0_count = _split_counts(group, split="test", label=0)
            test_h1_alerts, test_h1_count = _split_counts(group, split="test", label=1)
            out.append(
                {
                    "injection_moment_variant": str(variant),
                    "feature_set": str(feature_set),
                    "event_scorer": str(event_scorer),
                    "target_fpr": float(target_fpr),
                    "train_h0_alerts": train_h0_alerts,
                    "train_h0_count": train_h0_count,
                    "validation_h0_alerts": val_h0_alerts,
                    "validation_h0_count": val_h0_count,
                    "test_h0_alerts": test_h0_alerts,
                    "test_h0_count": test_h0_count,
                    "test_h1_alerts": test_h1_alerts,
                    "test_h1_count": test_h1_count,
                    "test_h1_pd": float(test_h1_alerts / test_h1_count) if test_h1_count else None,
                }
            )
    return pd.DataFrame(out).sort_values(["injection_moment_variant", "feature_set"]).reset_index(drop=True)


def run_injection_moment_ablation(
    *,
    config_path: Path,
    out_dir: Path,
    manifest: Path | None = None,
    shard_root_override: Path | None = None,
    model_config_override: Path | None = None,
    checkpoint_override: Path | None = None,
    variants: Sequence[str] = VARIANTS,
    feature_sets: Sequence[str] = ("raw", "raw_rvfm"),
    target_fprs: Sequence[float] = (0.05,),
    event_scorer: str = "large_component_mass_top3",
    transfer_epochs: int = 400,
    copy_h0: bool = False,
    skip_selected: bool = False,
    skip_baselines: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_config = _load_json(config_path)
    if shard_root_override is not None:
        base_config["shard_root"] = str(shard_root_override)
    if model_config_override is not None:
        base_config["model_config"] = str(model_config_override)
    if checkpoint_override is not None:
        base_config["checkpoint"] = str(checkpoint_override)
    shard_root = _resolve_rooted(base_config["shard_root"])
    model_config_path = _resolve_rooted(base_config["model_config"])
    checkpoint = _resolve_rooted(base_config["checkpoint"]) if base_config.get("checkpoint") else None
    allowed_cases = _allowed_case_ids(manifest)
    build_report = build_variant_shard_roots(
        shard_root=shard_root,
        out_root=out_dir,
        variants=variants,
        allowed_cases=allowed_cases,
        copy_h0=copy_h0,
    )
    train_config = load_train_config(model_config_path)
    variant_event_tables: dict[str, pd.DataFrame] = {}
    variant_reports: dict[str, Any] = {}
    for variant in variants:
        variant_root = Path(build_report[str(variant)]["variant_root"])
        variant_dir = out_dir / str(variant)
        variant_config = _write_variant_config(
            base_config=base_config,
            variant_root=variant_root,
            out_path=variant_dir / "variant_config.json",
        )
        frames: list[pd.DataFrame] = []
        selected_report: dict[str, Any] | None = None
        baseline_report: dict[str, Any] | None = None
        if not skip_selected:
            selected_report = run_hardcases_patch_transfer(
                shard_root=variant_root,
                config=train_config,
                checkpoint=checkpoint,
                out_dir=variant_dir / "selected_transfer",
                transfer_config=RVFMTransferConfig(
                    feature_sets=tuple(feature_sets),
                    event_fpr_targets=tuple(float(value) for value in target_fprs),
                    epochs=int(transfer_epochs),
                    apply_data_filter=False,
                ),
            )
            frames.append(pd.read_csv(variant_dir / "selected_transfer/patch_transfer_event_scores.csv"))
        if not skip_baselines:
            baseline_report = run_baseline_event_scores(
                config_path=variant_config,
                out_dir=variant_dir / "tensor_baselines",
                target_fprs=tuple(float(value) for value in target_fprs),
                methods=("fixed_threshold_proxy", "naive_smoother_alpha065"),
                selected_scorer=event_scorer,
            )
            frames.append(pd.read_csv(variant_dir / "tensor_baselines/baseline_event_scores.csv"))
        if frames:
            variant_event_tables[str(variant)] = pd.concat(frames, ignore_index=True)
            variant_event_tables[str(variant)].to_csv(variant_dir / "combined_event_scores.csv", index=False)
        variant_reports[str(variant)] = {
            "variant_config": str(variant_config),
            "selected_report": selected_report,
            "baseline_report": baseline_report,
        }
    summary_table = summarize_injection_moment_ablation(
        variant_event_tables=variant_event_tables,
        event_scorer=event_scorer,
        target_fpr=float(tuple(target_fprs)[0]),
    )
    summary_csv = out_dir / "injection_moment_ablation_summary.csv"
    summary_table.to_csv(summary_csv, index=False)
    report = {
        "config_path": str(config_path),
        "manifest": None if manifest is None else str(manifest),
        "shard_root": str(shard_root),
        "variants": list(variants),
        "feature_sets": list(feature_sets),
        "target_fprs": [float(value) for value in target_fprs],
        "event_scorer": str(event_scorer),
        "variant_build_report": build_report,
        "variant_reports": variant_reports,
        "summary_csv": str(summary_csv),
        "runtime_seconds": float(time.perf_counter() - start),
    }
    (out_dir / "injection_moment_ablation_report.json").write_text(
        json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reflectivity-only / reflectivity+velocity / full injection moment ablations.")
    parser.add_argument("--config", type=Path, default=Path("configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_ROOT / "injection_moment_ablation")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RUN_ROOT / "freeze_leakage_clean/hardcases_prototype_v0_1_manifest.jsonl")
    parser.add_argument("--shard-root", type=Path, default=None)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--variants", default="reflectivity_only,reflectivity_velocity,full_current")
    parser.add_argument("--feature-sets", default="raw,raw_rvfm")
    parser.add_argument("--target-fprs", default="0.05")
    parser.add_argument("--event-scorer", default="large_component_mass_top3")
    parser.add_argument("--transfer-epochs", type=int, default=400)
    parser.add_argument("--copy-h0", action="store_true")
    parser.add_argument("--skip-selected", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args(argv)

    variants = tuple(part.strip() for part in str(args.variants).split(",") if part.strip())
    feature_sets = tuple(part.strip() for part in str(args.feature_sets).split(",") if part.strip())
    target_fprs = tuple(float(part.strip()) for part in str(args.target_fprs).split(",") if part.strip())
    manifest = args.manifest if args.manifest and args.manifest.exists() else None
    report = run_injection_moment_ablation(
        config_path=args.config,
        out_dir=args.out_dir,
        manifest=manifest,
        shard_root_override=args.shard_root,
        model_config_override=args.model_config,
        checkpoint_override=args.checkpoint,
        variants=variants,
        feature_sets=feature_sets,
        target_fprs=target_fprs,
        event_scorer=args.event_scorer,
        transfer_epochs=args.transfer_epochs,
        copy_h0=bool(args.copy_h0),
        skip_selected=bool(args.skip_selected),
        skip_baselines=bool(args.skip_baselines),
    )
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
