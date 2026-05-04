from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.tensorize import RVFMClipTensor, load_npz_shard


PATCH_SCORE_COLUMNS = (
    "feature_set",
    "path",
    "clip_id",
    "clip_index",
    "patch_index",
    "patch_t",
    "patch_sweep",
    "patch_azimuth",
    "patch_range",
    "patch_grid_t",
    "patch_grid_sweep",
    "patch_grid_azimuth",
    "patch_grid_range",
    "case_id",
    "case_class",
    "radar_id",
    "split",
    "source_case_id",
    "label",
    "is_source_control",
    "event_role",
    "score",
)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _filter_events(
    event_scores: Path,
    *,
    feature_set: str,
    scorer: str,
    target_fpr: float,
) -> pd.DataFrame:
    events = pd.read_csv(event_scores)
    required = {
        "feature_set",
        "case_id",
        "case_class",
        "split",
        "event_role",
        "target_fpr",
        "event_scorer",
        "event_score",
        "event_threshold",
        "case_label",
    }
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"{event_scores} missing required columns: {missing}")
    rows = events[
        (events["feature_set"].astype(str) == feature_set)
        & (events["event_scorer"].astype(str) == scorer)
        & np.isclose(events["target_fpr"].astype(float), float(target_fpr))
    ].copy()
    if rows.empty:
        raise ValueError(
            f"no event rows for feature_set={feature_set!r}, scorer={scorer!r}, target_fpr={target_fpr}"
        )
    rows["margin"] = rows["event_score"].astype(float) - rows["event_threshold"].astype(float)
    rows["event_alert"] = rows.get("event_alert", False).map(_coerce_bool)
    return rows


def _take_unique(rows: pd.DataFrame, *, limit: int) -> pd.DataFrame:
    if rows.empty:
        return rows
    return rows.drop_duplicates(subset=["case_id"], keep="first").head(int(limit)).copy()


def select_boundary_cases(
    event_scores: Path,
    *,
    feature_set: str,
    scorer: str,
    target_fpr: float,
    max_per_bucket: int,
) -> pd.DataFrame:
    rows = _filter_events(event_scores, feature_set=feature_set, scorer=scorer, target_fpr=target_fpr)

    source = rows[(rows["case_label"].astype(int) == 0) & (rows["event_role"].astype(str) == "synthetic_source_control")].copy()
    source = source.sort_values(
        by=["event_score", "max_component_patches", "max_component_time_patches"],
        ascending=[False, False, False],
    )
    source = _take_unique(source, limit=max_per_bucket)
    source["selection_bucket"] = "source_control_high"

    ordinary_h0 = rows[(rows["case_label"].astype(int) == 0) & (rows["event_role"].astype(str) == "ordinary_h0")].copy()
    if not ordinary_h0.empty:
        ordinary_h0["near_threshold_rank"] = ordinary_h0["margin"].abs()
        ordinary_h0["clear_first"] = (ordinary_h0["case_class"].astype(str) == "H0_CLEAR").astype(int)
        ordinary_h0 = ordinary_h0.sort_values(
            by=["event_score", "clear_first", "max_component_patches", "near_threshold_rank"],
            ascending=[False, False, False, True],
        )
    ordinary_h0 = _take_unique(ordinary_h0, limit=max_per_bucket)
    ordinary_h0["selection_bucket"] = "ordinary_h0_boundary"

    injected = rows[(rows["case_label"].astype(int) == 1) & (rows["event_role"].astype(str) == "synthetic_injection")].copy()
    if not injected.empty:
        injected["positive_margin_rank"] = np.where(injected["margin"] >= 0.0, injected["margin"], np.inf)
        injected = injected.sort_values(by=["positive_margin_rank", "event_score"], ascending=[True, True])
    injected = _take_unique(injected, limit=max_per_bucket)
    injected["selection_bucket"] = "injected_positive_near_gate"

    selected = pd.concat([source, ordinary_h0, injected], ignore_index=True)
    if selected.empty:
        raise ValueError("no boundary cases selected")
    selected["selection_rank"] = selected.groupby("selection_bucket").cumcount() + 1
    return selected


def _top_patch_rows(
    patch_scores: Path,
    *,
    feature_set: str,
    case_ids: set[str],
    chunksize: int,
) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for chunk in pd.read_csv(patch_scores, usecols=list(PATCH_SCORE_COLUMNS), chunksize=int(chunksize)):
        chunk = chunk[(chunk["feature_set"].astype(str) == feature_set) & (chunk["case_id"].astype(str).isin(case_ids))]
        if chunk.empty:
            continue
        for record in chunk.to_dict(orient="records"):
            case_id = str(record["case_id"])
            score = _safe_float(record.get("score"), default=-float("inf"))
            if case_id not in best or score > _safe_float(best[case_id].get("score"), default=-float("inf")):
                best[case_id] = dict(record)
    missing = sorted(case_ids - set(best))
    if missing:
        raise ValueError(f"no patch-score rows found for selected cases: {missing}")
    return best


def _patch_rows_for_paths(
    patch_scores: Path,
    *,
    feature_set: str,
    paths: set[str],
    chunksize: int,
) -> dict[str, pd.DataFrame]:
    pieces: dict[str, list[pd.DataFrame]] = {path: [] for path in paths}
    for chunk in pd.read_csv(patch_scores, usecols=list(PATCH_SCORE_COLUMNS), chunksize=int(chunksize)):
        chunk = chunk[(chunk["feature_set"].astype(str) == feature_set) & (chunk["path"].astype(str).isin(paths))]
        if chunk.empty:
            continue
        for path, path_rows in chunk.groupby("path"):
            pieces[str(path)].append(path_rows.copy())
    out: dict[str, pd.DataFrame] = {}
    for path, dfs in pieces.items():
        if dfs:
            out[path] = pd.concat(dfs, ignore_index=True)
    missing = sorted(paths - set(out))
    if missing:
        raise ValueError(f"no patch-score rows found for selected shard paths: {missing}")
    return out


def _resolve_shard_path(path_text: str, *, shard_root: Path) -> Path:
    path = Path(path_text)
    candidates = [path]
    if not path.is_absolute():
        candidates.append(ROOT / path)
    candidates.append(shard_root / path.name)
    if path.parent.name:
        candidates.append(shard_root / path.parent.name / path.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"could not resolve shard path {path_text!r} under {shard_root}")


def _channel_index(clip: RVFMClipTensor, name: str) -> int:
    try:
        return tuple(clip.data_channels).index(name)
    except ValueError as exc:
        raise ValueError(f"clip is missing channel {name!r}; available={clip.data_channels}") from exc


def _score_grid(path_rows: pd.DataFrame) -> np.ndarray:
    first = path_rows.iloc[0]
    t_count = int(first.get("patch_grid_t", int(path_rows["patch_t"].max()) + 1))
    a_count = int(first.get("patch_grid_azimuth", int(path_rows["patch_azimuth"].max()) + 1))
    r_count = int(first.get("patch_grid_range", int(path_rows["patch_range"].max()) + 1))
    grid = np.full((t_count, a_count, r_count), np.nan, dtype=np.float32)
    for row in path_rows.itertuples(index=False):
        t = int(getattr(row, "patch_t"))
        a = int(getattr(row, "patch_azimuth"))
        r = int(getattr(row, "patch_range"))
        if 0 <= t < t_count and 0 <= a < a_count and 0 <= r < r_count:
            grid[t, a, r] = float(getattr(row, "score"))
    return grid


def _nanmax_by_time(grid: np.ndarray) -> np.ndarray:
    out = np.zeros((grid.shape[0],), dtype=np.float32)
    for idx in range(grid.shape[0]):
        values = grid[idx]
        finite = np.isfinite(values)
        out[idx] = float(np.nanmax(values)) if finite.any() else 0.0
    return out


def _truth_fraction_by_time(clip: RVFMClipTensor) -> np.ndarray | None:
    if clip.truth_mask is None:
        return None
    truth = np.asarray(clip.truth_mask, dtype=bool)
    if truth.ndim != 4:
        return None
    return truth.mean(axis=(1, 2, 3)).astype(np.float32)


def _denormalized_reflectivity(clip: RVFMClipTensor, time_idx: int) -> np.ndarray:
    ref = clip.x_data[time_idx, 0, :, :, _channel_index(clip, "reflectivity_dbz")]
    return (ref * 20.0 + 10.0).astype(np.float32)


def _velocity_phase(clip: RVFMClipTensor, time_idx: int) -> np.ndarray:
    sin_v = clip.x_data[time_idx, 0, :, :, _channel_index(clip, "velocity_sin")]
    cos_v = clip.x_data[time_idx, 0, :, :, _channel_index(clip, "velocity_cos")]
    return (np.arctan2(sin_v, cos_v) / np.pi).astype(np.float32)


def _draw_patch_rect(ax: Any, *, patch_t: int, patch_a: int, patch_r: int, shape: tuple[int, int, int], grid_shape: tuple[int, int, int]) -> None:
    del patch_t
    from matplotlib.patches import Rectangle

    _, full_a, full_r = shape
    _, grid_a, grid_r = grid_shape
    pa = max(1, full_a // max(1, grid_a))
    pr = max(1, full_r // max(1, grid_r))
    rect = Rectangle((patch_r * pr, patch_a * pa), pr, pa, linewidth=1.6, edgecolor="white", facecolor="none")
    ax.add_patch(rect)


def _write_panel(
    *,
    clip: RVFMClipTensor,
    path_rows: pd.DataFrame,
    event_row: dict[str, Any],
    top_patch: dict[str, Any],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = _score_grid(path_rows)
    patch_t = int(top_patch.get("patch_t", 0))
    patch_a = int(top_patch.get("patch_azimuth", 0))
    patch_r = int(top_patch.get("patch_range", 0))
    t_scale = max(1, clip.x_data.shape[0] // max(1, scores.shape[0]))
    data_t = min(clip.x_data.shape[0] - 1, max(0, patch_t * t_scale))

    ref_dbz = _denormalized_reflectivity(clip, data_t)
    velocity = _velocity_phase(clip, data_t)
    sw = clip.x_data[data_t, 0, :, :, _channel_index(clip, "spectrum_width_log")]
    valid = clip.x_data[data_t, 0, :, :, _channel_index(clip, "valid_mask")]
    truth = None if clip.truth_mask is None else np.asarray(clip.truth_mask[data_t, 0], dtype=bool)
    score_slice = scores[min(patch_t, scores.shape[0] - 1)]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), constrained_layout=True)
    fig.suptitle(
        (
            f"{event_row['selection_bucket']} | {event_row['case_id']} | "
            f"score={_safe_float(event_row.get('event_score')):.6f} "
            f"thr={_safe_float(event_row.get('event_threshold')):.6f} "
            f"margin={_safe_float(event_row.get('margin')):.6f}"
        ),
        fontsize=11,
    )

    im0 = axes[0, 0].imshow(ref_dbz, origin="lower", aspect="auto", cmap="turbo", vmin=-30, vmax=40)
    axes[0, 0].set_title(f"Reflectivity dBZ, t={data_t}")
    _draw_patch_rect(
        axes[0, 0],
        patch_t=patch_t,
        patch_a=patch_a,
        patch_r=patch_r,
        shape=(clip.x_data.shape[0], clip.x_data.shape[2], clip.x_data.shape[3]),
        grid_shape=scores.shape,
    )
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(velocity, origin="lower", aspect="auto", cmap="twilight", vmin=-1, vmax=1)
    axes[0, 1].set_title("Velocity phase V/Nyq")
    _draw_patch_rect(
        axes[0, 1],
        patch_t=patch_t,
        patch_a=patch_a,
        patch_r=patch_r,
        shape=(clip.x_data.shape[0], clip.x_data.shape[2], clip.x_data.shape[3]),
        grid_shape=scores.shape,
    )
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(sw, origin="lower", aspect="auto", cmap="magma")
    axes[0, 2].set_title("Spectrum width log")
    _draw_patch_rect(
        axes[0, 2],
        patch_t=patch_t,
        patch_a=patch_a,
        patch_r=patch_r,
        shape=(clip.x_data.shape[0], clip.x_data.shape[2], clip.x_data.shape[3]),
        grid_shape=scores.shape,
    )
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    score_img = np.ma.masked_invalid(score_slice)
    im3 = axes[1, 0].imshow(score_img, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axes[1, 0].scatter([patch_r], [patch_a], s=70, facecolors="none", edgecolors="white", linewidths=1.5)
    axes[1, 0].set_title(f"Patch scores, token t={patch_t}")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    axes[1, 1].imshow(valid, origin="lower", aspect="auto", cmap="gray", vmin=0, vmax=1)
    if truth is not None:
        overlay = np.ma.masked_where(~truth, truth)
        axes[1, 1].imshow(overlay, origin="lower", aspect="auto", cmap="autumn", alpha=0.6)
        axes[1, 1].set_title("Valid mask + truth overlay")
    else:
        axes[1, 1].set_title("Valid mask")
    _draw_patch_rect(
        axes[1, 1],
        patch_t=patch_t,
        patch_a=patch_a,
        patch_r=patch_r,
        shape=(clip.x_data.shape[0], clip.x_data.shape[2], clip.x_data.shape[3]),
        grid_shape=scores.shape,
    )

    time_score = _nanmax_by_time(scores)
    axes[1, 2].plot(np.arange(time_score.size), time_score, marker="o", label="max patch score")
    patch_threshold = _safe_float(event_row.get("patch_threshold"))
    if math.isfinite(patch_threshold):
        axes[1, 2].axhline(patch_threshold, color="tab:red", linestyle="--", linewidth=1.2, label="patch threshold")
    truth_fraction = _truth_fraction_by_time(clip)
    if truth_fraction is not None and truth_fraction.size:
        truth_x = np.linspace(0, max(0, time_score.size - 1), truth_fraction.size)
        axes[1, 2].plot(truth_x, truth_fraction, color="tab:orange", marker=".", label="truth fraction")
    axes[1, 2].set_ylim(-0.02, 1.05)
    axes[1, 2].set_title("Temporal score trace")
    axes[1, 2].legend(loc="lower right", fontsize=8)

    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]):
        ax.set_xlabel("range bin")
        ax.set_ylabel("azimuth bin")
    axes[1, 2].set_xlabel("patch-time token")
    axes[1, 2].set_ylabel("score / truth fraction")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    cols = (
        "selection_bucket",
        "case_id",
        "case_class",
        "split",
        "event_role",
        "event_score",
        "event_threshold",
        "margin",
        "top_patch_score",
        "panel_path",
    )
    lines = ["|" + "|".join(cols) + "|", "|" + "|".join("---" for _ in cols) + "|"]
    for row in rows:
        values: list[str] = []
        for col in cols:
            value = row.get(col, "")
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def run_event_panel_export(
    *,
    event_scores: Path,
    patch_scores: Path,
    shard_root: Path,
    out_dir: Path,
    feature_set: str,
    scorer: str,
    target_fpr: float,
    max_per_bucket: int,
    chunksize: int,
) -> dict[str, Any]:
    selected = select_boundary_cases(
        event_scores,
        feature_set=feature_set,
        scorer=scorer,
        target_fpr=target_fpr,
        max_per_bucket=max_per_bucket,
    )
    case_ids = set(selected["case_id"].astype(str).tolist())
    top_rows = _top_patch_rows(patch_scores, feature_set=feature_set, case_ids=case_ids, chunksize=chunksize)
    top_paths = {str(row["path"]) for row in top_rows.values()}
    rows_by_path = _patch_rows_for_paths(patch_scores, feature_set=feature_set, paths=top_paths, chunksize=chunksize)

    panel_dir = out_dir / "panels"
    output_rows: list[dict[str, Any]] = []
    for event in selected.to_dict(orient="records"):
        case_id = str(event["case_id"])
        top_patch = top_rows[case_id]
        path_text = str(top_patch["path"])
        shard_path = _resolve_shard_path(path_text, shard_root=shard_root)
        clip = load_npz_shard(shard_path)
        safe_bucket = str(event["selection_bucket"]).replace("/", "_")
        panel_path = panel_dir / f"{safe_bucket}_{case_id}.png"
        _write_panel(
            clip=clip,
            path_rows=rows_by_path[path_text],
            event_row=event,
            top_patch=top_patch,
            out_path=panel_path,
        )
        merged = dict(event)
        merged.update(
            {
                "top_patch_path": str(shard_path),
                "top_patch_clip_id": str(top_patch.get("clip_id", "")),
                "top_patch_score": _safe_float(top_patch.get("score")),
                "top_patch_t": int(top_patch.get("patch_t", 0)),
                "top_patch_azimuth": int(top_patch.get("patch_azimuth", 0)),
                "top_patch_range": int(top_patch.get("patch_range", 0)),
                "panel_path": str(panel_path),
            }
        )
        output_rows.append(merged)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "boundary_cases.csv"
    pd.DataFrame(output_rows).to_csv(csv_path, index=False)

    index_path = out_dir / "event_panel_index.md"
    index = [
        "# RVFM Event Boundary Panels",
        "",
        f"- event_scores: `{event_scores}`",
        f"- patch_scores: `{patch_scores}`",
        f"- feature_set: `{feature_set}`",
        f"- event_scorer: `{scorer}`",
        f"- target_fpr: `{target_fpr}`",
        f"- selected_cases: `{len(output_rows)}`",
        "",
        _markdown_table(output_rows),
        "",
    ]
    index_path.write_text("\n".join(index), encoding="utf-8")

    summary = {
        "boundary_cases_csv": str(csv_path),
        "event_panel_index": str(index_path),
        "panel_dir": str(panel_dir),
        "selected_cases": len(output_rows),
        "buckets": pd.DataFrame(output_rows).groupby("selection_bucket").size().to_dict(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RVFM event-boundary review panels from patch-transfer telemetry.")
    parser.add_argument("--event-scores", type=Path, required=True)
    parser.add_argument("--patch-scores", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--feature-set", default="raw_rvfm")
    parser.add_argument("--scorer", default="large_component_top3_mean")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--max-per-bucket", type=int, default=4)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    summary = run_event_panel_export(
        event_scores=args.event_scores,
        patch_scores=args.patch_scores,
        shard_root=args.shard_root,
        out_dir=args.out_dir,
        feature_set=args.feature_set,
        scorer=args.scorer,
        target_fpr=float(args.target_fpr),
        max_per_bucket=max(1, int(args.max_per_bucket)),
        chunksize=max(1_000, int(args.chunksize)),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
