from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch.utils.data import DataLoader

from .config import RVFMModelConfig
from .data import RVFMNPZShardDataset, filter_npz_shards_by_metadata, filter_npz_shards_by_quality, find_npz_shards
from .losses import (
    masked_patch_channel_mse_loss,
    masked_patch_channel_valid_counts,
    masked_patch_mse_loss,
    reshape_patch_channels,
    temporal_persistence_patches,
)
from .model import RadarVideoMaskedAutoencoder
from .next_volume import RadarVideoNextVolumePredictor
from .patch_embed import patchify_5d
from .runtime import RVFMRuntimeConfig, autocast_context, move_batch_to_device, resolve_device, select_amp_dtype
from .tensorize import DATA_CHANNELS
from .train import RVFMTrainConfig


def _load_model(
    checkpoint: str | Path,
    *,
    model_config: RVFMModelConfig,
    device: torch.device,
) -> RadarVideoMaskedAutoencoder:
    model = RadarVideoMaskedAutoencoder(model_config).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state)
    model.eval()
    return model


def _load_next_model(
    checkpoint: str | Path,
    *,
    model_config: RVFMModelConfig,
    device: torch.device,
) -> RadarVideoNextVolumePredictor:
    model = RadarVideoNextVolumePredictor(model_config).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state)
    model.eval()
    return model


def _select_shards(
    shard_root: str | Path,
    splits: Iterable[str] | None = None,
    *,
    data_filter: object | None = None,
) -> tuple[Path, ...]:
    shards = find_npz_shards(shard_root)
    if splits is not None:
        shards = filter_npz_shards_by_metadata(shards, splits=splits)
    before_quality_filter = len(shards)
    if data_filter is not None and getattr(data_filter, "enabled", False):
        shards = filter_npz_shards_by_quality(shards, data_filter)  # type: ignore[arg-type]
    if not shards:
        split_text = "all splits" if splits is None else ",".join(str(split) for split in splits)
        detail = ""
        if data_filter is not None and getattr(data_filter, "enabled", False):
            detail = f" after quality filtering {before_quality_filter} candidate shard(s)"
        raise ValueError(f"no RVFM NPZ shards found for {split_text} under {shard_root}{detail}")
    return shards


def _channel_names(data_channels: int) -> list[str]:
    if int(data_channels) == len(DATA_CHANNELS):
        return list(DATA_CHANNELS)
    return [f"channel_{idx:02d}" for idx in range(int(data_channels))]


def _tensor_channel_dict(values: torch.Tensor, channel_names: list[str]) -> dict[str, float]:
    values_cpu = values.detach().float().cpu().tolist()
    return {name: float(values_cpu[idx]) for idx, name in enumerate(channel_names)}


def _string_list(raw_batch: Mapping[str, Any], key: str) -> list[str]:
    value = raw_batch.get(key, ())
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _masked_mean_channel(
    patches: torch.Tensor,
    mask: torch.Tensor,
    *,
    data_channels: int,
    channel_index: int,
) -> float | None:
    channel_values = reshape_patch_channels(patches, data_channels)[..., int(channel_index)]
    weights = mask.to(dtype=channel_values.dtype).reshape(mask.shape[0], mask.shape[1], 1)
    denom = weights.sum() * channel_values.shape[-1]
    if float(denom.detach().cpu()) <= 0.0:
        return None
    return float(((channel_values * weights).sum() / denom).detach().cpu())


def _masked_fraction(
    patches: torch.Tensor,
    mask: torch.Tensor,
    *,
    data_channels: int,
) -> float | None:
    values = reshape_patch_channels(patches, data_channels).float()
    weights = mask.float().reshape(mask.shape[0], mask.shape[1], 1, 1)
    denom = weights.sum() * values.shape[-2] * values.shape[-1]
    if float(denom.detach().cpu()) <= 0.0:
        return None
    return float(((values * weights).sum() / denom).detach().cpu())


def _ratio_dict(numerator: dict[str, float], denominator: dict[str, float]) -> dict[str, float | None]:
    return {
        key: None if denominator.get(key) is None or denominator[key] <= 0.0 else numerator[key] / denominator[key]
        for key in numerator
    }


def _aggregate_channel_losses(rows: list[dict[str, Any]], method: str) -> dict[str, float]:
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}
    for row in rows:
        losses = row.get("channel_losses", {}).get(method, {})
        valid_counts = row.get("channel_valid_counts", {})
        for channel, value in losses.items():
            count = float(valid_counts.get(channel, 0.0))
            if count <= 0.0:
                continue
            sums[channel] = sums.get(channel, 0.0) + float(value) * count
            counts[channel] = counts.get(channel, 0.0) + count
    return {channel: sums[channel] / counts[channel] for channel in sorted(sums) if counts[channel] > 0.0}


def _group_summary(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        values = row.get(key, ["unknown"])
        label = str(values[0] if values else "unknown")
        grouped.setdefault(label, []).append(row)
    summary: dict[str, dict[str, float]] = {}
    for label, label_rows in sorted(grouped.items()):
        model = sum(float(row["model_loss"]) for row in label_rows) / len(label_rows)
        persistence = sum(float(row["persistence_baseline_loss"]) for row in label_rows) / len(label_rows)
        zero = sum(float(row["zero_baseline_loss"]) for row in label_rows) / len(label_rows)
        summary[label] = {
            "num_batches": float(len(label_rows)),
            "model_loss": model,
            "zero_baseline_loss": zero,
            "persistence_baseline_loss": persistence,
            "model_over_persistence_baseline": model / persistence if persistence > 0.0 else float("nan"),
            "model_over_zero_baseline": model / zero if zero > 0.0 else float("nan"),
        }
    return summary


def _loss_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "num_batches": 0.0,
            "model_loss": float("nan"),
            "zero_baseline_loss": float("nan"),
            "persistence_baseline_loss": float("nan"),
            "model_over_zero_baseline": float("nan"),
            "model_over_persistence_baseline": float("nan"),
        }
    model = sum(float(row["model_loss"]) for row in rows) / len(rows)
    persistence = sum(float(row["persistence_baseline_loss"]) for row in rows) / len(rows)
    zero = sum(float(row["zero_baseline_loss"]) for row in rows) / len(rows)
    return {
        "num_batches": float(len(rows)),
        "model_loss": model,
        "zero_baseline_loss": zero,
        "persistence_baseline_loss": persistence,
        "model_over_zero_baseline": model / zero if zero > 0.0 else float("nan"),
        "model_over_persistence_baseline": model / persistence if persistence > 0.0 else float("nan"),
    }


def _subset_summaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    high_valid = [row for row in rows if float(row.get("masked_valid_fraction") or 0.0) >= 0.8]
    sparse = [row for row in rows if float(row.get("masked_valid_fraction") or 0.0) < 0.8]
    non_h0_clear = [row for row in rows if (row.get("case_classes") or ["unknown"])[0] != "H0_CLEAR"]
    return {
        "all": _loss_summary(rows),
        "high_valid_fraction_ge_0.8": _loss_summary(high_valid),
        "sparse_valid_fraction_lt_0.8": _loss_summary(sparse),
        "excluding_h0_clear": _loss_summary(non_h0_clear),
    }


def evaluate_reconstruction(
    *,
    shard_root: str | Path,
    checkpoint: str | Path,
    config: RVFMTrainConfig,
    out_dir: str | Path | None = None,
    max_batches: int | None = None,
    splits: Iterable[str] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(int(config.seed))
    device = resolve_device(config.runtime.device)
    shards = _select_shards(shard_root, splits=splits)
    dataset = RVFMNPZShardDataset(shards)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(config.runtime.batch_size)),
        shuffle=False,
        num_workers=max(0, int(config.runtime.num_workers)),
        pin_memory=bool(config.runtime.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    model = _load_model(checkpoint, model_config=config.model, device=device)
    amp_dtype = select_amp_dtype(device, config.runtime.precision)
    rows: list[dict[str, Any]] = []
    data_channel_count = int(config.model.data_channels)
    channel_names = _channel_names(data_channel_count)
    valid_mask_channel_index = channel_names.index("valid_mask") if "valid_mask" in channel_names else None

    with torch.no_grad():
        for batch_idx, raw_batch in enumerate(loader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            batch = move_batch_to_device(
                {
                    key: value
                    for key, value in raw_batch.items()
                    if key in {"x_data", "x_aux", "valid_mask", "missing_mask"}
                },
                device,
            )
            with autocast_context(device, config.runtime.precision):
                output = model(batch["x_data"], batch["x_aux"], valid_mask=batch["valid_mask"])
                model_loss = masked_patch_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                zero_loss = masked_patch_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                persistence_pred = temporal_persistence_patches(batch["x_data"], config.model)
                persistence_loss = masked_patch_mse_loss(
                    persistence_pred,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                model_channel_loss = masked_patch_channel_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    data_channels=data_channel_count,
                    valid_patches=output.valid_patches,
                )
                zero_channel_loss = masked_patch_channel_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    data_channels=data_channel_count,
                    valid_patches=output.valid_patches,
                )
                persistence_channel_loss = masked_patch_channel_mse_loss(
                    persistence_pred,
                    output.target,
                    output.mask,
                    data_channels=data_channel_count,
                    valid_patches=output.valid_patches,
                )
                channel_valid_counts = masked_patch_channel_valid_counts(
                    output.mask,
                    output.valid_patches,
                    data_channels=data_channel_count,
                )
                missing_patches = patchify_5d(
                    batch["missing_mask"].to(dtype=batch["x_data"].dtype),
                    config.model.patch,
                ).patches
                masked_missing_fraction = _masked_fraction(
                    missing_patches,
                    output.mask,
                    data_channels=data_channel_count,
                )
                masked_valid_fraction = _masked_fraction(
                    output.valid_patches,
                    output.mask,
                    data_channels=data_channel_count,
                )
                masked_valid_signal_mean = (
                    None
                    if valid_mask_channel_index is None
                    else _masked_mean_channel(
                        output.target,
                        output.mask,
                        data_channels=data_channel_count,
                        channel_index=valid_mask_channel_index,
                    )
                )
            model_channel_dict = _tensor_channel_dict(model_channel_loss, channel_names)
            zero_channel_dict = _tensor_channel_dict(zero_channel_loss, channel_names)
            persistence_channel_dict = _tensor_channel_dict(persistence_channel_loss, channel_names)
            channel_count_dict = _tensor_channel_dict(channel_valid_counts, channel_names)
            rows.append(
                {
                    "batch_index": batch_idx,
                    "case_ids": _string_list(raw_batch, "case_id"),
                    "case_classes": _string_list(raw_batch, "case_class"),
                    "radar_ids": _string_list(raw_batch, "radar_id"),
                    "splits": _string_list(raw_batch, "split"),
                    "paths": _string_list(raw_batch, "path"),
                    "model_loss": float(model_loss.detach().cpu()),
                    "zero_baseline_loss": float(zero_loss.detach().cpu()),
                    "persistence_baseline_loss": float(persistence_loss.detach().cpu()),
                    "model_over_zero_baseline": (
                        None
                        if float(zero_loss.detach().cpu()) <= 0.0
                        else float(model_loss.detach().cpu()) / float(zero_loss.detach().cpu())
                    ),
                    "model_over_persistence_baseline": (
                        None
                        if float(persistence_loss.detach().cpu()) <= 0.0
                        else float(model_loss.detach().cpu()) / float(persistence_loss.detach().cpu())
                    ),
                    "masked_valid_fraction": masked_valid_fraction,
                    "masked_missing_fraction": masked_missing_fraction,
                    "masked_valid_signal_mean": masked_valid_signal_mean,
                    "channel_valid_counts": channel_count_dict,
                    "channel_losses": {
                        "model": model_channel_dict,
                        "zero": zero_channel_dict,
                        "persistence": persistence_channel_dict,
                        "model_over_zero": _ratio_dict(model_channel_dict, zero_channel_dict),
                        "model_over_persistence": _ratio_dict(model_channel_dict, persistence_channel_dict),
                    },
                }
            )

    def mean_value(key: str) -> float | None:
        if not rows:
            return None
        return float(sum(row[key] for row in rows) / len(rows))

    model_loss = mean_value("model_loss")
    zero_loss = mean_value("zero_baseline_loss")
    persistence_loss = mean_value("persistence_baseline_loss")
    channel_model = _aggregate_channel_losses(rows, "model")
    channel_zero = _aggregate_channel_losses(rows, "zero")
    channel_persistence = _aggregate_channel_losses(rows, "persistence")
    result = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "num_shards": len(shards),
        "splits": None if splits is None else [str(split) for split in splits],
        "num_batches": len(rows),
        "model_loss": model_loss,
        "zero_baseline_loss": zero_loss,
        "persistence_baseline_loss": persistence_loss,
        "model_over_zero_baseline": None if not model_loss or not zero_loss else model_loss / zero_loss,
        "model_over_persistence_baseline": (
            None if not model_loss or not persistence_loss else model_loss / persistence_loss
        ),
        "channel_losses": {
            "model": channel_model,
            "zero": channel_zero,
            "persistence": channel_persistence,
            "model_over_zero": _ratio_dict(channel_model, channel_zero),
            "model_over_persistence": _ratio_dict(channel_model, channel_persistence),
        },
        "by_case_class": _group_summary(rows, "case_classes"),
        "by_radar_id": _group_summary(rows, "radar_ids"),
        "subsets": _subset_summaries(rows),
        "batches": rows,
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "reconstruction_metrics.json").write_text(
            json.dumps(result, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return result


def evaluate_next_volume(
    *,
    shard_root: str | Path,
    checkpoint: str | Path,
    config: RVFMTrainConfig,
    out_dir: str | Path | None = None,
    max_batches: int | None = None,
    splits: Iterable[str] | None = None,
    residual_scale: float = 1.0,
) -> dict[str, Any]:
    torch.manual_seed(int(config.seed))
    device = resolve_device(config.runtime.device)
    shards = _select_shards(shard_root, splits=splits, data_filter=config.data_filter)
    dataset = RVFMNPZShardDataset(shards)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(config.runtime.batch_size)),
        shuffle=False,
        num_workers=max(0, int(config.runtime.num_workers)),
        pin_memory=bool(config.runtime.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    model = _load_next_model(checkpoint, model_config=config.model, device=device)
    amp_dtype = select_amp_dtype(device, config.runtime.precision)
    rows: list[dict[str, Any]] = []
    data_channel_count = int(config.model.data_channels)
    channel_names = _channel_names(data_channel_count)
    valid_mask_channel_index = channel_names.index("valid_mask") if "valid_mask" in channel_names else None

    with torch.no_grad():
        for batch_idx, raw_batch in enumerate(loader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            batch = move_batch_to_device(
                {
                    key: value
                    for key, value in raw_batch.items()
                    if key in {"x_data", "x_aux", "valid_mask", "missing_mask"}
                },
                device,
            )
            with autocast_context(device, config.runtime.precision):
                output = model(batch["x_data"], batch["x_aux"], valid_mask=batch["valid_mask"])
                pred = output.forecast_base + float(residual_scale) * (output.pred - output.forecast_base)
                model_loss = masked_patch_mse_loss(
                    pred,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                zero_loss = masked_patch_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                persistence_loss = masked_patch_mse_loss(
                    output.persistence,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                model_channel_loss = masked_patch_channel_mse_loss(
                    pred,
                    output.target,
                    output.mask,
                    data_channels=data_channel_count,
                    valid_patches=output.valid_patches,
                )
                zero_channel_loss = masked_patch_channel_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    data_channels=data_channel_count,
                    valid_patches=output.valid_patches,
                )
                persistence_channel_loss = masked_patch_channel_mse_loss(
                    output.persistence,
                    output.target,
                    output.mask,
                    data_channels=data_channel_count,
                    valid_patches=output.valid_patches,
                )
                channel_valid_counts = masked_patch_channel_valid_counts(
                    output.mask,
                    output.valid_patches,
                    data_channels=data_channel_count,
                )
                missing_patches = patchify_5d(
                    batch["missing_mask"][:, -1:].to(dtype=batch["x_data"].dtype),
                    config.model.patch,
                ).patches
                target_missing_fraction = _masked_fraction(
                    missing_patches,
                    output.mask,
                    data_channels=data_channel_count,
                )
                target_valid_fraction = _masked_fraction(
                    output.valid_patches,
                    output.mask,
                    data_channels=data_channel_count,
                )
                target_valid_signal_mean = (
                    None
                    if valid_mask_channel_index is None
                    else _masked_mean_channel(
                        output.target,
                        output.mask,
                        data_channels=data_channel_count,
                        channel_index=valid_mask_channel_index,
                    )
                )
            model_channel_dict = _tensor_channel_dict(model_channel_loss, channel_names)
            zero_channel_dict = _tensor_channel_dict(zero_channel_loss, channel_names)
            persistence_channel_dict = _tensor_channel_dict(persistence_channel_loss, channel_names)
            channel_count_dict = _tensor_channel_dict(channel_valid_counts, channel_names)
            rows.append(
                {
                    "batch_index": batch_idx,
                    "case_ids": _string_list(raw_batch, "case_id"),
                    "case_classes": _string_list(raw_batch, "case_class"),
                    "radar_ids": _string_list(raw_batch, "radar_id"),
                    "splits": _string_list(raw_batch, "split"),
                    "paths": _string_list(raw_batch, "path"),
                    "model_loss": float(model_loss.detach().cpu()),
                    "zero_baseline_loss": float(zero_loss.detach().cpu()),
                    "persistence_baseline_loss": float(persistence_loss.detach().cpu()),
                    "model_over_zero_baseline": (
                        None
                        if float(zero_loss.detach().cpu()) <= 0.0
                        else float(model_loss.detach().cpu()) / float(zero_loss.detach().cpu())
                    ),
                    "model_over_persistence_baseline": (
                        None
                        if float(persistence_loss.detach().cpu()) <= 0.0
                        else float(model_loss.detach().cpu()) / float(persistence_loss.detach().cpu())
                    ),
                    "masked_valid_fraction": target_valid_fraction,
                    "target_valid_fraction": target_valid_fraction,
                    "target_missing_fraction": target_missing_fraction,
                    "target_valid_signal_mean": target_valid_signal_mean,
                    "channel_valid_counts": channel_count_dict,
                    "channel_losses": {
                        "model": model_channel_dict,
                        "zero": zero_channel_dict,
                        "persistence": persistence_channel_dict,
                        "model_over_zero": _ratio_dict(model_channel_dict, zero_channel_dict),
                        "model_over_persistence": _ratio_dict(model_channel_dict, persistence_channel_dict),
                    },
                }
            )

    def mean_value(key: str) -> float | None:
        if not rows:
            return None
        return float(sum(row[key] for row in rows) / len(rows))

    model_loss = mean_value("model_loss")
    zero_loss = mean_value("zero_baseline_loss")
    persistence_loss = mean_value("persistence_baseline_loss")
    channel_model = _aggregate_channel_losses(rows, "model")
    channel_zero = _aggregate_channel_losses(rows, "zero")
    channel_persistence = _aggregate_channel_losses(rows, "persistence")
    result = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "num_shards": len(shards),
        "splits": None if splits is None else [str(split) for split in splits],
        "residual_scale": float(residual_scale),
        "num_batches": len(rows),
        "model_loss": model_loss,
        "zero_baseline_loss": zero_loss,
        "persistence_baseline_loss": persistence_loss,
        "model_over_zero_baseline": None if not model_loss or not zero_loss else model_loss / zero_loss,
        "model_over_persistence_baseline": (
            None if not model_loss or not persistence_loss else model_loss / persistence_loss
        ),
        "channel_losses": {
            "model": channel_model,
            "zero": channel_zero,
            "persistence": channel_persistence,
            "model_over_zero": _ratio_dict(channel_model, channel_zero),
            "model_over_persistence": _ratio_dict(channel_model, channel_persistence),
        },
        "by_case_class": _group_summary(rows, "case_classes"),
        "by_radar_id": _group_summary(rows, "radar_ids"),
        "subsets": _subset_summaries(rows),
        "batches": rows,
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "next_volume_metrics.json").write_text(
            json.dumps(result, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return result


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _next_calibration_score(metrics: Mapping[str, Any], objective: str) -> float:
    if objective == "overall":
        value = _finite_float(metrics.get("model_over_persistence_baseline"))
        return float("inf") if value is None else value
    if objective == "gate":
        high_valid = _finite_float(metrics.get("subsets", {}).get("high_valid_fraction_ge_0.8", {}).get("model_over_persistence_baseline"))
        excluding_h0 = _finite_float(metrics.get("subsets", {}).get("excluding_h0_clear", {}).get("model_over_persistence_baseline"))
        reflectivity = _finite_float(metrics.get("channel_losses", {}).get("model_over_persistence", {}).get("reflectivity_dbz"))
        velocity_sin = _finite_float(metrics.get("channel_losses", {}).get("model_over_persistence", {}).get("velocity_sin"))
        velocity_cos = _finite_float(metrics.get("channel_losses", {}).get("model_over_persistence", {}).get("velocity_cos"))
        values = [
            metric / target
            for metric, target in (
                (high_valid, 0.80),
                (excluding_h0, 0.85),
                (reflectivity, 0.90),
                (velocity_sin, 0.95),
                (velocity_cos, 0.95),
            )
            if metric is not None
        ]
        return float("inf") if not values else max(values)
    value = _finite_float(metrics.get("channel_losses", {}).get("model_over_persistence", {}).get(objective))
    return float("inf") if value is None else value


def calibrate_next_residual_scale(
    *,
    shard_root: str | Path,
    checkpoint: str | Path,
    config: RVFMTrainConfig,
    scales: Iterable[float],
    objective: str = "reflectivity_dbz",
    splits: Iterable[str] | None = ("validation",),
    max_batches: int | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_score = float("inf")
    for scale in scales:
        metrics = evaluate_next_volume(
            shard_root=shard_root,
            checkpoint=checkpoint,
            config=config,
            max_batches=max_batches,
            splits=splits,
            residual_scale=float(scale),
        )
        score = _next_calibration_score(metrics, objective)
        row = {
            "residual_scale": float(scale),
            "objective": objective,
            "score": score,
            "overall_model_over_persistence": metrics.get("model_over_persistence_baseline"),
            "high_valid_model_over_persistence": metrics.get("subsets", {}).get("high_valid_fraction_ge_0.8", {}).get("model_over_persistence_baseline"),
            "excluding_h0_clear_model_over_persistence": metrics.get("subsets", {}).get("excluding_h0_clear", {}).get("model_over_persistence_baseline"),
            "reflectivity_model_over_persistence": metrics.get("channel_losses", {}).get("model_over_persistence", {}).get("reflectivity_dbz"),
            "velocity_sin_model_over_persistence": metrics.get("channel_losses", {}).get("model_over_persistence", {}).get("velocity_sin"),
            "velocity_cos_model_over_persistence": metrics.get("channel_losses", {}).get("model_over_persistence", {}).get("velocity_cos"),
        }
        rows.append(row)
        if best is None or score < best_score:
            best_score = score
            best = row

    if best is None:
        raise ValueError("no residual scales were evaluated")
    result = {
        "objective": objective,
        "splits": None if splits is None else [str(split) for split in splits],
        "best_residual_scale": float(best["residual_scale"]),
        "best_score": best_score,
        "best": best,
        "candidates": rows,
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "next_residual_scale_calibration.json").write_text(
            json.dumps(result, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return result
