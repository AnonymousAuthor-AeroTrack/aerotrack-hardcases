from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import RVFMModelConfig, model_config_from_mapping
from .data import (
    RVFMNPZShardDataset,
    RVFMShardFilterConfig,
    filter_npz_shards_by_metadata,
    filter_npz_shards_by_quality,
    find_npz_shards,
    shard_filter_config_from_mapping,
)
from .losses import (
    channel_weighted_masked_patch_mse_loss,
    masked_patch_channel_mse_loss,
    masked_patch_channel_valid_counts,
    masked_patch_mse_loss,
    temporal_persistence_patches,
)
from .model import RadarVideoMaskedAutoencoder
from .next_volume import RadarVideoNextVolumePredictor
from .runtime import (
    RVFMRuntimeConfig,
    autocast_context,
    move_batch_to_device,
    resolve_device,
    runtime_config_from_mapping,
    select_amp_dtype,
)
from .tensorize import DATA_CHANNELS, load_npz_shard_metadata


@dataclass(frozen=True)
class RVFMOptimizerConfig:
    lr: float = 1.0e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0


@dataclass(frozen=True)
class RVFMLossConfig:
    channel_weights: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RVFMValidationConfig:
    enabled: bool = False
    splits: tuple[str, ...] = ("validation",)
    every_steps: int = 0
    max_batches: int | None = None
    patience: int = 0
    min_delta: float = 0.0
    save_best: bool = True
    metric: str = "loss_over_persistence_baseline"


@dataclass(frozen=True)
class RVFMSamplingConfig:
    case_class_weights: Mapping[str, float] = field(default_factory=dict)
    replacement: bool = True

    @property
    def enabled(self) -> bool:
        return bool(self.case_class_weights)


@dataclass(frozen=True)
class RVFMTrainConfig:
    model: RVFMModelConfig = field(default_factory=RVFMModelConfig)
    runtime: RVFMRuntimeConfig = field(default_factory=RVFMRuntimeConfig)
    optimizer: RVFMOptimizerConfig = field(default_factory=RVFMOptimizerConfig)
    loss: RVFMLossConfig = field(default_factory=RVFMLossConfig)
    sampling: RVFMSamplingConfig = field(default_factory=RVFMSamplingConfig)
    data_filter: RVFMShardFilterConfig = field(default_factory=RVFMShardFilterConfig)
    validation: RVFMValidationConfig = field(default_factory=RVFMValidationConfig)
    max_steps: int = 10
    log_every: int = 1
    seed: int = 20260425


def optimizer_config_from_mapping(data: Mapping[str, Any]) -> RVFMOptimizerConfig:
    betas = data.get("betas", (0.9, 0.95))
    return RVFMOptimizerConfig(
        lr=float(data.get("lr", 1.0e-4)),
        weight_decay=float(data.get("weight_decay", 0.05)),
        betas=(float(betas[0]), float(betas[1])),
        grad_clip_norm=float(data.get("grad_clip_norm", 1.0)),
    )


def loss_config_from_mapping(data: Mapping[str, Any]) -> RVFMLossConfig:
    weights = data.get("channel_weights", {})
    if not isinstance(weights, Mapping):
        weights = {}
    return RVFMLossConfig(channel_weights={str(key): float(value) for key, value in weights.items()})


def _tuple_of_strings(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip()) or default
    if isinstance(value, Iterable):
        return tuple(str(item).strip() for item in value if str(item).strip()) or default
    return default


def validation_config_from_mapping(data: Mapping[str, Any]) -> RVFMValidationConfig:
    max_batches = data.get("max_batches")
    return RVFMValidationConfig(
        enabled=bool(data.get("enabled", False)),
        splits=_tuple_of_strings(data.get("splits"), ("validation",)),
        every_steps=max(0, int(data.get("every_steps", data.get("every", 0)))),
        max_batches=None if max_batches is None else int(max_batches),
        patience=max(0, int(data.get("patience", data.get("early_stopping_patience", 0)))),
        min_delta=max(0.0, float(data.get("min_delta", 0.0))),
        save_best=bool(data.get("save_best", True)),
        metric=str(data.get("metric", "loss_over_persistence_baseline")),
    )


def sampling_config_from_mapping(data: Mapping[str, Any]) -> RVFMSamplingConfig:
    weights = data.get("case_class_weights", {})
    if not isinstance(weights, Mapping):
        weights = {}
    parsed_weights = {
        str(key): float(value)
        for key, value in weights.items()
        if float(value) > 0.0
    }
    return RVFMSamplingConfig(
        case_class_weights=parsed_weights,
        replacement=bool(data.get("replacement", True)),
    )


def train_config_from_mapping(data: Mapping[str, Any]) -> RVFMTrainConfig:
    return RVFMTrainConfig(
        model=model_config_from_mapping(data),
        runtime=runtime_config_from_mapping(data.get("runtime", {}) if isinstance(data.get("runtime", {}), Mapping) else {}),
        optimizer=optimizer_config_from_mapping(
            data.get("optimizer", {}) if isinstance(data.get("optimizer", {}), Mapping) else {}
        ),
        loss=loss_config_from_mapping(data.get("loss", {}) if isinstance(data.get("loss", {}), Mapping) else {}),
        sampling=sampling_config_from_mapping(
            data.get("sampling", {}) if isinstance(data.get("sampling", {}), Mapping) else {}
        ),
        data_filter=shard_filter_config_from_mapping(
            data.get("data_filter", {}) if isinstance(data.get("data_filter", {}), Mapping) else {}
        ),
        validation=validation_config_from_mapping(
            data.get("validation", {}) if isinstance(data.get("validation", {}), Mapping) else {}
        ),
        max_steps=int(data.get("max_steps", data.get("training", {}).get("max_steps", 10) if isinstance(data.get("training", {}), Mapping) else 10)),
        log_every=int(data.get("log_every", data.get("training", {}).get("log_every", 1) if isinstance(data.get("training", {}), Mapping) else 1)),
        seed=int(data.get("seed", data.get("training", {}).get("seed", 20260425) if isinstance(data.get("training", {}), Mapping) else 20260425)),
    )


def load_train_config(path: str | Path) -> RVFMTrainConfig:
    return train_config_from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))


def zero_baseline_masked_loss(
    target: torch.Tensor,
    mask: torch.Tensor,
    valid_patches: torch.Tensor | None,
) -> torch.Tensor:
    return masked_patch_mse_loss(torch.zeros_like(target), target, mask, valid_patches=valid_patches)


def _batch_for_model(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in batch.items() if key in {"x_data", "x_aux", "valid_mask"}}


def _channel_weight_tensor(config: RVFMTrainConfig, *, device: torch.device) -> torch.Tensor | None:
    if not config.loss.channel_weights:
        return None
    channel_names = DATA_CHANNELS if int(config.model.data_channels) == len(DATA_CHANNELS) else tuple(
        f"channel_{idx:02d}" for idx in range(int(config.model.data_channels))
    )
    values = [float(config.loss.channel_weights.get(name, 1.0)) for name in channel_names]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _channel_names(config: RVFMTrainConfig) -> tuple[str, ...]:
    if int(config.model.data_channels) == len(DATA_CHANNELS):
        return DATA_CHANNELS
    return tuple(f"channel_{idx:02d}" for idx in range(int(config.model.data_channels)))


def _select_shards(
    shard_root: str | Path,
    splits: Iterable[str] | None = None,
    data_filter: RVFMShardFilterConfig | None = None,
) -> tuple[Path, ...]:
    shards = find_npz_shards(shard_root)
    if splits is not None:
        shards = filter_npz_shards_by_metadata(shards, splits=splits)
    before_quality_filter = len(shards)
    if data_filter is not None and data_filter.enabled:
        shards = filter_npz_shards_by_quality(shards, data_filter)
    if not shards:
        split_text = "all splits" if splits is None else ",".join(str(split) for split in splits)
        detail = ""
        if data_filter is not None and data_filter.enabled:
            detail = f" after quality filtering {before_quality_filter} candidate shard(s)"
        raise ValueError(f"no RVFM NPZ shards found for {split_text} under {shard_root}{detail}")
    return shards


def _channel_values(values: torch.Tensor, config: RVFMTrainConfig) -> dict[str, float]:
    names = _channel_names(config)
    raw = values.detach().float().cpu().tolist()
    return {name: float(raw[idx]) for idx, name in enumerate(names)}


def _channel_ratio_dict(
    numerator: Mapping[str, float],
    denominator: Mapping[str, float],
) -> dict[str, float | None]:
    return {
        key: None if denominator.get(key) is None or float(denominator[key]) <= 0.0 else float(numerator[key]) / float(denominator[key])
        for key in numerator
    }


def _training_sampler(shards: Iterable[Path], config: RVFMSamplingConfig) -> WeightedRandomSampler | None:
    if not config.enabled:
        return None
    weights: list[float] = []
    for shard in shards:
        metadata = load_npz_shard_metadata(shard)
        case_class = str(metadata.get("case_class", metadata.get("category", "unknown")))
        weights.append(float(config.case_class_weights.get(case_class, 1.0)))
    if not weights:
        return None
    if not any(weight > 0.0 for weight in weights):
        raise ValueError("sampling.case_class_weights produced no positive shard weights")
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=bool(config.replacement),
    )


def _validation_loader(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    device: torch.device,
) -> tuple[tuple[Path, ...], DataLoader | None]:
    if not config.validation.enabled or config.validation.every_steps <= 0:
        return (), None
    shards = _select_shards(shard_root, splits=config.validation.splits, data_filter=config.data_filter)
    dataset = RVFMNPZShardDataset(shards)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(config.runtime.batch_size)),
        shuffle=False,
        num_workers=max(0, int(config.runtime.num_workers)),
        pin_memory=bool(config.runtime.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    return shards, loader


def _evaluate_next_volume_model(
    *,
    model: RadarVideoNextVolumePredictor,
    loader: DataLoader,
    config: RVFMTrainConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    channel_weights: torch.Tensor | None,
) -> dict[str, Any]:
    del amp_dtype
    model_was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_idx, raw_batch in enumerate(loader):
            if config.validation.max_batches is not None and batch_idx >= int(config.validation.max_batches):
                break
            batch = move_batch_to_device(_batch_for_model(raw_batch), device)
            with autocast_context(device, config.runtime.precision):
                output = model(batch["x_data"], batch["x_aux"], valid_mask=batch["valid_mask"])
                weighted_loss = channel_weighted_masked_patch_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    channel_weights=channel_weights,
                    valid_patches=output.valid_patches,
                )
                loss = masked_patch_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                zero_baseline = masked_patch_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                persistence_baseline = masked_patch_mse_loss(
                    output.persistence,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                weighted_zero_baseline = channel_weighted_masked_patch_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    channel_weights=channel_weights,
                    valid_patches=output.valid_patches,
                )
                weighted_persistence_baseline = channel_weighted_masked_patch_mse_loss(
                    output.persistence,
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    channel_weights=channel_weights,
                    valid_patches=output.valid_patches,
                )
                valid_for_counts = output.valid_patches
                if valid_for_counts is None:
                    valid_for_counts = torch.ones_like(output.target)
                channel_model = masked_patch_channel_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    valid_patches=output.valid_patches,
                )
                channel_zero = masked_patch_channel_mse_loss(
                    torch.zeros_like(output.target),
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    valid_patches=output.valid_patches,
                )
                channel_persistence = masked_patch_channel_mse_loss(
                    output.persistence,
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    valid_patches=output.valid_patches,
                )
                channel_counts = masked_patch_channel_valid_counts(
                    output.mask,
                    valid_for_counts,
                    data_channels=int(config.model.data_channels),
                )
            rows.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "weighted_loss": float(weighted_loss.detach().cpu()),
                    "zero_baseline_loss": float(zero_baseline.detach().cpu()),
                    "persistence_baseline_loss": float(persistence_baseline.detach().cpu()),
                    "weighted_zero_baseline_loss": float(weighted_zero_baseline.detach().cpu()),
                    "weighted_persistence_baseline_loss": float(weighted_persistence_baseline.detach().cpu()),
                    "channel_losses": {
                        "model": _channel_values(channel_model, config),
                        "zero": _channel_values(channel_zero, config),
                        "persistence": _channel_values(channel_persistence, config),
                    },
                    "channel_valid_counts": _channel_values(channel_counts, config),
                }
            )
    if model_was_training:
        model.train()
    if not rows:
        return {
            "num_batches": 0,
            "loss": None,
            "weighted_loss": None,
            "zero_baseline_loss": None,
            "persistence_baseline_loss": None,
            "loss_over_zero_baseline": None,
            "loss_over_persistence_baseline": None,
        }
    loss = sum(row["loss"] for row in rows) / len(rows)
    weighted_loss = sum(row["weighted_loss"] for row in rows) / len(rows)
    zero_baseline = sum(row["zero_baseline_loss"] for row in rows) / len(rows)
    persistence_baseline = sum(row["persistence_baseline_loss"] for row in rows) / len(rows)
    weighted_zero_baseline = sum(row["weighted_zero_baseline_loss"] for row in rows) / len(rows)
    weighted_persistence_baseline = sum(row["weighted_persistence_baseline_loss"] for row in rows) / len(rows)
    channel_sums: dict[str, dict[str, float]] = {"model": {}, "zero": {}, "persistence": {}}
    channel_counts: dict[str, float] = {}
    for row in rows:
        counts = row.get("channel_valid_counts", {})
        losses = row.get("channel_losses", {})
        for channel, raw_count in counts.items():
            count = float(raw_count)
            if count <= 0.0:
                continue
            channel_counts[channel] = channel_counts.get(channel, 0.0) + count
            for method in channel_sums:
                value = float(losses.get(method, {}).get(channel, 0.0))
                channel_sums[method][channel] = channel_sums[method].get(channel, 0.0) + value * count
    channel_losses = {
        method: {
            channel: total / channel_counts[channel]
            for channel, total in sorted(values.items())
            if channel_counts.get(channel, 0.0) > 0.0
        }
        for method, values in channel_sums.items()
    }
    channel_losses["model_over_persistence"] = _channel_ratio_dict(
        channel_losses["model"],
        channel_losses["persistence"],
    )
    channel_losses["model_over_zero"] = _channel_ratio_dict(
        channel_losses["model"],
        channel_losses["zero"],
    )
    metrics: dict[str, Any] = {
        "num_batches": len(rows),
        "loss": loss,
        "weighted_loss": weighted_loss,
        "zero_baseline_loss": zero_baseline,
        "persistence_baseline_loss": persistence_baseline,
        "weighted_zero_baseline_loss": weighted_zero_baseline,
        "weighted_persistence_baseline_loss": weighted_persistence_baseline,
        "loss_over_zero_baseline": None if zero_baseline <= 0.0 else loss / zero_baseline,
        "loss_over_persistence_baseline": None if persistence_baseline <= 0.0 else loss / persistence_baseline,
        "weighted_loss_over_zero_baseline": (
            None if weighted_zero_baseline <= 0.0 else weighted_loss / weighted_zero_baseline
        ),
        "weighted_loss_over_persistence_baseline": (
            None if weighted_persistence_baseline <= 0.0 else weighted_loss / weighted_persistence_baseline
        ),
        "channel_losses": channel_losses,
    }
    for channel, value in channel_losses["model_over_persistence"].items():
        metrics[f"{channel}_loss_over_persistence_baseline"] = value
    for channel, value in channel_losses["model_over_zero"].items():
        metrics[f"{channel}_loss_over_zero_baseline"] = value
    return metrics


def _save_next_volume_checkpoint(
    *,
    path: Path,
    model: RadarVideoNextVolumePredictor,
    config: RVFMTrainConfig,
    device: torch.device,
    steps_target: int,
    grad_accum: int,
    splits: Iterable[str] | None,
    step: int,
    validation: Mapping[str, Any] | None = None,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "max_steps": steps_target,
                "step": int(step),
                "device": str(device),
                "precision": config.runtime.precision,
                "batch_size": config.runtime.batch_size,
                "grad_accum_steps": grad_accum,
                "splits": None if splits is None else [str(split) for split in splits],
                "channel_weights": dict(config.loss.channel_weights),
                "validation": None if validation is None else dict(validation),
            },
        },
        path,
    )


def train_mae_smoke(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    out_dir: str | Path,
    max_steps: int | None = None,
    splits: Iterable[str] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(int(config.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config.seed))
        torch.backends.cuda.matmul.allow_tf32 = True

    device = resolve_device(config.runtime.device)
    shards = _select_shards(shard_root, splits=splits)
    dataset = RVFMNPZShardDataset(shards)
    sampler = _training_sampler(shards, config.sampling)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(config.runtime.batch_size)),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=max(0, int(config.runtime.num_workers)),
        pin_memory=bool(config.runtime.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    model = RadarVideoMaskedAutoencoder(config.model).to(device)
    amp_dtype = select_amp_dtype(device, config.runtime.precision)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and amp_dtype is torch.float16)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.optimizer.lr),
        weight_decay=float(config.optimizer.weight_decay),
        betas=tuple(config.optimizer.betas),
    )
    steps_target = int(max_steps or config.max_steps)
    grad_accum = max(1, int(config.runtime.grad_accum_steps))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logs: list[dict[str, Any]] = []
    step = 0
    micro_step = 0
    last_loss = None
    last_baseline = None
    last_persistence_baseline = None

    while step < steps_target:
        for raw_batch in loader:
            batch = move_batch_to_device(_batch_for_model(raw_batch), device)
            with autocast_context(device, config.runtime.precision):
                output = model(batch["x_data"], batch["x_aux"], valid_mask=batch["valid_mask"])
                loss = masked_patch_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                baseline = zero_baseline_masked_loss(output.target.detach(), output.mask, output.valid_patches)
                persistence_pred = temporal_persistence_patches(batch["x_data"], config.model)
                persistence_baseline = masked_patch_mse_loss(
                    persistence_pred,
                    output.target.detach(),
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            micro_step += 1
            last_loss = float(loss.detach().cpu())
            last_baseline = float(baseline.detach().cpu())
            last_persistence_baseline = float(persistence_baseline.detach().cpu())
            if micro_step % grad_accum != 0:
                continue
            if config.optimizer.grad_clip_norm > 0.0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.optimizer.grad_clip_norm))
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % max(1, int(config.log_every)) == 0 or step == steps_target:
                logs.append(
                    {
                        "step": step,
                        "loss": last_loss,
                        "zero_baseline_loss": last_baseline,
                        "persistence_baseline_loss": last_persistence_baseline,
                        "loss_over_zero_baseline": (
                            None if not last_baseline or last_baseline <= 0.0 else last_loss / last_baseline
                        ),
                        "loss_over_persistence_baseline": (
                            None
                            if not last_persistence_baseline or last_persistence_baseline <= 0.0
                            else last_loss / last_persistence_baseline
                        ),
                    }
                )
            if step >= steps_target:
                break

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "rvfm_mae_smoke.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "max_steps": steps_target,
                "device": str(device),
                "precision": config.runtime.precision,
                "batch_size": config.runtime.batch_size,
                "grad_accum_steps": config.runtime.grad_accum_steps,
            },
        },
        checkpoint_path,
    )
    result = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "grad_scaler_enabled": bool(scaler.is_enabled()),
        "num_shards": len(shards),
        "splits": None if splits is None else [str(split) for split in splits],
        "max_steps": steps_target,
        "grad_accum_steps": grad_accum,
        "last_loss": last_loss,
        "last_zero_baseline_loss": last_baseline,
        "last_persistence_baseline_loss": last_persistence_baseline,
        "checkpoint_path": str(checkpoint_path),
        "logs": logs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def train_next_volume(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    out_dir: str | Path,
    max_steps: int | None = None,
    splits: Iterable[str] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(int(config.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config.seed))
        torch.backends.cuda.matmul.allow_tf32 = True

    device = resolve_device(config.runtime.device)
    shards = _select_shards(shard_root, splits=splits, data_filter=config.data_filter)
    dataset = RVFMNPZShardDataset(shards)
    sampler = _training_sampler(shards, config.sampling)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(config.runtime.batch_size)),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=max(0, int(config.runtime.num_workers)),
        pin_memory=bool(config.runtime.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    model = RadarVideoNextVolumePredictor(config.model).to(device)
    channel_weights = _channel_weight_tensor(config, device=device)
    amp_dtype = select_amp_dtype(device, config.runtime.precision)
    validation_shards, validation_loader = _validation_loader(shard_root=shard_root, config=config, device=device)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and amp_dtype is torch.float16)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.optimizer.lr),
        weight_decay=float(config.optimizer.weight_decay),
        betas=tuple(config.optimizer.betas),
    )
    steps_target = int(max_steps or config.max_steps)
    grad_accum = max(1, int(config.runtime.grad_accum_steps))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logs: list[dict[str, Any]] = []
    step = 0
    micro_step = 0
    last_loss = None
    last_weighted_loss = None
    last_zero_baseline = None
    last_persistence_baseline = None
    last_weighted_zero_baseline = None
    last_weighted_persistence_baseline = None
    validation_logs: list[dict[str, Any]] = []
    best_validation_metric = float("inf")
    best_validation_step: int | None = None
    best_checkpoint_path: Path | None = None
    stale_validation_count = 0
    early_stopped = False
    early_stopping_reason: str | None = None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_checkpoint_path = out_dir / "rvfm_next_volume.pt"
    if config.validation.enabled and config.validation.save_best:
        best_checkpoint_path = out_dir / "rvfm_next_volume_best.pt"

    while step < steps_target:
        for raw_batch in loader:
            batch = move_batch_to_device(_batch_for_model(raw_batch), device)
            with autocast_context(device, config.runtime.precision):
                output = model(batch["x_data"], batch["x_aux"], valid_mask=batch["valid_mask"])
                weighted_loss = channel_weighted_masked_patch_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    channel_weights=channel_weights,
                    valid_patches=output.valid_patches,
                )
                loss = masked_patch_mse_loss(
                    output.pred,
                    output.target,
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                zero_baseline = masked_patch_mse_loss(
                    torch.zeros_like(output.target),
                    output.target.detach(),
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                persistence_baseline = masked_patch_mse_loss(
                    output.persistence.detach(),
                    output.target.detach(),
                    output.mask,
                    valid_patches=output.valid_patches,
                )
                weighted_zero_baseline = channel_weighted_masked_patch_mse_loss(
                    torch.zeros_like(output.target),
                    output.target.detach(),
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    channel_weights=channel_weights,
                    valid_patches=output.valid_patches,
                )
                weighted_persistence_baseline = channel_weighted_masked_patch_mse_loss(
                    output.persistence.detach(),
                    output.target.detach(),
                    output.mask,
                    data_channels=int(config.model.data_channels),
                    channel_weights=channel_weights,
                    valid_patches=output.valid_patches,
                )
                scaled_loss = weighted_loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            micro_step += 1
            last_loss = float(loss.detach().cpu())
            last_weighted_loss = float(weighted_loss.detach().cpu())
            last_zero_baseline = float(zero_baseline.detach().cpu())
            last_persistence_baseline = float(persistence_baseline.detach().cpu())
            last_weighted_zero_baseline = float(weighted_zero_baseline.detach().cpu())
            last_weighted_persistence_baseline = float(weighted_persistence_baseline.detach().cpu())
            if micro_step % grad_accum != 0:
                continue
            if config.optimizer.grad_clip_norm > 0.0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.optimizer.grad_clip_norm))
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % max(1, int(config.log_every)) == 0 or step == steps_target:
                logs.append(
                    {
                        "step": step,
                        "loss": last_loss,
                        "weighted_loss": last_weighted_loss,
                        "zero_baseline_loss": last_zero_baseline,
                        "persistence_baseline_loss": last_persistence_baseline,
                        "weighted_zero_baseline_loss": last_weighted_zero_baseline,
                        "weighted_persistence_baseline_loss": last_weighted_persistence_baseline,
                        "loss_over_zero_baseline": (
                            None
                            if not last_zero_baseline or last_zero_baseline <= 0.0
                            else last_loss / last_zero_baseline
                        ),
                        "loss_over_persistence_baseline": (
                            None
                            if not last_persistence_baseline or last_persistence_baseline <= 0.0
                            else last_loss / last_persistence_baseline
                        ),
                        "weighted_loss_over_zero_baseline": (
                            None
                            if not last_weighted_zero_baseline or last_weighted_zero_baseline <= 0.0
                            else last_weighted_loss / last_weighted_zero_baseline
                        ),
                        "weighted_loss_over_persistence_baseline": (
                            None
                            if not last_weighted_persistence_baseline or last_weighted_persistence_baseline <= 0.0
                            else last_weighted_loss / last_weighted_persistence_baseline
                        ),
                    }
                )
            if step >= steps_target:
                break
            if validation_loader is not None and step % max(1, int(config.validation.every_steps)) == 0:
                validation_metrics = _evaluate_next_volume_model(
                    model=model,
                    loader=validation_loader,
                    config=config,
                    device=device,
                    amp_dtype=amp_dtype,
                    channel_weights=channel_weights,
                )
                metric = validation_metrics.get(config.validation.metric)
                improved = metric is not None and float(metric) < best_validation_metric - float(config.validation.min_delta)
                validation_row = {
                    "step": step,
                    "metric": config.validation.metric,
                    "improved": bool(improved),
                    **validation_metrics,
                }
                validation_logs.append(validation_row)
                if improved:
                    best_validation_metric = float(metric)
                    best_validation_step = step
                    stale_validation_count = 0
                    if best_checkpoint_path is not None:
                        _save_next_volume_checkpoint(
                            path=best_checkpoint_path,
                            model=model,
                            config=config,
                            device=device,
                            steps_target=steps_target,
                            grad_accum=grad_accum,
                            splits=splits,
                            step=step,
                            validation=validation_row,
                        )
                else:
                    stale_validation_count += 1
                    if config.validation.patience > 0 and stale_validation_count >= int(config.validation.patience):
                        early_stopped = True
                        early_stopping_reason = (
                            f"validation metric did not improve for {stale_validation_count} validation checks"
                        )
                        break
            if early_stopped:
                break
        if early_stopped:
            break

    if validation_loader is not None and (not validation_logs or validation_logs[-1].get("step") != step):
        validation_metrics = _evaluate_next_volume_model(
            model=model,
            loader=validation_loader,
            config=config,
            device=device,
            amp_dtype=amp_dtype,
            channel_weights=channel_weights,
        )
        metric = validation_metrics.get(config.validation.metric)
        improved = metric is not None and float(metric) < best_validation_metric - float(config.validation.min_delta)
        validation_row = {
            "step": step,
            "metric": config.validation.metric,
            "improved": bool(improved),
            **validation_metrics,
        }
        validation_logs.append(validation_row)
        if improved:
            best_validation_metric = float(metric)
            best_validation_step = step
            if best_checkpoint_path is not None:
                _save_next_volume_checkpoint(
                    path=best_checkpoint_path,
                    model=model,
                    config=config,
                    device=device,
                    steps_target=steps_target,
                    grad_accum=grad_accum,
                    splits=splits,
                    step=step,
                    validation=validation_row,
                )

    _save_next_volume_checkpoint(
        path=final_checkpoint_path,
        model=model,
        config=config,
        device=device,
        steps_target=steps_target,
        grad_accum=grad_accum,
        splits=splits,
        step=step,
        validation=validation_logs[-1] if validation_logs else None,
    )
    checkpoint_path = best_checkpoint_path if best_checkpoint_path is not None and best_checkpoint_path.exists() else final_checkpoint_path
    result = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "grad_scaler_enabled": bool(scaler.is_enabled()),
        "num_shards": len(shards),
        "validation_num_shards": len(validation_shards),
        "splits": None if splits is None else [str(split) for split in splits],
        "validation_splits": (
            None if not config.validation.enabled else [str(split) for split in config.validation.splits]
        ),
        "channel_weights": dict(config.loss.channel_weights),
        "sampling": {
            "enabled": bool(config.sampling.enabled),
            "case_class_weights": dict(config.sampling.case_class_weights),
            "replacement": bool(config.sampling.replacement),
        },
        "data_filter": {
            "min_target_valid_fraction": config.data_filter.min_target_valid_fraction,
            "min_target_reflectivity_valid_fraction": config.data_filter.min_target_reflectivity_valid_fraction,
            "min_next_persistence_mse": config.data_filter.min_next_persistence_mse,
            "min_next_reflectivity_persistence_mse": config.data_filter.min_next_reflectivity_persistence_mse,
            "require_real_target": config.data_filter.require_real_target,
        },
        "max_steps": steps_target,
        "completed_steps": step,
        "early_stopped": early_stopped,
        "early_stopping_reason": early_stopping_reason,
        "grad_accum_steps": grad_accum,
        "last_loss": last_loss,
        "last_weighted_loss": last_weighted_loss,
        "last_zero_baseline_loss": last_zero_baseline,
        "last_persistence_baseline_loss": last_persistence_baseline,
        "final_checkpoint_path": str(final_checkpoint_path),
        "best_checkpoint_path": None if best_checkpoint_path is None or not best_checkpoint_path.exists() else str(best_checkpoint_path),
        "best_validation_metric": None if best_validation_step is None else best_validation_metric,
        "best_validation_step": best_validation_step,
        "checkpoint_path": str(checkpoint_path),
        "logs": logs,
        "validation": {
            "enabled": bool(config.validation.enabled),
            "every_steps": int(config.validation.every_steps),
            "max_batches": config.validation.max_batches,
            "patience": int(config.validation.patience),
            "min_delta": float(config.validation.min_delta),
            "save_best": bool(config.validation.save_best),
            "metric": config.validation.metric,
        },
        "validation_logs": validation_logs,
    }
    (out_dir / "next_volume_metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result
