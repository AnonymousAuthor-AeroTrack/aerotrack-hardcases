from __future__ import annotations

import csv
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import RVFMModelConfig
from .data import (
    RVFMNPZShardDataset,
    filter_npz_shards_by_metadata,
    filter_npz_shards_by_quality,
    find_npz_shards,
)
from .next_volume import RadarVideoNextVolumePredictor
from .patch_embed import patchify_5d
from .runtime import autocast_context, move_batch_to_device, resolve_device
from .tensorize import DATA_CHANNELS, load_npz_shard, load_npz_shard_metadata
from .train import RVFMTrainConfig


POSITIVE_CLASSES = frozenset(
    {
        "H1_REAL_STRONG",
        "H1_REAL_WEAK",
        "H1_STRESSED_REAL",
        "H1_SYNTH_INJECTED",
    }
)
NEGATIVE_CLASSES = frozenset({"H0_CLEAR", "H0_PRECIP", "H0_CLUTTER_AP"})
AMBIGUOUS_CLASSES = frozenset({"U_AMBIG", "MIXED_PRECIP_BIO"})
BASE_PATCH_EVENT_SCORERS = (
    "component_top3_mean",
    "component_mass_top3",
    "component_excess_mass",
    "large_component_top3_mean",
    "large_component_mass_top3",
    "large_component_excess_mass",
    "background_norm_large_component_top3_minus_case_q95",
    "background_norm_large_component_top3_minus_case_q90",
    "background_norm_large_component_top3_minus_rest_q95",
    "background_norm_large_component_top3_minus_rest_q90",
    "background_norm_large_component_top3_minus_rest_top1",
    "background_norm_large_component_excess_over_rest_q95",
    "top5_mean",
    "top1pct_mean",
    "background_norm_top1pct_minus_q95",
    "background_norm_top1pct_minus_q90",
    "background_norm_top1pct_minus_q50",
    "background_norm_top5_minus_q95",
    "background_norm_top5_minus_q90",
    "background_norm_max_minus_q99",
)
SOURCE_DELTA_EVENT_SCORERS = tuple(f"source_delta_{scorer}" for scorer in BASE_PATCH_EVENT_SCORERS)
PATCH_EVENT_SCORERS = BASE_PATCH_EVENT_SCORERS + SOURCE_DELTA_EVENT_SCORERS


@dataclass(frozen=True)
class RVFMTransferConfig:
    feature_sets: tuple[str, ...] = ("raw", "rvfm", "raw_rvfm")
    include_daytime_insect_as_positive: bool = False
    train_splits: tuple[str, ...] = ("train",)
    validation_splits: tuple[str, ...] = ("validation",)
    test_splits: tuple[str, ...] = ("test",)
    event_fpr_targets: tuple[float, ...] = (0.01, 0.05, 0.10)
    seed: int = 20260427
    epochs: int = 400
    lr: float = 1.0e-2
    weight_decay: float = 1.0e-3
    batch_size: int = 8
    apply_data_filter: bool = False


def class_label(case_class: str, *, include_daytime_insect_as_positive: bool = False) -> int | None:
    label = str(case_class)
    if label in POSITIVE_CLASSES:
        return 1
    if include_daytime_insect_as_positive and label == "DAYTIME_INSECT":
        return 1
    if label in NEGATIVE_CLASSES:
        return 0
    return None


def _channel_names(n_channels: int) -> tuple[str, ...]:
    if int(n_channels) == len(DATA_CHANNELS):
        return DATA_CHANNELS
    return tuple(f"channel_{idx:02d}" for idx in range(int(n_channels)))


def _safe_stats(values: np.ndarray) -> tuple[float, ...]:
    finite = np.asarray(values, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return (
        float(np.mean(finite)),
        float(np.std(finite)),
        float(np.min(finite)),
        float(np.max(finite)),
        float(np.quantile(finite, 0.10)),
        float(np.quantile(finite, 0.50)),
        float(np.quantile(finite, 0.90)),
    )


def raw_feature_names(n_channels: int) -> list[str]:
    names: list[str] = []
    for channel in _channel_names(n_channels):
        for suffix in ("mean", "std", "min", "max", "q10", "q50", "q90", "valid_fraction", "last_mean", "delta_mse"):
            names.append(f"raw_{channel}_{suffix}")
    return names


def raw_summary_features(x_data: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    x = np.asarray(x_data, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if x.shape != valid.shape:
        raise ValueError(f"x_data and valid_mask shapes differ: {x.shape} vs {valid.shape}")
    if x.ndim != 5:
        raise ValueError(f"expected [T,S,A,R,C] shard tensor, got {x.shape}")
    features: list[float] = []
    for channel_idx in range(x.shape[-1]):
        channel = x[..., channel_idx]
        channel_valid = valid[..., channel_idx]
        values = channel[channel_valid]
        features.extend(_safe_stats(values))
        features.append(float(np.mean(channel_valid)) if channel_valid.size else 0.0)
        last_values = channel[-1][channel_valid[-1]]
        features.append(_safe_stats(last_values)[0])
        if x.shape[0] >= 2:
            delta_valid = channel_valid[-1] & channel_valid[-2]
            if bool(delta_valid.any()):
                delta = channel[-1][delta_valid] - channel[-2][delta_valid]
                features.append(float(np.mean(delta * delta)))
            else:
                features.append(0.0)
        else:
            features.append(0.0)
    return np.asarray(features, dtype=np.float32)


def rvfm_feature_names(hidden_dim: int) -> list[str]:
    names: list[str] = []
    for suffix in ("mean", "std", "min", "max"):
        names.extend(f"rvfm_latent_{suffix}_{idx:04d}" for idx in range(int(hidden_dim)))
    return names


def _latent_summary(latent: torch.Tensor) -> torch.Tensor:
    values = latent.float()
    return torch.cat(
        (
            values.mean(dim=1),
            values.std(dim=1, unbiased=False),
            values.amin(dim=1),
            values.amax(dim=1),
        ),
        dim=1,
    )


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _load_next_checkpoint(
    checkpoint: str | Path,
    *,
    model_config: RVFMModelConfig,
    device: torch.device,
) -> RadarVideoNextVolumePredictor:
    model = RadarVideoNextVolumePredictor(model_config).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload) if isinstance(payload, Mapping) else payload
    model.load_state_dict(state)
    model.eval()
    return model


def extract_transfer_features(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    checkpoint: str | Path | None = None,
    splits: Iterable[str] | None = None,
    batch_size: int | None = None,
    max_batches: int | None = None,
    apply_data_filter: bool = False,
) -> dict[str, Any]:
    shards = find_npz_shards(shard_root)
    if splits is not None:
        shards = filter_npz_shards_by_metadata(shards, splits=splits)
    if apply_data_filter and config.data_filter.enabled:
        shards = filter_npz_shards_by_quality(shards, config.data_filter)
    if not shards:
        raise ValueError(f"no RVFM shards available under {shard_root}")

    dataset = RVFMNPZShardDataset(shards)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(batch_size or config.runtime.batch_size)),
        shuffle=False,
        num_workers=max(0, int(config.runtime.num_workers)),
        pin_memory=bool(config.runtime.pin_memory),
    )
    device = resolve_device(config.runtime.device)
    model = None
    if checkpoint is not None:
        model = _load_next_checkpoint(checkpoint, model_config=config.model, device=device)

    raw_rows: list[np.ndarray] = []
    rvfm_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_idx, raw_batch in enumerate(loader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            x_data_np = raw_batch["x_data"].numpy()
            valid_np = raw_batch["valid_mask"].numpy()
            for item_idx in range(x_data_np.shape[0]):
                raw_rows.append(raw_summary_features(x_data_np[item_idx], valid_np[item_idx]))
            if model is not None:
                batch = move_batch_to_device(raw_batch, device)
                with autocast_context(device, config.runtime.precision):
                    output = model(batch["x_data"], batch["x_aux"], valid_mask=batch.get("valid_mask"))
                rvfm_batch = _latent_summary(output.latent_context).detach().cpu().numpy().astype(np.float32)
                rvfm_rows.extend(rvfm_batch[item_idx] for item_idx in range(rvfm_batch.shape[0]))
            for item_idx, path in enumerate(_string_list(raw_batch["path"])):
                metadata_rows.append(
                    {
                        "path": path,
                        "case_id": _string_list(raw_batch["case_id"])[item_idx],
                        "case_class": _string_list(raw_batch["case_class"])[item_idx],
                        "radar_id": _string_list(raw_batch["radar_id"])[item_idx],
                        "split": _string_list(raw_batch["split"])[item_idx],
                    }
                )

    raw = np.stack(raw_rows, axis=0).astype(np.float32)
    rvfm = np.stack(rvfm_rows, axis=0).astype(np.float32) if rvfm_rows else None
    return {
        "raw": raw,
        "rvfm": rvfm,
        "metadata": metadata_rows,
        "raw_feature_names": raw_feature_names(raw.shape[1] // 10),
        "rvfm_feature_names": [] if rvfm is None else rvfm_feature_names(config.model.encoder.hidden_dim),
        "num_shards": len(metadata_rows),
    }


def _standardize(train: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma = np.where(sigma < 1.0e-6, 1.0, sigma)
    return ((values - mu) / sigma).astype(np.float32), mu.astype(np.float32), sigma.astype(np.float32)


class _LogisticHead(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.linear = nn.Linear(int(in_features), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def _fit_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> _LogisticHead:
    torch.manual_seed(int(seed))
    model = _LogisticHead(x_train.shape[1])
    x = torch.from_numpy(x_train.astype(np.float32))
    y = torch.from_numpy(y_train.astype(np.float32))
    positives = float(y.sum().item())
    negatives = float(y.numel() - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    for _ in range(max(1, int(epochs))):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def _predict(model: _LogisticHead, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.from_numpy(x.astype(np.float32))).detach().numpy()
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    start = 0
    while start < sorted_scores.size:
        stop = start + 1
        while stop < sorted_scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[start:stop] = (start + 1 + stop) / 2.0
        start = stop
    original_ranks = np.empty_like(ranks)
    original_ranks[order] = ranks
    rank_sum_pos = float(original_ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _threshold(scores: Sequence[float], target_fpr: float) -> float:
    values = np.asarray([float(v) for v in scores if np.isfinite(float(v))], dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot calibrate transfer threshold without train H0 scores")
    values = np.sort(values)
    target = float(np.clip(target_fpr, 0.0, 1.0))
    allowed_false = int(math.floor(target * int(values.size)))
    if allowed_false <= 0:
        return float(np.nextafter(values[-1], np.inf))
    if target >= 1.0:
        return float(values[0])
    if allowed_false >= int(values.size):
        return float(values[0])
    return float(np.nextafter(values[int(values.size) - allowed_false - 1], np.inf))


def _finite_scores(scores: Sequence[float]) -> np.ndarray:
    return np.asarray([float(v) for v in scores if np.isfinite(float(v))], dtype=np.float64)


def _event_threshold_policy(
    *,
    train_h0_scores: Sequence[float],
    validation_h0_scores: Sequence[float],
    calibration_positive_scores: Sequence[float],
    target_fpr: float,
    scorer: str,
) -> dict[str, Any]:
    raw_threshold = _threshold(train_h0_scores, target_fpr)
    train_h0 = _finite_scores(train_h0_scores)
    validation_h0 = _finite_scores(validation_h0_scores)
    positives = _finite_scores(calibration_positive_scores)
    policy = "train_h0_quantile"
    reason = "train_h0_has_event_support"
    threshold = raw_threshold
    validation_h0_max = float(np.max(validation_h0)) if validation_h0.size else None
    positive_reference = float(np.min(positives)) if positives.size else None
    allowed_false = int(math.floor(float(np.clip(target_fpr, 0.0, 1.0)) * int(train_h0.size))) if train_h0.size else 0
    positive_train_h0 = train_h0[train_h0 > 0.0] if train_h0.size else np.asarray([], dtype=np.float64)

    # Source-delta scorers are matched-pair synthetic stress diagnostics. Their
    # H0 score is expected to be exactly zero when no source case is matched, so
    # the finite-sample fallback should not convert them into global alerts.
    if str(scorer).startswith("source_delta_"):
        policy = "source_delta_train_h0_quantile"
        reason = "source_delta_diagnostic_uses_raw_threshold"
    elif bool(train_h0.size) and float(np.max(train_h0)) <= 0.0:
        policy = "finite_sample_conservative"
        if validation_h0.size and float(np.max(validation_h0)) > 0.0:
            threshold = max(raw_threshold, float(np.nextafter(np.max(validation_h0), np.inf)))
            reason = "train_h0_zero_use_validation_h0_max"
        elif positives.size and float(np.min(positives)) > 0.0:
            threshold = max(raw_threshold, float(np.nextafter(np.min(positives), -np.inf)))
            reason = "train_h0_zero_use_positive_reference"
        else:
            threshold = max(raw_threshold, float(np.nextafter(0.0, np.inf)))
            reason = "train_h0_zero_use_fixed_floor"
    elif (
        bool(train_h0.size)
        and raw_threshold <= float(np.nextafter(0.0, np.inf))
        and positive_train_h0.size <= max(0, allowed_false)
        and validation_h0.size
        and float(np.max(validation_h0)) > 0.0
    ):
        policy = "finite_sample_sparse_support"
        threshold = max(raw_threshold, float(np.nextafter(np.max(validation_h0), np.inf)))
        reason = "train_h0_sparse_use_validation_h0_max"

    return {
        "threshold": float(threshold),
        "raw_threshold": float(raw_threshold),
        "policy": policy,
        "reason": reason,
        "train_h0_max": float(np.max(train_h0)) if train_h0.size else None,
        "validation_h0_max": validation_h0_max,
        "positive_reference": positive_reference,
    }


def _brier(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    return float(np.mean((s - y) ** 2)) if s.size else float("nan")


def _split_rows(
    rows: list[Mapping[str, Any]],
    *,
    split: str,
    target_fpr: float,
    threshold: float,
) -> dict[str, Any]:
    subset = [row for row in rows if str(row["split"]) == split]
    labels = np.asarray([int(row["label"]) for row in subset], dtype=np.int32)
    scores = np.asarray([float(row["score"]) for row in subset], dtype=np.float32)
    if not subset:
        return {
            "split": split,
            "target_fpr": float(target_fpr),
            "threshold": float(threshold),
            "num_examples": 0,
            "pd": None,
            "fpr": None,
            "auc": None,
            "brier": None,
        }
    pos = labels == 1
    neg = labels == 0
    alerts = scores > float(threshold)
    return {
        "split": split,
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "num_examples": int(len(subset)),
        "num_positive": int(pos.sum()),
        "num_negative": int(neg.sum()),
        "pd": float(alerts[pos].mean()) if bool(pos.any()) else None,
        "fpr": float(alerts[neg].mean()) if bool(neg.any()) else None,
        "auc": _auc(scores, labels),
        "brier": _brier(scores, labels),
    }


def _case_rows(clip_rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in clip_rows:
        grouped.setdefault(str(row["case_id"]), []).append(row)
    out: list[dict[str, Any]] = []
    for case_id, rows in sorted(grouped.items()):
        scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float32)
        first = rows[0]
        out.append(
            {
                "case_id": case_id,
                "case_class": str(first["case_class"]),
                "radar_id": str(first["radar_id"]),
                "split": str(first["split"]),
                "label": int(first["label"]),
                "score": float(np.max(scores)),
                "mean_clip_score": float(np.mean(scores)),
                "num_clips": int(len(rows)),
            }
        )
    return out


def _write_csv(rows: list[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def run_hardcases_transfer(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    checkpoint: str | Path | None,
    out_dir: str | Path,
    transfer_config: RVFMTransferConfig = RVFMTransferConfig(),
    max_batches: int | None = None,
) -> dict[str, Any]:
    extracted = extract_transfer_features(
        shard_root=shard_root,
        config=config,
        checkpoint=checkpoint,
        splits=tuple(
            sorted(
                set(transfer_config.train_splits)
                | set(transfer_config.validation_splits)
                | set(transfer_config.test_splits)
            )
        ),
        batch_size=transfer_config.batch_size,
        max_batches=max_batches,
        apply_data_filter=transfer_config.apply_data_filter,
    )
    metadata = list(extracted["metadata"])
    labels: list[int | None] = [
        class_label(
            str(row["case_class"]),
            include_daytime_insect_as_positive=transfer_config.include_daytime_insect_as_positive,
        )
        for row in metadata
    ]
    selected_indices = [idx for idx, label in enumerate(labels) if label is not None]
    if not selected_indices:
        raise ValueError("no labeled H1/H0 examples available for transfer")

    raw_all = np.asarray(extracted["raw"], dtype=np.float32)[selected_indices]
    rvfm_all = None if extracted["rvfm"] is None else np.asarray(extracted["rvfm"], dtype=np.float32)[selected_indices]
    selected_meta = [metadata[idx] for idx in selected_indices]
    y_all = np.asarray([int(labels[idx]) for idx in selected_indices], dtype=np.int32)
    splits = np.asarray([str(row["split"]) for row in selected_meta])
    train_mask = np.isin(splits, np.asarray(transfer_config.train_splits))
    if int(train_mask.sum()) < 2 or len(set(y_all[train_mask].tolist())) < 2:
        raise ValueError("transfer training requires at least one positive and one negative train example")

    feature_matrices: dict[str, np.ndarray] = {"raw": raw_all}
    if rvfm_all is not None:
        feature_matrices["rvfm"] = rvfm_all
        feature_matrices["raw_rvfm"] = np.concatenate([raw_all, rvfm_all], axis=1)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    method_summaries: dict[str, Any] = {}
    all_clip_rows: list[dict[str, Any]] = []
    all_case_rows: list[dict[str, Any]] = []
    for feature_name in transfer_config.feature_sets:
        if feature_name not in feature_matrices:
            continue
        features = feature_matrices[feature_name]
        train_standardized, mu, sigma = _standardize(features[train_mask], features)
        model = _fit_logistic(
            train_standardized[train_mask],
            y_all[train_mask],
            seed=transfer_config.seed,
            epochs=transfer_config.epochs,
            lr=transfer_config.lr,
            weight_decay=transfer_config.weight_decay,
        )
        scores = _predict(model, train_standardized)
        clip_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(selected_meta):
            clip_rows.append(
                {
                    "feature_set": feature_name,
                    "case_id": str(row["case_id"]),
                    "case_class": str(row["case_class"]),
                    "radar_id": str(row["radar_id"]),
                    "split": str(row["split"]),
                    "path": str(row["path"]),
                    "label": int(y_all[idx]),
                    "score": float(scores[idx]),
                }
            )
        case_rows = _case_rows(clip_rows)
        train_h0_case_scores = [
            float(row["score"]) for row in case_rows if row["split"] in transfer_config.train_splits and int(row["label"]) == 0
        ]
        thresholds = {
            str(float(target)): _threshold(train_h0_case_scores, float(target))
            for target in transfer_config.event_fpr_targets
        }
        split_names = tuple(transfer_config.train_splits + transfer_config.validation_splits + transfer_config.test_splits)
        metrics = {
            str(float(target)): [
                _split_rows(
                    case_rows,
                    split=split,
                    target_fpr=float(target),
                    threshold=float(threshold),
                )
                for split in split_names
            ]
            for target, threshold in ((float(key), value) for key, value in thresholds.items())
        }
        method_summaries[feature_name] = {
            "num_features": int(features.shape[1]),
            "num_train_examples": int(train_mask.sum()),
            "thresholds": thresholds,
            "metrics": metrics,
            "standardization_mean_shape": list(mu.shape),
            "standardization_scale_shape": list(sigma.shape),
        }
        all_clip_rows.extend(clip_rows)
        all_case_rows.extend({**row, "feature_set": feature_name} for row in case_rows)

    case_counts: dict[str, int] = {}
    for row in selected_meta:
        key = f"{row['split']}:{row['case_class']}"
        case_counts[key] = case_counts.get(key, 0) + 1
    result = {
        "shard_root": str(shard_root),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "num_labeled_clips": int(len(selected_indices)),
        "num_total_clips": int(len(metadata)),
        "case_class_clip_counts": case_counts,
        "feature_sets": method_summaries,
        "config": {
            "include_daytime_insect_as_positive": transfer_config.include_daytime_insect_as_positive,
            "event_fpr_targets": list(transfer_config.event_fpr_targets),
            "train_splits": list(transfer_config.train_splits),
            "validation_splits": list(transfer_config.validation_splits),
            "test_splits": list(transfer_config.test_splits),
            "epochs": int(transfer_config.epochs),
            "lr": float(transfer_config.lr),
            "weight_decay": float(transfer_config.weight_decay),
            "apply_data_filter": bool(transfer_config.apply_data_filter),
        },
    }
    _write_csv(all_clip_rows, out / "transfer_clip_scores.csv")
    _write_csv(all_case_rows, out / "transfer_case_scores.csv")
    (out / "transfer_metrics.json").write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True), encoding="utf-8")
    return result


def _patch_labels_from_truth(truth_mask: np.ndarray, model_config: RVFMModelConfig) -> np.ndarray:
    truth = np.asarray(truth_mask, dtype=np.float32)
    if truth.ndim != 4:
        raise ValueError(f"expected truth_mask [T,S,A,R], got {truth.shape}")
    if truth.shape[0] < 2:
        raise ValueError("patch transfer requires at least two truth-mask time steps")
    tensor = torch.from_numpy(truth[:-1][None, ..., None])
    patches = patchify_5d(tensor, model_config.patch).patches
    return (patches.reshape(patches.shape[1], -1).amax(dim=1).numpy() > 0).astype(np.int32)


def _patch_grid_shape(x_data: np.ndarray, model_config: RVFMModelConfig) -> tuple[int, int, int, int]:
    x = np.asarray(x_data)
    if x.ndim != 5:
        raise ValueError(f"expected [T,S,A,R,C] shard tensor, got {x.shape}")
    if x.shape[0] < 2:
        raise ValueError("patch transfer requires at least two time steps")
    t_count, sweep_count, azimuth_count, range_count = (int(v) for v in x[:-1].shape[:4])
    pT, pS, pA, pR = model_config.patch.as_tuple()
    if t_count % pT or sweep_count % pS or azimuth_count % pA or range_count % pR:
        raise ValueError(
            "context shape must be divisible by patch size: "
            f"context={(t_count, sweep_count, azimuth_count, range_count)}, patch={(pT, pS, pA, pR)}"
        )
    return (t_count // pT, sweep_count // pS, azimuth_count // pA, range_count // pR)


def _patch_grid_coordinates(grid_shape: tuple[int, int, int, int]) -> list[dict[str, int]]:
    time_count, sweep_count, azimuth_count, range_count = (int(v) for v in grid_shape)
    coords: list[dict[str, int]] = []
    for patch_t in range(time_count):
        for patch_sweep in range(sweep_count):
            for patch_azimuth in range(azimuth_count):
                for patch_range in range(range_count):
                    coords.append(
                        {
                            "patch_t": patch_t,
                            "patch_sweep": patch_sweep,
                            "patch_azimuth": patch_azimuth,
                            "patch_range": patch_range,
                            "patch_grid_t": time_count,
                            "patch_grid_sweep": sweep_count,
                            "patch_grid_azimuth": azimuth_count,
                            "patch_grid_range": range_count,
                        }
                    )
    return coords


def _raw_patch_features(x_data: np.ndarray, valid_mask: np.ndarray, model_config: RVFMModelConfig) -> np.ndarray:
    x = torch.from_numpy(np.asarray(x_data[:-1], dtype=np.float32)[None])
    v = torch.from_numpy(np.asarray(valid_mask[:-1], dtype=bool)[None])
    patches = patchify_5d(x, model_config.patch).patches[0]
    valid = patchify_5d(v.to(dtype=torch.float32), model_config.patch).patches[0] > 0.5
    channels = int(model_config.data_channels)
    values = patches.reshape(patches.shape[0], -1, channels).float()
    mask = valid.reshape(valid.shape[0], -1, channels)
    counts = mask.sum(dim=1).clamp_min(1.0)
    masked_values = torch.where(mask, values, torch.zeros_like(values))
    mean = masked_values.sum(dim=1) / counts
    centered = torch.where(mask, values - mean[:, None, :], torch.zeros_like(values))
    std = torch.sqrt((centered * centered).sum(dim=1) / counts)
    max_values = torch.where(mask, values, torch.full_like(values, -1.0e6)).amax(dim=1)
    max_values = torch.where(torch.isfinite(max_values) & (max_values > -1.0e5), max_values, torch.zeros_like(max_values))
    valid_fraction = mask.float().mean(dim=1)
    return torch.cat((mean, std, max_values, valid_fraction), dim=1).numpy().astype(np.float32)


def _patch_split_metrics(
    rows: list[Mapping[str, Any]],
    *,
    split: str,
    target_fpr: float,
    threshold: float,
) -> dict[str, Any]:
    subset = [row for row in rows if str(row["split"]) == split]
    labels = np.asarray([int(row["label"]) for row in subset], dtype=np.int32)
    scores = np.asarray([float(row["score"]) for row in subset], dtype=np.float32)
    if not subset:
        return {
            "split": split,
            "target_fpr": float(target_fpr),
            "threshold": float(threshold),
            "num_patches": 0,
            "patch_pd": None,
            "patch_fpr": None,
            "auc": None,
            "brier": None,
        }
    pos = labels == 1
    neg = labels == 0
    alerts = scores > float(threshold)
    return {
        "split": split,
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "num_patches": int(len(subset)),
        "num_positive_patches": int(pos.sum()),
        "num_negative_patches": int(neg.sum()),
        "patch_pd": float(alerts[pos].mean()) if bool(pos.any()) else None,
        "patch_fpr": float(alerts[neg].mean()) if bool(neg.any()) else None,
        "auc": _auc(scores, labels),
        "brier": _brier(scores, labels),
    }


def _patch_case_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["case_id"]), []).append(row)
    out: list[dict[str, Any]] = []
    for case_id, case_rows in sorted(grouped.items()):
        scores = np.asarray([float(row["score"]) for row in case_rows], dtype=np.float32)
        labels = np.asarray([int(row["label"]) for row in case_rows], dtype=np.int32)
        first = case_rows[0]
        pos_scores = scores[labels == 1]
        neg_scores = scores[labels == 0]
        out.append(
            {
                "case_id": case_id,
                "case_class": str(first["case_class"]),
                "radar_id": str(first["radar_id"]),
                "split": str(first["split"]),
                "source_case_id": str(first.get("source_case_id", "")),
                "num_patches": int(len(case_rows)),
                "num_positive_patches": int(labels.sum()),
                "max_score": float(np.max(scores)) if scores.size else 0.0,
                "max_positive_score": float(np.max(pos_scores)) if pos_scores.size else None,
                "mean_positive_score": float(np.mean(pos_scores)) if pos_scores.size else None,
                "max_negative_score": float(np.max(neg_scores)) if neg_scores.size else None,
                "mean_negative_score": float(np.mean(neg_scores)) if neg_scores.size else None,
            }
        )
    return out


def _top_mean(scores: np.ndarray, count: int) -> float:
    values = np.sort(np.asarray(scores, dtype=np.float32))[::-1]
    if values.size == 0:
        return 0.0
    k = max(1, min(int(count), int(values.size)))
    return float(values[:k].mean())


def _quantile(scores: np.ndarray, q: float) -> float:
    values = np.asarray(scores, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.quantile(values, float(q)))


def _component_neighbors(
    coord: tuple[int, int, int, int],
    *,
    grid_shape: tuple[int, int, int, int],
) -> Iterable[tuple[int, int, int, int]]:
    patch_t, patch_sweep, patch_azimuth, patch_range = coord
    time_count, sweep_count, azimuth_count, range_count = grid_shape
    for dt in (-1, 0, 1):
        for da in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if dt == 0 and da == 0 and dr == 0:
                    continue
                # Same-time components use 4-neighborhood in azimuth/range; adjacent-time
                # components allow one-patch motion in azimuth/range.
                if dt == 0 and abs(da) + abs(dr) != 1:
                    continue
                next_t = patch_t + dt
                next_range = patch_range + dr
                if next_t < 0 or next_t >= time_count or next_range < 0 or next_range >= range_count:
                    continue
                next_azimuth = (patch_azimuth + da) % max(1, azimuth_count)
                if patch_sweep < 0 or patch_sweep >= sweep_count:
                    continue
                yield (next_t, patch_sweep, next_azimuth, next_range)


def _connected_patch_components(
    rows: list[Mapping[str, Any]],
    *,
    patch_threshold: float,
) -> list[list[Mapping[str, Any]]]:
    active_rows = [row for row in rows if float(row["score"]) > float(patch_threshold)]
    if not active_rows:
        return []
    grid_shape = (
        int(active_rows[0].get("patch_grid_t", 1)),
        int(active_rows[0].get("patch_grid_sweep", 1)),
        int(active_rows[0].get("patch_grid_azimuth", 1)),
        int(active_rows[0].get("patch_grid_range", 1)),
    )
    by_coord: dict[tuple[int, int, int, int], list[Mapping[str, Any]]] = {}
    for row in active_rows:
        coord = (
            int(row.get("patch_t", 0)),
            int(row.get("patch_sweep", 0)),
            int(row.get("patch_azimuth", 0)),
            int(row.get("patch_range", 0)),
        )
        by_coord.setdefault(coord, []).append(row)

    seen: set[tuple[int, int, int, int]] = set()
    components: list[list[Mapping[str, Any]]] = []
    for start in sorted(by_coord):
        if start in seen:
            continue
        queue: deque[tuple[int, int, int, int]] = deque([start])
        seen.add(start)
        coords: list[tuple[int, int, int, int]] = []
        while queue:
            current = queue.popleft()
            coords.append(current)
            for neighbor in _component_neighbors(current, grid_shape=grid_shape):
                if neighbor in by_coord and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        component_rows: list[Mapping[str, Any]] = []
        for coord in coords:
            component_rows.extend(by_coord[coord])
        components.append(component_rows)
    return components


def _component_event_scores(
    rows: list[Mapping[str, Any]],
    *,
    patch_threshold: float,
    min_component_patches: int = 2,
    min_time_patches: int = 2,
) -> dict[str, Any]:
    best_top3 = 0.0
    best_mass = 0.0
    best_excess = 0.0
    best_top3_minus_case_q95 = 0.0
    best_top3_minus_case_q90 = 0.0
    best_top3_minus_rest_q95 = 0.0
    best_top3_minus_rest_q90 = 0.0
    best_top3_minus_rest_top1 = 0.0
    best_excess_over_rest_q95 = 0.0
    max_size = 0
    max_time_span = 0
    kept_components = 0
    all_scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float32)
    case_q95 = _quantile(all_scores, 0.95)
    case_q90 = _quantile(all_scores, 0.90)
    for component in _connected_patch_components(rows, patch_threshold=patch_threshold):
        component_scores = np.asarray([float(row["score"]) for row in component], dtype=np.float32)
        times = {int(row.get("patch_t", 0)) for row in component}
        if component_scores.size < int(min_component_patches) or len(times) < int(min_time_patches):
            continue
        kept_components += 1
        size = int(component_scores.size)
        span = int(max(times) - min(times) + 1) if times else 0
        top3 = _top_mean(component_scores, 3)
        excess = float(np.maximum(component_scores - float(patch_threshold), 0.0).sum())
        mass = float(top3 * math.log1p(size))
        component_coords = {
            (
                int(row.get("patch_t", 0)),
                int(row.get("patch_sweep", 0)),
                int(row.get("patch_azimuth", 0)),
                int(row.get("patch_range", 0)),
            )
            for row in component
        }
        rest_scores = np.asarray(
            [
                float(row["score"])
                for row in rows
                if (
                    int(row.get("patch_t", 0)),
                    int(row.get("patch_sweep", 0)),
                    int(row.get("patch_azimuth", 0)),
                    int(row.get("patch_range", 0)),
                )
                not in component_coords
            ],
            dtype=np.float32,
        )
        rest_q95 = _quantile(rest_scores, 0.95)
        rest_q90 = _quantile(rest_scores, 0.90)
        rest_top1 = _top_mean(rest_scores, 1)
        best_top3 = max(best_top3, top3)
        best_mass = max(best_mass, mass)
        best_excess = max(best_excess, excess)
        best_top3_minus_case_q95 = max(best_top3_minus_case_q95, float(top3 - case_q95))
        best_top3_minus_case_q90 = max(best_top3_minus_case_q90, float(top3 - case_q90))
        best_top3_minus_rest_q95 = max(best_top3_minus_rest_q95, float(top3 - rest_q95))
        best_top3_minus_rest_q90 = max(best_top3_minus_rest_q90, float(top3 - rest_q90))
        best_top3_minus_rest_top1 = max(best_top3_minus_rest_top1, float(top3 - rest_top1))
        if component_scores.size:
            best_excess_over_rest_q95 = max(
                best_excess_over_rest_q95,
                float(np.maximum(component_scores - rest_q95, 0.0).sum() / float(component_scores.size)),
            )
        max_size = max(max_size, size)
        max_time_span = max(max_time_span, span)
    return {
        "component_top3_mean": float(best_top3),
        "component_mass_top3": float(best_mass),
        "component_excess_mass": float(best_excess),
        "component_top3_minus_case_q95": float(best_top3_minus_case_q95),
        "component_top3_minus_case_q90": float(best_top3_minus_case_q90),
        "component_top3_minus_rest_q95": float(best_top3_minus_rest_q95),
        "component_top3_minus_rest_q90": float(best_top3_minus_rest_q90),
        "component_top3_minus_rest_top1": float(best_top3_minus_rest_top1),
        "component_excess_over_rest_q95": float(best_excess_over_rest_q95),
        "component_count": int(kept_components),
        "max_component_patches": int(max_size),
        "max_component_time_patches": int(max_time_span),
    }


def _patch_event_case_rows(
    rows: list[Mapping[str, Any]],
    *,
    patch_thresholds: Mapping[str, float],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["case_id"]), []).append(row)

    out: list[dict[str, Any]] = []
    for case_id, case_rows in sorted(grouped.items()):
        first = case_rows[0]
        scores = np.asarray([float(row["score"]) for row in case_rows], dtype=np.float32)
        labels = np.asarray([int(row["label"]) for row in case_rows], dtype=np.int32)
        case_label = 1 if str(first["case_class"]) == "H1_SYNTH_INJECTED" else 0
        positive_scores = scores[labels == 1]
        for target, patch_threshold in patch_thresholds.items():
            clip_component_summary = {
                "component_top3_mean": 0.0,
                "component_mass_top3": 0.0,
                "component_excess_mass": 0.0,
                "component_top3_minus_case_q95": 0.0,
                "component_top3_minus_case_q90": 0.0,
                "component_top3_minus_rest_q95": 0.0,
                "component_top3_minus_rest_q90": 0.0,
                "component_top3_minus_rest_top1": 0.0,
                "component_excess_over_rest_q95": 0.0,
                "component_count": 0,
                "max_component_patches": 0,
                "max_component_time_patches": 0,
            }
            large_clip_component_summary = {
                "component_top3_mean": 0.0,
                "component_mass_top3": 0.0,
                "component_excess_mass": 0.0,
                "component_top3_minus_case_q95": 0.0,
                "component_top3_minus_case_q90": 0.0,
                "component_top3_minus_rest_q95": 0.0,
                "component_top3_minus_rest_q90": 0.0,
                "component_top3_minus_rest_top1": 0.0,
                "component_excess_over_rest_q95": 0.0,
            }
            by_path: dict[str, list[Mapping[str, Any]]] = {}
            for row in case_rows:
                by_path.setdefault(str(row["path"]), []).append(row)
            for clip_rows in by_path.values():
                component_summary = _component_event_scores(clip_rows, patch_threshold=float(patch_threshold))
                large_component_summary = _component_event_scores(
                    clip_rows,
                    patch_threshold=float(patch_threshold),
                    min_component_patches=100,
                    min_time_patches=4,
                )
                clip_component_summary["component_count"] += int(component_summary["component_count"])
                for key in (
                    "component_top3_mean",
                    "component_mass_top3",
                    "component_excess_mass",
                    "component_top3_minus_case_q95",
                    "component_top3_minus_case_q90",
                    "component_top3_minus_rest_q95",
                    "component_top3_minus_rest_q90",
                    "component_top3_minus_rest_top1",
                    "component_excess_over_rest_q95",
                ):
                    clip_component_summary[key] = max(float(clip_component_summary[key]), float(component_summary[key]))
                    large_clip_component_summary[key] = max(
                        float(large_clip_component_summary[key]),
                        float(large_component_summary[key]),
                    )
                for key in ("max_component_patches", "max_component_time_patches"):
                    clip_component_summary[key] = max(int(clip_component_summary[key]), int(component_summary[key]))

            scorer_values = {
                "component_top3_mean": float(clip_component_summary["component_top3_mean"]),
                "component_mass_top3": float(clip_component_summary["component_mass_top3"]),
                "component_excess_mass": float(clip_component_summary["component_excess_mass"]),
                "large_component_top3_mean": float(large_clip_component_summary["component_top3_mean"]),
                "large_component_mass_top3": float(large_clip_component_summary["component_mass_top3"]),
                "large_component_excess_mass": float(large_clip_component_summary["component_excess_mass"]),
                "background_norm_large_component_top3_minus_case_q95": float(
                    large_clip_component_summary["component_top3_minus_case_q95"]
                ),
                "background_norm_large_component_top3_minus_case_q90": float(
                    large_clip_component_summary["component_top3_minus_case_q90"]
                ),
                "background_norm_large_component_top3_minus_rest_q95": float(
                    large_clip_component_summary["component_top3_minus_rest_q95"]
                ),
                "background_norm_large_component_top3_minus_rest_q90": float(
                    large_clip_component_summary["component_top3_minus_rest_q90"]
                ),
                "background_norm_large_component_top3_minus_rest_top1": float(
                    large_clip_component_summary["component_top3_minus_rest_top1"]
                ),
                "background_norm_large_component_excess_over_rest_q95": float(
                    large_clip_component_summary["component_excess_over_rest_q95"]
                ),
                "top5_mean": _top_mean(scores, 5),
                "top1pct_mean": _top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))),
                "background_norm_top1pct_minus_q95": float(
                    _top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))) - _quantile(scores, 0.95)
                ),
                "background_norm_top1pct_minus_q90": float(
                    _top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))) - _quantile(scores, 0.90)
                ),
                "background_norm_top1pct_minus_q50": float(
                    _top_mean(scores, max(1, int(math.ceil(0.01 * int(scores.size))))) - _quantile(scores, 0.50)
                ),
                "background_norm_top5_minus_q95": float(_top_mean(scores, 5) - _quantile(scores, 0.95)),
                "background_norm_top5_minus_q90": float(_top_mean(scores, 5) - _quantile(scores, 0.90)),
                "background_norm_max_minus_q99": float(_top_mean(scores, 1) - _quantile(scores, 0.99)),
            }
            for scorer, event_score in scorer_values.items():
                out.append(
                    {
                        "feature_set": str(first["feature_set"]),
                        "case_id": case_id,
                        "case_class": str(first["case_class"]),
                        "radar_id": str(first["radar_id"]),
                        "split": str(first["split"]),
                        "source_case_id": str(first.get("source_case_id", "")),
                        "is_source_control": bool(first.get("is_source_control", False)),
                        "event_role": str(first.get("event_role", "")),
                        "target_fpr": float(target),
                        "patch_threshold": float(patch_threshold),
                        "event_scorer": scorer,
                        "event_score": float(event_score),
                        "case_label": int(case_label),
                        "num_patches": int(scores.size),
                        "num_positive_patches": int(labels.sum()),
                        "max_positive_score": float(np.max(positive_scores)) if positive_scores.size else None,
                        "component_count": int(clip_component_summary["component_count"]),
                        "max_component_patches": int(clip_component_summary["max_component_patches"]),
                        "max_component_time_patches": int(clip_component_summary["max_component_time_patches"]),
                    }
                )
    return out


def _source_delta_event_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    index: dict[tuple[float, str, str], Mapping[str, Any]] = {}
    for row in rows:
        scorer = str(row["event_scorer"])
        if scorer not in BASE_PATCH_EVENT_SCORERS:
            continue
        key = (float(row["target_fpr"]), scorer, str(row["case_id"]))
        index[key] = row

    out = [dict(row) for row in rows]
    for row in rows:
        scorer = str(row["event_scorer"])
        if scorer not in BASE_PATCH_EVENT_SCORERS:
            continue
        source_case_id = str(row.get("source_case_id", "")) or str(row["case_id"])
        source = index.get((float(row["target_fpr"]), scorer, source_case_id))
        if source is None:
            continue
        source_score = float(source["event_score"])
        delta = float(row["event_score"]) - source_score
        out.append(
            {
                **dict(row),
                "event_scorer": f"source_delta_{scorer}",
                "event_score": delta,
                "source_event_score": source_score,
                "source_event_found": True,
            }
        )
    return out


def _event_split_metrics(
    rows: list[Mapping[str, Any]],
    *,
    split: str,
    target_fpr: float,
    threshold: float,
    raw_threshold: float,
    threshold_policy: str,
    threshold_reason: str,
    threshold_validation_h0_max: float | None,
    threshold_positive_reference: float | None,
    scorer: str,
) -> dict[str, Any]:
    subset = [row for row in rows if str(row["split"]) == split and str(row["event_scorer"]) == scorer]
    labels = np.asarray([int(row["case_label"]) for row in subset], dtype=np.int32)
    scores = np.asarray([float(row["event_score"]) for row in subset], dtype=np.float32)
    if not subset:
        return {
            "split": split,
            "target_fpr": float(target_fpr),
            "event_scorer": scorer,
            "event_threshold": float(threshold),
            "event_threshold_raw": float(raw_threshold),
            "event_threshold_policy": threshold_policy,
            "event_threshold_reason": threshold_reason,
            "event_threshold_validation_h0_max": threshold_validation_h0_max,
            "event_threshold_positive_reference": threshold_positive_reference,
            "num_cases": 0,
            "num_positive_cases": 0,
            "num_negative_cases": 0,
            "num_non_source_negative_cases": 0,
            "num_source_control_negative_cases": 0,
            "event_pd": None,
            "event_fpr": None,
            "event_fpr_non_source_h0": None,
            "event_fpr_source_control_h0": None,
            "auc": None,
            "brier": None,
            "h0_fpr_by_class": {},
            "h0_fpr_by_class_non_source": {},
        }
    pos = labels == 1
    neg = labels == 0
    alerts = scores > float(threshold)
    source_control_neg = neg & np.asarray([bool(row.get("is_source_control", False)) for row in subset], dtype=bool)
    non_source_neg = neg & ~source_control_neg
    h0_fpr_by_class: dict[str, float] = {}
    h0_fpr_by_class_non_source: dict[str, float] = {}
    for case_class in sorted({str(row["case_class"]) for row in subset if int(row["case_label"]) == 0}):
        class_mask = np.asarray([str(row["case_class"]) == case_class for row in subset], dtype=bool)
        denom = neg & class_mask
        if bool(denom.any()):
            h0_fpr_by_class[case_class] = float(alerts[denom].mean())
        non_source_denom = non_source_neg & class_mask
        if bool(non_source_denom.any()):
            h0_fpr_by_class_non_source[case_class] = float(alerts[non_source_denom].mean())
    return {
        "split": split,
        "target_fpr": float(target_fpr),
        "event_scorer": scorer,
        "event_threshold": float(threshold),
        "event_threshold_raw": float(raw_threshold),
        "event_threshold_policy": threshold_policy,
        "event_threshold_reason": threshold_reason,
        "event_threshold_validation_h0_max": threshold_validation_h0_max,
        "event_threshold_positive_reference": threshold_positive_reference,
        "num_cases": int(len(subset)),
        "num_positive_cases": int(pos.sum()),
        "num_negative_cases": int(neg.sum()),
        "num_non_source_negative_cases": int(non_source_neg.sum()),
        "num_source_control_negative_cases": int(source_control_neg.sum()),
        "event_pd": float(alerts[pos].mean()) if bool(pos.any()) else None,
        "event_fpr": float(alerts[neg].mean()) if bool(neg.any()) else None,
        "event_fpr_non_source_h0": float(alerts[non_source_neg].mean()) if bool(non_source_neg.any()) else None,
        "event_fpr_source_control_h0": float(alerts[source_control_neg].mean()) if bool(source_control_neg.any()) else None,
        "auc": _auc(scores, labels),
        "brier": _brier(scores, labels),
        "h0_fpr_by_class": h0_fpr_by_class,
        "h0_fpr_by_class_non_source": h0_fpr_by_class_non_source,
    }


def _matched_source_rows(patch_rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_case: dict[str, list[Mapping[str, Any]]] = {}
    for row in patch_rows:
        by_case.setdefault(str(row["case_id"]), []).append(row)
    out: list[dict[str, Any]] = []
    for case_id, case_rows in sorted(by_case.items()):
        first = case_rows[0]
        if str(first["case_class"]) != "H1_SYNTH_INJECTED":
            continue
        source_case_id = str(first.get("source_case_id", ""))
        source_rows = by_case.get(source_case_id, [])
        positive_scores = np.asarray([float(row["score"]) for row in case_rows if int(row["label"]) == 1], dtype=np.float32)
        source_scores = np.asarray([float(row["score"]) for row in source_rows], dtype=np.float32)
        if positive_scores.size == 0 or source_scores.size == 0:
            out.append(
                {
                    "feature_set": str(first["feature_set"]),
                    "case_id": case_id,
                    "split": str(first["split"]),
                    "source_case_id": source_case_id,
                    "source_found": bool(source_scores.size),
                }
            )
            continue
        pos_max = float(np.max(positive_scores))
        source_max = float(np.max(source_scores))
        source_q99 = float(np.quantile(source_scores, 0.99))
        out.append(
            {
                "feature_set": str(first["feature_set"]),
                "case_id": case_id,
                "split": str(first["split"]),
                "source_case_id": source_case_id,
                "source_found": True,
                "positive_patch_max": pos_max,
                "source_patch_max": source_max,
                "source_patch_q99": source_q99,
                "lift_vs_source_max": float(pos_max - source_max),
                "lift_vs_source_q99": float(pos_max - source_q99),
                "positive_gt_source_max": bool(pos_max > source_max),
                "positive_gt_source_q99": bool(pos_max > source_q99),
            }
        )
    return out


def _matched_source_summary(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    found = [row for row in rows if bool(row.get("source_found"))]
    if not found:
        return {"num_matched_cases": 0}
    lift_max = np.asarray([float(row["lift_vs_source_max"]) for row in found], dtype=np.float32)
    lift_q99 = np.asarray([float(row["lift_vs_source_q99"]) for row in found], dtype=np.float32)
    return {
        "num_matched_cases": int(len(found)),
        "positive_gt_source_max_fraction": float(np.mean([bool(row["positive_gt_source_max"]) for row in found])),
        "positive_gt_source_q99_fraction": float(np.mean([bool(row["positive_gt_source_q99"]) for row in found])),
        "median_lift_vs_source_max": float(np.median(lift_max)),
        "median_lift_vs_source_q99": float(np.median(lift_q99)),
    }


def _extract_patch_transfer_features(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    checkpoint: str | Path | None,
    splits: Iterable[str] | None,
    apply_data_filter: bool,
) -> dict[str, Any]:
    shards = find_npz_shards(shard_root)
    if splits is not None:
        shards = filter_npz_shards_by_metadata(shards, splits=splits)
    if apply_data_filter and config.data_filter.enabled:
        shards = filter_npz_shards_by_quality(shards, config.data_filter)
    if not shards:
        raise ValueError(f"no RVFM shards available under {shard_root}")

    synthetic_source_case_ids: set[str] = set()
    for shard in shards:
        shard_metadata = load_npz_shard_metadata(shard)
        if str(shard_metadata.get("case_class", shard_metadata.get("category", "unknown"))) != "H1_SYNTH_INJECTED":
            continue
        case_id = str(shard_metadata.get("case_id", Path(shard).parent.name))
        source_case_id = str(shard_metadata.get("source_case_id", shard_metadata.get("derived_from_case_id", "")))
        if source_case_id and source_case_id != case_id:
            synthetic_source_case_ids.add(source_case_id)

    device = resolve_device(config.runtime.device)
    model = None if checkpoint is None else _load_next_checkpoint(checkpoint, model_config=config.model, device=device)
    raw_rows: list[np.ndarray] = []
    rvfm_rows: list[np.ndarray] = []
    labels: list[int] = []
    metadata_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    with torch.no_grad():
        for shard in shards:
            clip = load_npz_shard(shard)
            case_class = str(clip.metadata.get("case_class", "unknown"))
            case_id = str(clip.metadata.get("case_id", Path(shard).parent.name))
            is_h0 = case_class in NEGATIVE_CLASSES
            is_injected = case_class == "H1_SYNTH_INJECTED"
            is_source_control = bool(is_h0 and case_id in synthetic_source_case_ids)
            event_role = (
                "synthetic_source_control"
                if is_source_control
                else ("synthetic_injection" if is_injected else ("ordinary_h0" if is_h0 else "other"))
            )
            if not is_h0 and not is_injected:
                continue
            if is_injected and clip.truth_mask is None:
                skipped.append({"path": str(shard), "reason": "injected shard has no truth_mask"})
                continue
            raw_features = _raw_patch_features(clip.x_data, clip.valid_mask, config.model)
            grid_shape = _patch_grid_shape(clip.x_data, config.model)
            patch_coords = _patch_grid_coordinates(grid_shape)
            if len(patch_coords) != int(raw_features.shape[0]):
                skipped.append({"path": str(shard), "reason": "patch coordinate count does not match raw feature count"})
                continue
            if is_h0:
                patch_labels = np.zeros((raw_features.shape[0],), dtype=np.int32)
            else:
                patch_labels = _patch_labels_from_truth(np.asarray(clip.truth_mask, dtype=bool), config.model)
            if patch_labels.shape[0] != raw_features.shape[0]:
                skipped.append({"path": str(shard), "reason": "patch label count does not match raw feature count"})
                continue
            rvfm_features = None
            if model is not None:
                x_data = torch.from_numpy(clip.x_data[None]).to(device)
                x_aux = torch.from_numpy(clip.x_aux[None]).to(device)
                valid = torch.from_numpy(clip.valid_mask[None]).to(device)
                with autocast_context(device, config.runtime.precision):
                    output = model(x_data, x_aux, valid_mask=valid)
                rvfm_features = output.latent_context[0].detach().float().cpu().numpy().astype(np.float32)
                if rvfm_features.shape[0] != raw_features.shape[0]:
                    skipped.append({"path": str(shard), "reason": "latent token count does not match raw feature count"})
                    continue
            raw_rows.append(raw_features)
            if rvfm_features is not None:
                rvfm_rows.append(rvfm_features)
            labels.extend(int(v) for v in patch_labels.tolist())
            clip_id = str(clip.metadata.get("clip_id", Path(shard).stem))
            clip_index = int(clip.metadata.get("clip_index", 0) or 0)
            for patch_idx, label in enumerate(patch_labels.tolist()):
                metadata_rows.append(
                    {
                        "path": str(shard),
                        "clip_id": clip_id,
                        "clip_index": clip_index,
                        "patch_index": int(patch_idx),
                        **patch_coords[patch_idx],
                        "case_id": case_id,
                        "case_class": case_class,
                        "radar_id": str(clip.metadata.get("radar_id", clip.metadata.get("site_id", "UNKNOWN"))),
                        "split": str(clip.metadata.get("split", "unknown")),
                        "source_case_id": str(
                            clip.metadata.get(
                                "source_case_id",
                                clip.metadata.get("derived_from_case_id", clip.metadata.get("case_id", "")),
                            )
                        ),
                        "label": int(label),
                        "is_source_control": bool(is_source_control),
                        "event_role": event_role,
                    }
                )
    if not raw_rows:
        raise ValueError("no patch transfer examples were extracted")
    raw = np.concatenate(raw_rows, axis=0).astype(np.float32)
    rvfm = np.concatenate(rvfm_rows, axis=0).astype(np.float32) if rvfm_rows else None
    return {
        "raw": raw,
        "rvfm": rvfm,
        "labels": np.asarray(labels, dtype=np.int32),
        "metadata": metadata_rows,
        "skipped": skipped,
        "synthetic_source_case_ids": sorted(synthetic_source_case_ids),
    }


def run_hardcases_patch_transfer(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    checkpoint: str | Path | None,
    out_dir: str | Path,
    transfer_config: RVFMTransferConfig = RVFMTransferConfig(),
) -> dict[str, Any]:
    extracted = _extract_patch_transfer_features(
        shard_root=shard_root,
        config=config,
        checkpoint=checkpoint,
        splits=tuple(
            sorted(
                set(transfer_config.train_splits)
                | set(transfer_config.validation_splits)
                | set(transfer_config.test_splits)
            )
        ),
        apply_data_filter=transfer_config.apply_data_filter,
    )
    metadata = list(extracted["metadata"])
    y_all = np.asarray(extracted["labels"], dtype=np.int32)
    splits = np.asarray([str(row["split"]) for row in metadata])
    train_mask = np.isin(splits, np.asarray(transfer_config.train_splits))
    if int(train_mask.sum()) < 2 or len(set(y_all[train_mask].tolist())) < 2:
        raise ValueError("patch transfer training requires at least one positive and one negative train patch")

    raw_all = np.asarray(extracted["raw"], dtype=np.float32)
    rvfm_all = None if extracted["rvfm"] is None else np.asarray(extracted["rvfm"], dtype=np.float32)
    feature_matrices: dict[str, np.ndarray] = {"raw": raw_all}
    if rvfm_all is not None:
        feature_matrices["rvfm"] = rvfm_all
        feature_matrices["raw_rvfm"] = np.concatenate([raw_all, rvfm_all], axis=1)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    method_summaries: dict[str, Any] = {}
    all_patch_rows: list[dict[str, Any]] = []
    all_case_rows: list[dict[str, Any]] = []
    all_event_rows: list[dict[str, Any]] = []
    all_matched_rows: list[dict[str, Any]] = []
    for feature_name in transfer_config.feature_sets:
        if feature_name not in feature_matrices:
            continue
        features = feature_matrices[feature_name]
        standardized, mu, sigma = _standardize(features[train_mask], features)
        model = _fit_logistic(
            standardized[train_mask],
            y_all[train_mask],
            seed=transfer_config.seed,
            epochs=transfer_config.epochs,
            lr=transfer_config.lr,
            weight_decay=transfer_config.weight_decay,
        )
        scores = _predict(model, standardized)
        patch_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(metadata):
            patch_rows.append(
                {
                    "feature_set": feature_name,
                    **dict(row),
                    "score": float(scores[idx]),
                }
            )
        train_h0_scores = [
            float(row["score"]) for row in patch_rows if row["split"] in transfer_config.train_splits and int(row["label"]) == 0
        ]
        thresholds = {
            str(float(target)): _threshold(train_h0_scores, float(target))
            for target in transfer_config.event_fpr_targets
        }
        split_names = tuple(transfer_config.train_splits + transfer_config.validation_splits + transfer_config.test_splits)
        metrics = {
            str(float(target)): [
                _patch_split_metrics(
                    patch_rows,
                    split=split,
                    target_fpr=float(target),
                    threshold=float(threshold),
                )
                for split in split_names
            ]
            for target, threshold in ((float(key), value) for key, value in thresholds.items())
        }
        case_rows = _patch_case_rows(patch_rows)
        event_rows = _source_delta_event_rows(_patch_event_case_rows(patch_rows, patch_thresholds=thresholds))
        event_thresholds: dict[str, dict[str, float]] = {}
        event_threshold_details: dict[str, dict[str, dict[str, Any]]] = {}
        event_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for target in thresholds:
            target_rows = [row for row in event_rows if str(float(row["target_fpr"])) == str(float(target))]
            event_thresholds[str(float(target))] = {}
            event_threshold_details[str(float(target))] = {}
            event_metrics[str(float(target))] = {}
            for scorer in PATCH_EVENT_SCORERS:
                train_h0_event_scores = [
                    float(row["event_score"])
                    for row in target_rows
                    if row["split"] in transfer_config.train_splits
                    and int(row["case_label"]) == 0
                    and str(row["event_scorer"]) == scorer
                ]
                validation_h0_event_scores = [
                    float(row["event_score"])
                    for row in target_rows
                    if row["split"] in transfer_config.validation_splits
                    and int(row["case_label"]) == 0
                    and str(row["event_scorer"]) == scorer
                ]
                calibration_positive_event_scores = [
                    float(row["event_score"])
                    for row in target_rows
                    if row["split"] in tuple(transfer_config.train_splits + transfer_config.validation_splits)
                    and int(row["case_label"]) == 1
                    and str(row["event_scorer"]) == scorer
                ]
                threshold_info = _event_threshold_policy(
                    train_h0_scores=train_h0_event_scores,
                    validation_h0_scores=validation_h0_event_scores,
                    calibration_positive_scores=calibration_positive_event_scores,
                    target_fpr=float(target),
                    scorer=scorer,
                )
                event_threshold = float(threshold_info["threshold"])
                event_thresholds[str(float(target))][scorer] = event_threshold
                event_threshold_details[str(float(target))][scorer] = dict(threshold_info)
                for row in target_rows:
                    if str(row["event_scorer"]) == scorer:
                        row["event_threshold"] = float(event_threshold)
                        row["event_threshold_raw"] = float(threshold_info["raw_threshold"])
                        row["event_threshold_policy"] = str(threshold_info["policy"])
                        row["event_threshold_reason"] = str(threshold_info["reason"])
                        row["event_threshold_validation_h0_max"] = threshold_info["validation_h0_max"]
                        row["event_threshold_positive_reference"] = threshold_info["positive_reference"]
                        row["event_alert"] = bool(float(row["event_score"]) > float(event_threshold))
                event_metrics[str(float(target))][scorer] = [
                    _event_split_metrics(
                        target_rows,
                        split=split,
                        target_fpr=float(target),
                        threshold=float(event_threshold),
                        raw_threshold=float(threshold_info["raw_threshold"]),
                        threshold_policy=str(threshold_info["policy"]),
                        threshold_reason=str(threshold_info["reason"]),
                        threshold_validation_h0_max=threshold_info["validation_h0_max"],
                        threshold_positive_reference=threshold_info["positive_reference"],
                        scorer=scorer,
                    )
                    for split in split_names
                ]
        matched_rows = _matched_source_rows(patch_rows)
        method_summaries[feature_name] = {
            "num_features": int(features.shape[1]),
            "num_train_patches": int(train_mask.sum()),
            "num_train_positive_patches": int(y_all[train_mask].sum()),
            "num_synthetic_source_control_cases": int(len(set(extracted["synthetic_source_case_ids"]))),
            "thresholds": thresholds,
            "metrics": metrics,
            "event_thresholds": event_thresholds,
            "event_threshold_details": event_threshold_details,
            "event_metrics": event_metrics,
            "matched_source": _matched_source_summary(matched_rows),
            "standardization_mean_shape": list(mu.shape),
            "standardization_scale_shape": list(sigma.shape),
        }
        all_patch_rows.extend(patch_rows)
        all_case_rows.extend({**row, "feature_set": feature_name} for row in case_rows)
        all_event_rows.extend(event_rows)
        all_matched_rows.extend(matched_rows)

    result = {
        "shard_root": str(shard_root),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "num_patches": int(len(y_all)),
        "num_positive_patches": int(y_all.sum()),
        "num_negative_patches": int(len(y_all) - int(y_all.sum())),
        "num_skipped_shards": int(len(extracted["skipped"])),
        "skipped_shards": extracted["skipped"],
        "synthetic_source_case_ids": extracted["synthetic_source_case_ids"],
        "num_synthetic_source_control_cases": int(len(set(extracted["synthetic_source_case_ids"]))),
        "feature_sets": method_summaries,
        "config": {
            "event_fpr_targets": list(transfer_config.event_fpr_targets),
            "train_splits": list(transfer_config.train_splits),
            "validation_splits": list(transfer_config.validation_splits),
            "test_splits": list(transfer_config.test_splits),
            "epochs": int(transfer_config.epochs),
            "lr": float(transfer_config.lr),
            "weight_decay": float(transfer_config.weight_decay),
            "apply_data_filter": bool(transfer_config.apply_data_filter),
        },
    }
    _write_csv(all_patch_rows, out / "patch_transfer_patch_scores.csv")
    _write_csv(all_case_rows, out / "patch_transfer_case_scores.csv")
    _write_csv(all_event_rows, out / "patch_transfer_event_scores.csv")
    _write_csv(all_matched_rows, out / "patch_transfer_matched_source.csv")
    (out / "patch_transfer_metrics.json").write_text(
        json.dumps(_json_safe(result), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return result
