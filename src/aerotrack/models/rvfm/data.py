from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from .tensorize import load_npz_shard, load_npz_shard_metadata


def find_npz_shards(root: str | Path) -> tuple[Path, ...]:
    root = Path(root)
    if root.is_file():
        return (root,)
    return tuple(sorted(path for path in root.rglob("*.npz") if path.is_file()))


def filter_npz_shards_by_metadata(
    shards: Iterable[str | Path],
    *,
    splits: Iterable[str] | None = None,
    case_classes: Iterable[str] | None = None,
    exclude_case_classes: Iterable[str] | None = None,
) -> tuple[Path, ...]:
    split_set = None if splits is None else {str(value) for value in splits}
    class_set = None if case_classes is None else {str(value) for value in case_classes}
    excluded_class_set = None if exclude_case_classes is None else {str(value) for value in exclude_case_classes}
    filtered: list[Path] = []

    for shard in shards:
        path = Path(shard)
        metadata = load_npz_shard_metadata(path)
        split = str(metadata.get("split", "unknown"))
        case_class = str(metadata.get("case_class", metadata.get("category", "unknown")))
        if split_set is not None and split not in split_set:
            continue
        if class_set is not None and case_class not in class_set:
            continue
        if excluded_class_set is not None and case_class in excluded_class_set:
            continue
        filtered.append(path)

    return tuple(filtered)


@dataclass(frozen=True)
class RVFMShardFilterConfig:
    min_target_valid_fraction: float | None = None
    min_target_reflectivity_valid_fraction: float | None = None
    min_next_persistence_mse: float | None = None
    min_next_reflectivity_persistence_mse: float | None = None
    require_real_target: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.require_real_target) or any(
            value is not None
            for value in (
                self.min_target_valid_fraction,
                self.min_target_reflectivity_valid_fraction,
                self.min_next_persistence_mse,
                self.min_next_reflectivity_persistence_mse,
            )
        )


def shard_filter_config_from_mapping(data: Mapping[str, object]) -> RVFMShardFilterConfig:
    def optional_float(key: str) -> float | None:
        value = data.get(key)
        return None if value is None else float(value)

    return RVFMShardFilterConfig(
        min_target_valid_fraction=optional_float("min_target_valid_fraction"),
        min_target_reflectivity_valid_fraction=optional_float("min_target_reflectivity_valid_fraction"),
        min_next_persistence_mse=optional_float("min_next_persistence_mse"),
        min_next_reflectivity_persistence_mse=optional_float("min_next_reflectivity_persistence_mse"),
        require_real_target=bool(data.get("require_real_target", False)),
    )


def _fraction(mask: np.ndarray) -> float:
    return float(np.asarray(mask, dtype=bool).mean())


def _channel_mse(
    *,
    x_data: np.ndarray,
    valid_mask: np.ndarray,
    channel_index: int,
) -> tuple[float | None, int]:
    if x_data.shape[0] < 2:
        return None, 0
    target = np.asarray(x_data[-1, ..., channel_index], dtype=np.float32)
    previous = np.asarray(x_data[-2, ..., channel_index], dtype=np.float32)
    valid = np.asarray(valid_mask[-1, ..., channel_index], dtype=bool) & np.asarray(
        valid_mask[-2, ..., channel_index],
        dtype=bool,
    )
    count = int(valid.sum())
    if count <= 0:
        return None, 0
    delta = target[valid] - previous[valid]
    return float(np.mean(delta * delta)), count


def compute_npz_shard_quality(shard: str | Path) -> dict[str, object]:
    path = Path(shard)
    clip = load_npz_shard(path)
    channels = tuple(clip.data_channels)
    valid = np.asarray(clip.valid_mask, dtype=bool)
    physical_indices = tuple(idx for idx, name in enumerate(channels) if name != "valid_mask")
    ref_idx = channels.index("reflectivity_dbz") if "reflectivity_dbz" in channels else None
    metadata = dict(clip.metadata)
    target_index = int(valid.shape[0] - 1)
    original_time_count = metadata.get("original_time_count")
    if original_time_count is None:
        input_shape = metadata.get("input_shape")
        if isinstance(input_shape, list) and input_shape:
            original_time_count = input_shape[0]
    try:
        real_time_count = int(original_time_count)
    except (TypeError, ValueError):
        real_time_count = int(valid.shape[0])
    target_is_padded = target_index >= real_time_count

    target_valid_fraction = _fraction(valid[-1]) if valid.shape[0] else 0.0
    target_physical_valid_fraction = (
        _fraction(valid[-1, ..., physical_indices]) if physical_indices and valid.shape[0] else 0.0
    )
    target_reflectivity_valid_fraction = (
        _fraction(valid[-1, ..., ref_idx]) if ref_idx is not None and valid.shape[0] else None
    )

    channel_mse: dict[str, float | None] = {}
    channel_counts: dict[str, int] = {}
    sum_sq = 0.0
    count = 0
    for idx, name in enumerate(channels):
        mse, channel_count = _channel_mse(x_data=clip.x_data, valid_mask=valid, channel_index=idx)
        channel_mse[name] = mse
        channel_counts[name] = channel_count
        if mse is not None and channel_count > 0:
            sum_sq += float(mse) * float(channel_count)
            count += channel_count

    return {
        "path": str(path),
        "case_id": str(metadata.get("case_id", path.parent.name)),
        "case_class": str(metadata.get("case_class", metadata.get("category", "unknown"))),
        "radar_id": str(metadata.get("radar_id", metadata.get("site_id", "UNKNOWN"))),
        "split": str(metadata.get("split", "unknown")),
        "shape": list(clip.shape),
        "real_time_count": real_time_count,
        "target_time_index": target_index,
        "target_is_padded": bool(target_is_padded),
        "valid_fraction": _fraction(valid),
        "target_valid_fraction": target_valid_fraction,
        "target_physical_valid_fraction": target_physical_valid_fraction,
        "target_reflectivity_valid_fraction": target_reflectivity_valid_fraction,
        "next_persistence_mse": None if count <= 0 else sum_sq / float(count),
        "next_persistence_valid_count": count,
        "next_persistence_mse_by_channel": channel_mse,
        "next_persistence_valid_count_by_channel": channel_counts,
    }


def shard_passes_quality_filter(
    quality: Mapping[str, object],
    config: RVFMShardFilterConfig,
) -> bool:
    if not config.enabled:
        return True
    if config.require_real_target and bool(quality.get("target_is_padded", False)):
        return False

    def value(key: str) -> float | None:
        raw = quality.get(key)
        if raw is None:
            return None
        parsed = float(raw)
        return parsed if np.isfinite(parsed) else None

    if config.min_target_valid_fraction is not None:
        if (value("target_valid_fraction") or 0.0) < float(config.min_target_valid_fraction):
            return False
    if config.min_target_reflectivity_valid_fraction is not None:
        if (value("target_reflectivity_valid_fraction") or 0.0) < float(
            config.min_target_reflectivity_valid_fraction
        ):
            return False
    if config.min_next_persistence_mse is not None:
        if (value("next_persistence_mse") or 0.0) < float(config.min_next_persistence_mse):
            return False
    if config.min_next_reflectivity_persistence_mse is not None:
        channel_mse = quality.get("next_persistence_mse_by_channel", {})
        raw = channel_mse.get("reflectivity_dbz") if isinstance(channel_mse, Mapping) else None
        reflectivity = None if raw is None else float(raw)
        if reflectivity is None or not np.isfinite(reflectivity):
            return False
        if reflectivity < float(config.min_next_reflectivity_persistence_mse):
            return False
    return True


def filter_npz_shards_by_quality(
    shards: Iterable[str | Path],
    config: RVFMShardFilterConfig,
) -> tuple[Path, ...]:
    if not config.enabled:
        return tuple(Path(shard) for shard in shards)
    filtered: list[Path] = []
    for shard in shards:
        path = Path(shard)
        quality = compute_npz_shard_quality(path)
        if shard_passes_quality_filter(quality, config):
            filtered.append(path)
    return tuple(filtered)


class RVFMNPZShardDataset(Dataset):
    def __init__(self, shards: Iterable[str | Path]):
        self.shards = tuple(Path(path) for path in shards)
        if not self.shards:
            raise ValueError("RVFMNPZShardDataset requires at least one shard")

    def __len__(self) -> int:
        return len(self.shards)

    def __getitem__(self, index: int) -> dict[str, object]:
        path = self.shards[int(index)]
        clip = load_npz_shard(path)
        metadata = dict(clip.metadata)
        return {
            "x_data": torch.from_numpy(clip.x_data),
            "x_aux": torch.from_numpy(clip.x_aux),
            "valid_mask": torch.from_numpy(clip.valid_mask),
            "missing_mask": torch.from_numpy(clip.missing_mask),
            "case_id": str(metadata.get("case_id", path.parent.name)),
            "case_class": str(metadata.get("case_class", metadata.get("category", "unknown"))),
            "radar_id": str(metadata.get("radar_id", metadata.get("site_id", "UNKNOWN"))),
            "split": str(metadata.get("split", "unknown")),
            "path": str(path),
        }
