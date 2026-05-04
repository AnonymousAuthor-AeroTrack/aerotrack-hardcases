from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .train import RVFMTrainConfig
from .transfer import extract_transfer_features


@dataclass(frozen=True)
class RVFMLayer1FeatureBundle:
    """Stable Layer 1 feature export for downstream AeroTrack layers."""

    raw: np.ndarray
    rvfm: np.ndarray | None
    metadata: tuple[dict[str, Any], ...]
    raw_feature_names: tuple[str, ...]
    rvfm_feature_names: tuple[str, ...]

    @property
    def raw_rvfm(self) -> np.ndarray:
        if self.rvfm is None:
            raise ValueError("raw_rvfm requested but no RVFM checkpoint/features were provided")
        return np.concatenate([self.raw, self.rvfm], axis=1).astype(np.float32)

    @property
    def raw_rvfm_feature_names(self) -> tuple[str, ...]:
        return self.raw_feature_names + self.rvfm_feature_names

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(str(row.get("case_id", "")) for row in self.metadata)


def extract_layer1_feature_bundle(
    *,
    shard_root: str | Path,
    config: RVFMTrainConfig,
    checkpoint: str | Path | None = None,
    splits: Iterable[str] | None = None,
    batch_size: int | None = None,
    max_batches: int | None = None,
    apply_data_filter: bool = False,
) -> RVFMLayer1FeatureBundle:
    """Extract the frozen Layer 1 feature bundle used by transfer and Layer 2 probes."""

    payload = extract_transfer_features(
        shard_root=shard_root,
        config=config,
        checkpoint=checkpoint,
        splits=splits,
        batch_size=batch_size,
        max_batches=max_batches,
        apply_data_filter=apply_data_filter,
    )
    return RVFMLayer1FeatureBundle(
        raw=np.asarray(payload["raw"], dtype=np.float32),
        rvfm=None if payload.get("rvfm") is None else np.asarray(payload["rvfm"], dtype=np.float32),
        metadata=tuple(dict(row) for row in payload["metadata"]),
        raw_feature_names=tuple(str(name) for name in payload["raw_feature_names"]),
        rvfm_feature_names=tuple(str(name) for name in payload["rvfm_feature_names"]),
    )
