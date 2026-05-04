"""Radar Video Foundation Model tensorization utilities."""

from .normalization import RVFMNormalizationConfig
from .data import (
    RVFMShardFilterConfig,
    compute_npz_shard_quality,
    filter_npz_shards_by_quality,
    shard_filter_config_from_mapping,
)
from .evaluate import calibrate_next_residual_scale, evaluate_next_volume, evaluate_reconstruction, temporal_persistence_patches
from .export import RVFMLayer1FeatureBundle, extract_layer1_feature_bundle
from .event_scoring import (
    BASE_PATCH_EVENT_SCORERS,
    PATCH_EVENT_SCORERS,
    SOURCE_DELTA_EVENT_SCORERS,
    apply_event_thresholds,
    component_event_scores,
    event_threshold_policy,
    patch_event_case_rows,
    source_delta_event_rows,
)
from .gates import RVFMGateThresholds, RVFMNextGateThresholds, rvfm_gate_report, rvfm_next_gate_report
from .runtime import RVFMRuntimeConfig, autocast_context, move_batch_to_device, resolve_device, select_amp_dtype
from .tensorize import (
    RVFMClipTensor,
    RVFMTensorConfig,
    load_npz_shard,
    load_npz_shard_metadata,
    save_npz_shard,
    tensorize_volume,
)
from .train import (
    RVFMSamplingConfig,
    RVFMTrainConfig,
    RVFMValidationConfig,
    load_train_config,
    train_mae_smoke,
    train_next_volume,
)
from .transfer import (
    RVFMTransferConfig,
    class_label,
    raw_summary_features,
    run_hardcases_patch_transfer,
    run_hardcases_transfer,
)

__all__ = [
    "RVFMClipTensor",
    "RVFMGateThresholds",
    "RVFMLayer1FeatureBundle",
    "RVFMNextGateThresholds",
    "RVFMNormalizationConfig",
    "RVFMRuntimeConfig",
    "RVFMSamplingConfig",
    "RVFMShardFilterConfig",
    "RVFMTensorConfig",
    "RVFMTrainConfig",
    "RVFMTransferConfig",
    "RVFMValidationConfig",
    "BASE_PATCH_EVENT_SCORERS",
    "PATCH_EVENT_SCORERS",
    "SOURCE_DELTA_EVENT_SCORERS",
    "apply_event_thresholds",
    "autocast_context",
    "calibrate_next_residual_scale",
    "class_label",
    "component_event_scores",
    "compute_npz_shard_quality",
    "event_threshold_policy",
    "evaluate_reconstruction",
    "evaluate_next_volume",
    "extract_layer1_feature_bundle",
    "filter_npz_shards_by_quality",
    "load_npz_shard",
    "load_npz_shard_metadata",
    "load_train_config",
    "move_batch_to_device",
    "patch_event_case_rows",
    "resolve_device",
    "rvfm_gate_report",
    "rvfm_next_gate_report",
    "raw_summary_features",
    "run_hardcases_patch_transfer",
    "run_hardcases_transfer",
    "save_npz_shard",
    "select_amp_dtype",
    "shard_filter_config_from_mapping",
    "source_delta_event_rows",
    "temporal_persistence_patches",
    "tensorize_volume",
    "train_mae_smoke",
    "train_next_volume",
]
