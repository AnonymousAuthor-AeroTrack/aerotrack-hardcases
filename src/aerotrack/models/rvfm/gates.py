from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class RVFMGateThresholds:
    high_valid_model_over_persistence_max: float = 0.80
    excluding_h0_clear_model_over_persistence_max: float = 0.85


@dataclass(frozen=True)
class RVFMNextGateThresholds:
    high_valid_model_over_persistence_max: float = 0.80
    excluding_h0_clear_model_over_persistence_max: float = 0.85
    reflectivity_model_over_persistence_max: float = 0.90
    velocity_model_over_persistence_max: float = 0.95


def _ratio(metrics: Mapping[str, Any], subset: str) -> float | None:
    try:
        value = metrics["subsets"][subset]["model_over_persistence_baseline"]
    except KeyError:
        return None
    return None if value is None else float(value)


def rvfm_gate_report(
    metrics: Mapping[str, Any],
    *,
    thresholds: RVFMGateThresholds = RVFMGateThresholds(),
) -> dict[str, Any]:
    high_valid_ratio = _ratio(metrics, "high_valid_fraction_ge_0.8")
    excluding_h0_clear_ratio = _ratio(metrics, "excluding_h0_clear")
    sparse_ratio = _ratio(metrics, "sparse_valid_fraction_lt_0.8")

    high_valid_pass = (
        high_valid_ratio is not None
        and high_valid_ratio <= float(thresholds.high_valid_model_over_persistence_max)
    )
    excluding_h0_clear_pass = (
        excluding_h0_clear_ratio is not None
        and excluding_h0_clear_ratio <= float(thresholds.excluding_h0_clear_model_over_persistence_max)
    )

    channel_ratios = metrics.get("channel_losses", {}).get("model_over_persistence", {})
    finite_channels = [
        (str(channel), float(value))
        for channel, value in channel_ratios.items()
        if value is not None
    ]
    worst_channels = sorted(finite_channels, key=lambda item: item[1], reverse=True)[:5]

    return {
        "gate_name": "rvfm_mae_reconstruction_gate_v0",
        "passed": bool(high_valid_pass and excluding_h0_clear_pass),
        "criteria": {
            "high_valid_model_over_persistence": {
                "value": high_valid_ratio,
                "threshold_max": float(thresholds.high_valid_model_over_persistence_max),
                "passed": bool(high_valid_pass),
            },
            "excluding_h0_clear_model_over_persistence": {
                "value": excluding_h0_clear_ratio,
                "threshold_max": float(thresholds.excluding_h0_clear_model_over_persistence_max),
                "passed": bool(excluding_h0_clear_pass),
            },
        },
        "tracked_not_gating": {
            "sparse_valid_fraction_lt_0.8_model_over_persistence": sparse_ratio,
            "overall_model_over_persistence": metrics.get("model_over_persistence_baseline"),
        },
        "diagnostics": {
            "worst_channels_model_over_persistence": worst_channels,
            "num_batches": metrics.get("num_batches"),
            "num_shards": metrics.get("num_shards"),
            "device": metrics.get("device"),
            "amp_dtype": metrics.get("amp_dtype"),
        },
    }


def _channel_ratio(metrics: Mapping[str, Any], channel: str) -> float | None:
    value = metrics.get("channel_losses", {}).get("model_over_persistence", {}).get(channel)
    return None if value is None else float(value)


def rvfm_next_gate_report(
    metrics: Mapping[str, Any],
    *,
    thresholds: RVFMNextGateThresholds = RVFMNextGateThresholds(),
) -> dict[str, Any]:
    high_valid_ratio = _ratio(metrics, "high_valid_fraction_ge_0.8")
    excluding_h0_clear_ratio = _ratio(metrics, "excluding_h0_clear")
    sparse_ratio = _ratio(metrics, "sparse_valid_fraction_lt_0.8")
    reflectivity_ratio = _channel_ratio(metrics, "reflectivity_dbz")
    velocity_sin_ratio = _channel_ratio(metrics, "velocity_sin")
    velocity_cos_ratio = _channel_ratio(metrics, "velocity_cos")

    high_valid_pass = (
        high_valid_ratio is not None
        and high_valid_ratio <= float(thresholds.high_valid_model_over_persistence_max)
    )
    excluding_h0_clear_pass = (
        excluding_h0_clear_ratio is not None
        and excluding_h0_clear_ratio <= float(thresholds.excluding_h0_clear_model_over_persistence_max)
    )
    reflectivity_pass = (
        reflectivity_ratio is not None
        and reflectivity_ratio <= float(thresholds.reflectivity_model_over_persistence_max)
    )
    velocity_sin_pass = (
        velocity_sin_ratio is not None
        and velocity_sin_ratio <= float(thresholds.velocity_model_over_persistence_max)
    )
    velocity_cos_pass = (
        velocity_cos_ratio is not None
        and velocity_cos_ratio <= float(thresholds.velocity_model_over_persistence_max)
    )

    channel_ratios = metrics.get("channel_losses", {}).get("model_over_persistence", {})
    finite_channels = [
        (str(channel), float(value))
        for channel, value in channel_ratios.items()
        if value is not None
    ]
    worst_channels = sorted(finite_channels, key=lambda item: item[1], reverse=True)[:5]

    return {
        "gate_name": "rvfm_next_volume_gate_v0",
        "passed": bool(
            high_valid_pass
            and excluding_h0_clear_pass
            and reflectivity_pass
            and velocity_sin_pass
            and velocity_cos_pass
        ),
        "criteria": {
            "high_valid_model_over_persistence": {
                "value": high_valid_ratio,
                "threshold_max": float(thresholds.high_valid_model_over_persistence_max),
                "passed": bool(high_valid_pass),
            },
            "excluding_h0_clear_model_over_persistence": {
                "value": excluding_h0_clear_ratio,
                "threshold_max": float(thresholds.excluding_h0_clear_model_over_persistence_max),
                "passed": bool(excluding_h0_clear_pass),
            },
            "reflectivity_dbz_model_over_persistence": {
                "value": reflectivity_ratio,
                "threshold_max": float(thresholds.reflectivity_model_over_persistence_max),
                "passed": bool(reflectivity_pass),
            },
            "velocity_sin_model_over_persistence": {
                "value": velocity_sin_ratio,
                "threshold_max": float(thresholds.velocity_model_over_persistence_max),
                "passed": bool(velocity_sin_pass),
            },
            "velocity_cos_model_over_persistence": {
                "value": velocity_cos_ratio,
                "threshold_max": float(thresholds.velocity_model_over_persistence_max),
                "passed": bool(velocity_cos_pass),
            },
        },
        "tracked_not_gating": {
            "sparse_valid_fraction_lt_0.8_model_over_persistence": sparse_ratio,
            "overall_model_over_persistence": metrics.get("model_over_persistence_baseline"),
        },
        "diagnostics": {
            "worst_channels_model_over_persistence": worst_channels,
            "num_batches": metrics.get("num_batches"),
            "num_shards": metrics.get("num_shards"),
            "device": metrics.get("device"),
            "amp_dtype": metrics.get("amp_dtype"),
        },
    }
