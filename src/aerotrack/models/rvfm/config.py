from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class RVFMPatchConfig:
    pT: int = 2
    pS: int = 1
    pA: int = 16
    pR: int = 16

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (int(self.pT), int(self.pS), int(self.pA), int(self.pR))


@dataclass(frozen=True)
class RVFMEncoderConfig:
    hidden_dim: int = 384
    layers: int = 8
    heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    attention_dropout: float = 0.1


@dataclass(frozen=True)
class RVFMDecoderConfig:
    hidden_dim: int = 256
    layers: int = 4
    heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    attention_dropout: float = 0.1


@dataclass(frozen=True)
class RVFMPositionConfig:
    max_time_tokens: int = 32
    max_sweep_tokens: int = 8
    max_azimuth_tokens: int = 128
    max_range_tokens: int = 128


@dataclass(frozen=True)
class RVFMModelConfig:
    data_channels: int = 9
    aux_channels: int = 10
    mask_ratio: float = 0.9
    next_residual_gate: str = "channel"
    next_reflectivity_trend_scale: float = 0.0
    next_channel_trend_scales: Mapping[str, float] = field(default_factory=dict)
    patch: RVFMPatchConfig = field(default_factory=RVFMPatchConfig)
    encoder: RVFMEncoderConfig = field(default_factory=RVFMEncoderConfig)
    decoder: RVFMDecoderConfig = field(default_factory=RVFMDecoderConfig)
    position: RVFMPositionConfig = field(default_factory=RVFMPositionConfig)

    @property
    def input_channels(self) -> int:
        return int(self.data_channels) + int(self.aux_channels)

    @property
    def patch_input_dim(self) -> int:
        pT, pS, pA, pR = self.patch.as_tuple()
        return pT * pS * pA * pR * self.input_channels

    @property
    def patch_data_dim(self) -> int:
        pT, pS, pA, pR = self.patch.as_tuple()
        return pT * pS * pA * pR * int(self.data_channels)


def _mapping(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key, {})
    return value if isinstance(value, Mapping) else {}


def _float_mapping(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): float(raw) for key, raw in value.items()}


def model_config_from_mapping(data: Mapping[str, Any]) -> RVFMModelConfig:
    input_cfg = _mapping(data, "input")
    patch_cfg = _mapping(data, "patch")
    encoder_cfg = _mapping(data, "encoder")
    decoder_cfg = _mapping(data, "decoder")
    position_cfg = _mapping(data, "position")
    next_volume_cfg = _mapping(data, "next_volume")
    reflectivity_trend_scale = float(
        data.get(
            "next_reflectivity_trend_scale",
            next_volume_cfg.get("reflectivity_trend_scale", 0.0),
        )
    )
    channel_trend_scales = _float_mapping(
        data.get("next_channel_trend_scales", next_volume_cfg.get("channel_trend_scales", {}))
    )
    if reflectivity_trend_scale != 0.0 and "reflectivity_dbz" not in channel_trend_scales:
        channel_trend_scales["reflectivity_dbz"] = reflectivity_trend_scale
    return RVFMModelConfig(
        data_channels=int(input_cfg.get("data_channel_count", len(input_cfg.get("data_channels", ())) or 9)),
        aux_channels=int(input_cfg.get("aux_channel_count", len(input_cfg.get("aux_channels", ())) or 10)),
        mask_ratio=float(data.get("mask_ratio", 0.9)),
        next_residual_gate=str(
            data.get("next_residual_gate", next_volume_cfg.get("residual_gate", "channel"))
        ).lower(),
        next_reflectivity_trend_scale=reflectivity_trend_scale,
        next_channel_trend_scales=channel_trend_scales,
        patch=RVFMPatchConfig(
            pT=int(patch_cfg.get("pT", 2)),
            pS=int(patch_cfg.get("pS", 1)),
            pA=int(patch_cfg.get("pA", 16)),
            pR=int(patch_cfg.get("pR", 16)),
        ),
        encoder=RVFMEncoderConfig(
            hidden_dim=int(encoder_cfg.get("hidden_dim", 384)),
            layers=int(encoder_cfg.get("layers", 8)),
            heads=int(encoder_cfg.get("heads", 6)),
            mlp_ratio=float(encoder_cfg.get("mlp_ratio", 4.0)),
            dropout=float(encoder_cfg.get("dropout", 0.1)),
            attention_dropout=float(encoder_cfg.get("attention_dropout", encoder_cfg.get("dropout", 0.1))),
        ),
        decoder=RVFMDecoderConfig(
            hidden_dim=int(decoder_cfg.get("hidden_dim", 256)),
            layers=int(decoder_cfg.get("layers", 4)),
            heads=int(decoder_cfg.get("heads", 4)),
            mlp_ratio=float(decoder_cfg.get("mlp_ratio", 4.0)),
            dropout=float(decoder_cfg.get("dropout", 0.1)),
            attention_dropout=float(decoder_cfg.get("attention_dropout", decoder_cfg.get("dropout", 0.1))),
        ),
        position=RVFMPositionConfig(
            max_time_tokens=int(position_cfg.get("max_time_tokens", 32)),
            max_sweep_tokens=int(position_cfg.get("max_sweep_tokens", 8)),
            max_azimuth_tokens=int(position_cfg.get("max_azimuth_tokens", 128)),
            max_range_tokens=int(position_cfg.get("max_range_tokens", 128)),
        ),
    )
