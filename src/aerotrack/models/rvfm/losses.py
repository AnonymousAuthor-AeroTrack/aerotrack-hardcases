from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import RVFMModelConfig
from .patch_embed import patchify_5d


def masked_patch_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    valid_patches: torch.Tensor | None = None,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if mask.shape != pred.shape[:2]:
        raise ValueError(f"mask shape must be [B,N], got {tuple(mask.shape)} for pred {tuple(pred.shape)}")
    loss = F.mse_loss(pred, target, reduction="none")
    weights = mask.to(dtype=loss.dtype).unsqueeze(-1)
    if valid_patches is not None:
        if valid_patches.shape != pred.shape:
            raise ValueError(
                f"valid_patches shape must match pred: {tuple(valid_patches.shape)} vs {tuple(pred.shape)}"
            )
        weights = weights * valid_patches.to(dtype=loss.dtype)
    denom = torch.clamp(weights.sum(), min=float(eps))
    return (loss * weights).sum() / denom


def channel_weighted_masked_patch_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    data_channels: int,
    channel_weights: torch.Tensor | None = None,
    valid_patches: torch.Tensor | None = None,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if mask.shape != pred.shape[:2]:
        raise ValueError(f"mask shape must be [B,N], got {tuple(mask.shape)} for pred {tuple(pred.shape)}")

    loss = (reshape_patch_channels(pred, data_channels) - reshape_patch_channels(target, data_channels)) ** 2
    weights = mask.to(dtype=loss.dtype).reshape(mask.shape[0], mask.shape[1], 1, 1)
    if valid_patches is not None:
        if valid_patches.shape != pred.shape:
            raise ValueError(
                f"valid_patches shape must match pred: {tuple(valid_patches.shape)} vs {tuple(pred.shape)}"
            )
        weights = weights * reshape_patch_channels(valid_patches, data_channels).to(dtype=loss.dtype)
    if channel_weights is not None:
        if channel_weights.numel() != int(data_channels):
            raise ValueError(
                f"channel_weights length {channel_weights.numel()} does not match data_channels={data_channels}"
            )
        weights = weights * channel_weights.to(device=loss.device, dtype=loss.dtype).reshape(1, 1, 1, -1)
    denom = torch.clamp(weights.sum(), min=float(eps))
    return (loss * weights).sum() / denom


def temporal_persistence_patches(x_data: torch.Tensor, model_config: RVFMModelConfig) -> torch.Tensor:
    if x_data.ndim != 6:
        raise ValueError(f"expected [B,T,S,A,R,C] x_data, got {tuple(x_data.shape)}")
    if x_data.shape[1] <= 1:
        shifted = x_data
    else:
        shifted = torch.cat([x_data[:, :1], x_data[:, :-1]], dim=1)
    return patchify_5d(shifted, model_config.patch).patches


def reshape_patch_channels(patches: torch.Tensor, data_channels: int) -> torch.Tensor:
    if patches.ndim != 3:
        raise ValueError(f"expected [B,N,D] patch tensor, got {tuple(patches.shape)}")
    channels = int(data_channels)
    if channels <= 0:
        raise ValueError("data_channels must be positive")
    if patches.shape[-1] % channels:
        raise ValueError(f"patch dimension {patches.shape[-1]} is not divisible by {channels} channels")
    return patches.reshape(patches.shape[0], patches.shape[1], -1, channels)


def masked_patch_channel_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    data_channels: int,
    valid_patches: torch.Tensor | None = None,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if mask.shape != pred.shape[:2]:
        raise ValueError(f"mask shape must be [B,N], got {tuple(mask.shape)} for pred {tuple(pred.shape)}")

    loss = (reshape_patch_channels(pred, data_channels) - reshape_patch_channels(target, data_channels)) ** 2
    weights = mask.to(dtype=loss.dtype).reshape(mask.shape[0], mask.shape[1], 1, 1)
    if valid_patches is not None:
        if valid_patches.shape != pred.shape:
            raise ValueError(
                f"valid_patches shape must match pred: {tuple(valid_patches.shape)} vs {tuple(pred.shape)}"
            )
        weights = weights * reshape_patch_channels(valid_patches, data_channels).to(dtype=loss.dtype)
    denom = torch.clamp(weights.sum(dim=(0, 1, 2)), min=float(eps))
    return (loss * weights).sum(dim=(0, 1, 2)) / denom


def masked_patch_channel_valid_counts(
    mask: torch.Tensor,
    valid_patches: torch.Tensor,
    *,
    data_channels: int,
) -> torch.Tensor:
    if mask.shape != valid_patches.shape[:2]:
        raise ValueError(
            f"mask shape must be [B,N], got {tuple(mask.shape)} for valid_patches {tuple(valid_patches.shape)}"
        )
    weights = mask.to(dtype=torch.float32).reshape(mask.shape[0], mask.shape[1], 1, 1)
    valid = reshape_patch_channels(valid_patches, data_channels).to(dtype=torch.float32)
    return (weights * valid).sum(dim=(0, 1, 2))
