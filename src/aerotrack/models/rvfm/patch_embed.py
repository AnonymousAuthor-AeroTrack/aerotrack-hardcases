from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import RVFMPatchConfig


@dataclass(frozen=True)
class PatchifiedTensor:
    patches: torch.Tensor
    grid_shape: tuple[int, int, int, int]


def _validate_patchable(x: torch.Tensor, patch: RVFMPatchConfig) -> tuple[int, int, int, int, int, int]:
    if x.ndim != 6:
        raise ValueError(f"expected [B,T,S,A,R,C] tensor, got {tuple(x.shape)}")
    _, T, S, A, R, _ = x.shape
    pT, pS, pA, pR = patch.as_tuple()
    if T % pT or S % pS or A % pA or R % pR:
        raise ValueError(
            "input shape must be divisible by patch size: "
            f"input={(T, S, A, R)}, patch={(pT, pS, pA, pR)}"
        )
    return T // pT, S // pS, A // pA, R // pR, pT, pS


def patchify_5d(x: torch.Tensor, patch: RVFMPatchConfig) -> PatchifiedTensor:
    Tg, Sg, Ag, Rg, pT, pS = _validate_patchable(x, patch)
    pA = int(patch.pA)
    pR = int(patch.pR)
    B, _, _, _, _, C = x.shape
    patches = (
        x.reshape(B, Tg, pT, Sg, pS, Ag, pA, Rg, pR, C)
        .permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9)
        .reshape(B, Tg * Sg * Ag * Rg, pT * pS * pA * pR * C)
    )
    return PatchifiedTensor(patches=patches, grid_shape=(Tg, Sg, Ag, Rg))


class PolarTubeletEmbed(nn.Module):
    def __init__(self, patch: RVFMPatchConfig, *, input_channels: int, hidden_dim: int):
        super().__init__()
        self.patch = patch
        pT, pS, pA, pR = patch.as_tuple()
        self.patch_dim = int(pT * pS * pA * pR * input_channels)
        self.proj = nn.Linear(self.patch_dim, int(hidden_dim))

    def forward(self, x_data: torch.Tensor, x_aux: torch.Tensor) -> PatchifiedTensor:
        if x_data.shape[:-1] != x_aux.shape[:-1]:
            raise ValueError(f"x_data and x_aux grids differ: {tuple(x_data.shape)} vs {tuple(x_aux.shape)}")
        x = torch.cat([x_data, x_aux], dim=-1)
        patchified = patchify_5d(x, self.patch)
        return PatchifiedTensor(patches=self.proj(patchified.patches), grid_shape=patchified.grid_shape)

