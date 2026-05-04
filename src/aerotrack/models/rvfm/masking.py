from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class MaskedTokens:
    visible_tokens: torch.Tensor
    ids_keep: torch.Tensor
    ids_restore: torch.Tensor
    mask: torch.Tensor


class RandomTokenMasker(nn.Module):
    def __init__(self, mask_ratio: float = 0.9):
        super().__init__()
        if not 0.0 <= float(mask_ratio) < 1.0:
            raise ValueError("mask_ratio must be in [0, 1)")
        self.mask_ratio = float(mask_ratio)

    def forward(self, tokens: torch.Tensor) -> MaskedTokens:
        if tokens.ndim != 3:
            raise ValueError(f"expected [B,N,D] tokens, got {tuple(tokens.shape)}")
        B, N, D = tokens.shape
        len_keep = max(1, int(N * (1.0 - self.mask_ratio)))
        noise = torch.rand(B, N, device=tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        visible = torch.gather(tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(B, N, device=tokens.device, dtype=torch.bool)
        mask[:, :len_keep] = False
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return MaskedTokens(visible_tokens=visible, ids_keep=ids_keep, ids_restore=ids_restore, mask=mask)

