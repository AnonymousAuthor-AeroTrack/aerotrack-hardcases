from __future__ import annotations

import torch
from torch import nn

from .config import RVFMDecoderConfig, RVFMPositionConfig
from .position import RadarGeometryPositionalEncoding


class MAEDecoder(nn.Module):
    def __init__(
        self,
        config: RVFMDecoderConfig,
        *,
        encoder_dim: int,
        patch_data_dim: int,
        position_config: RVFMPositionConfig | None = None,
    ):
        super().__init__()
        decoder_dim = int(config.hidden_dim)
        self.decoder_embed = nn.Linear(int(encoder_dim), decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.pos_embed = RadarGeometryPositionalEncoding(decoder_dim, position_config)
        layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=int(config.heads),
            dim_feedforward=int(decoder_dim * float(config.mlp_ratio)),
            dropout=float(config.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=int(config.layers))
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, int(patch_data_dim))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self,
        encoded_visible: torch.Tensor,
        *,
        ids_restore: torch.Tensor,
        grid_shape: tuple[int, int, int, int],
    ) -> torch.Tensor:
        x = self.decoder_embed(encoded_visible)
        B, len_keep, D = x.shape
        N = int(ids_restore.shape[1])
        if len_keep > N:
            raise ValueError("visible token count cannot exceed restored token count")
        mask_tokens = self.mask_token.expand(B, N - len_keep, D)
        x_full = torch.cat([x, mask_tokens], dim=1)
        x_full = torch.gather(x_full, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, D))
        x_full = x_full + self.pos_embed(grid_shape, device=x_full.device)
        x_full = self.norm(self.decoder(x_full))
        return self.pred(x_full)

