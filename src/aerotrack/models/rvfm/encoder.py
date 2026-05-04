from __future__ import annotations

from torch import nn

from .config import RVFMEncoderConfig


class RVFMTransformerEncoder(nn.Module):
    def __init__(self, config: RVFMEncoderConfig):
        super().__init__()
        hidden_dim = int(config.hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=int(config.heads),
            dim_feedforward=int(hidden_dim * float(config.mlp_ratio)),
            dropout=float(config.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(config.layers))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens):
        return self.norm(self.encoder(tokens))

