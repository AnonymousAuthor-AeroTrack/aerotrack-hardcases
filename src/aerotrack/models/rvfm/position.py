from __future__ import annotations

import torch
from torch import nn

from .config import RVFMPositionConfig


class RadarGeometryPositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, config: RVFMPositionConfig | None = None):
        super().__init__()
        self.config = config or RVFMPositionConfig()
        dim = int(hidden_dim)
        self.time = nn.Embedding(int(self.config.max_time_tokens), dim)
        self.sweep = nn.Embedding(int(self.config.max_sweep_tokens), dim)
        self.azimuth = nn.Embedding(int(self.config.max_azimuth_tokens), dim)
        self.range = nn.Embedding(int(self.config.max_range_tokens), dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, grid_shape: tuple[int, int, int, int], *, device: torch.device | None = None) -> torch.Tensor:
        Tg, Sg, Ag, Rg = (int(v) for v in grid_shape)
        if Tg > self.config.max_time_tokens:
            raise ValueError(f"time token count {Tg} exceeds max_time_tokens={self.config.max_time_tokens}")
        if Sg > self.config.max_sweep_tokens:
            raise ValueError(f"sweep token count {Sg} exceeds max_sweep_tokens={self.config.max_sweep_tokens}")
        if Ag > self.config.max_azimuth_tokens:
            raise ValueError(f"azimuth token count {Ag} exceeds max_azimuth_tokens={self.config.max_azimuth_tokens}")
        if Rg > self.config.max_range_tokens:
            raise ValueError(f"range token count {Rg} exceeds max_range_tokens={self.config.max_range_tokens}")
        device = device or self.time.weight.device
        t = torch.arange(Tg, device=device)
        s = torch.arange(Sg, device=device)
        a = torch.arange(Ag, device=device)
        r = torch.arange(Rg, device=device)
        pos = (
            self.time(t)[:, None, None, None, :]
            + self.sweep(s)[None, :, None, None, :]
            + self.azimuth(a)[None, None, :, None, :]
            + self.range(r)[None, None, None, :, :]
        )
        return self.norm(pos.reshape(1, Tg * Sg * Ag * Rg, -1))

