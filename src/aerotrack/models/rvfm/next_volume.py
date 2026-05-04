from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import RVFMModelConfig
from .encoder import RVFMTransformerEncoder
from .patch_embed import PolarTubeletEmbed, patchify_5d
from .position import RadarGeometryPositionalEncoding
from .tensorize import DATA_CHANNELS


@dataclass(frozen=True)
class RVFMNextVolumeOutput:
    pred: torch.Tensor
    target: torch.Tensor
    persistence: torch.Tensor
    forecast_base: torch.Tensor
    mask: torch.Tensor
    latent_context: torch.Tensor
    context_grid_shape: tuple[int, int, int, int]
    target_grid_shape: tuple[int, int, int, int]
    valid_patches: torch.Tensor | None = None
    residual_gate: torch.Tensor | None = None


class RadarVideoNextVolumePredictor(nn.Module):
    """Predict the final radar volume from the preceding context volumes."""

    def __init__(self, config: RVFMModelConfig | None = None):
        super().__init__()
        self.config = config or RVFMModelConfig()
        if int(self.config.patch.pT) != 1:
            raise ValueError("RadarVideoNextVolumePredictor requires patch.pT=1")
        self.patch_embed = PolarTubeletEmbed(
            self.config.patch,
            input_channels=self.config.input_channels,
            hidden_dim=self.config.encoder.hidden_dim,
        )
        self.pos_embed = RadarGeometryPositionalEncoding(self.config.encoder.hidden_dim, self.config.position)
        self.encoder = RVFMTransformerEncoder(self.config.encoder)
        hidden_dim = int(self.config.encoder.hidden_dim)
        readout_dim = hidden_dim * 3
        self.residual_gate_mode = str(self.config.next_residual_gate).lower()
        if self.residual_gate_mode not in {"channel", "none"}:
            raise ValueError(f"unsupported next_residual_gate={self.config.next_residual_gate!r}")
        self.pred_head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Linear(readout_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, int(self.config.patch_data_dim)),
        )
        self.gate_head: nn.Sequential | None = None
        if self.residual_gate_mode == "channel":
            self.gate_head = nn.Sequential(
                nn.LayerNorm(readout_dim),
                nn.Linear(readout_dim, int(self.config.data_channels)),
            )
        nn.init.zeros_(self.pred_head[-1].weight)
        nn.init.zeros_(self.pred_head[-1].bias)
        if self.gate_head is not None:
            nn.init.zeros_(self.gate_head[-1].weight)
            nn.init.constant_(self.gate_head[-1].bias, 1.3862944)
        channel_names = DATA_CHANNELS if int(self.config.data_channels) == len(DATA_CHANNELS) else tuple(
            f"channel_{idx:02d}" for idx in range(int(self.config.data_channels))
        )
        trend_scale_mapping = dict(self.config.next_channel_trend_scales)
        if float(self.config.next_reflectivity_trend_scale) != 0.0 and "reflectivity_dbz" not in trend_scale_mapping:
            trend_scale_mapping["reflectivity_dbz"] = float(self.config.next_reflectivity_trend_scale)
        trend_scales = [float(trend_scale_mapping.get(name, 0.0)) for name in channel_names]
        self.register_buffer("channel_trend_scales", torch.tensor(trend_scales, dtype=torch.float32))

    @staticmethod
    def _temporal_readout(latent_grid: torch.Tensor) -> torch.Tensor:
        if latent_grid.ndim != 6:
            raise ValueError(f"expected [B,T,S,A,R,D] latent_grid, got {tuple(latent_grid.shape)}")
        last = latent_grid[:, -1]
        mean = latent_grid.mean(dim=1)
        trend = latent_grid[:, -1] - latent_grid[:, 0]
        return torch.cat([last, mean, trend], dim=-1)

    def forward(
        self,
        x_data: torch.Tensor,
        x_aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> RVFMNextVolumeOutput:
        if x_data.ndim != 6:
            raise ValueError(f"expected [B,T,S,A,R,C] x_data, got {tuple(x_data.shape)}")
        if x_data.shape[1] < 2:
            raise ValueError("next-volume prediction requires at least two input volumes")
        if x_data.shape[:-1] != x_aux.shape[:-1]:
            raise ValueError(f"x_data and x_aux grids differ: {tuple(x_data.shape)} vs {tuple(x_aux.shape)}")

        context_data = x_data[:, :-1]
        context_aux = x_aux[:, :-1]
        target_data = x_data[:, -1:]
        previous_data = x_data[:, -2:-1]
        previous2_data = x_data[:, -3:-2] if x_data.shape[1] >= 3 else previous_data
        target_valid = None if valid_mask is None else valid_mask[:, -1:]

        embedded = self.patch_embed(context_data, context_aux)
        tokens = embedded.patches + self.pos_embed(embedded.grid_shape, device=x_data.device)
        latent = self.encoder(tokens)

        B = int(latent.shape[0])
        Tg, Sg, Ag, Rg = embedded.grid_shape
        latent_grid = latent.reshape(B, Tg, Sg, Ag, Rg, -1)
        target = patchify_5d(target_data, self.config.patch)
        persistence = patchify_5d(previous_data, self.config.patch)
        forecast_base_data = previous_data
        channel_trend_scales = self.channel_trend_scales.to(device=x_data.device, dtype=x_data.dtype)
        if bool(torch.any(channel_trend_scales != 0.0)):
            forecast_base_data = previous_data.clone()
            forecast_base_data = forecast_base_data + channel_trend_scales.reshape(1, 1, 1, 1, 1, -1) * (
                previous_data - previous2_data
            )
        forecast_base = patchify_5d(forecast_base_data, self.config.patch)
        if target.grid_shape[0] != 1:
            raise ValueError(f"expected single-volume target patches, got grid_shape={target.grid_shape}")
        if target.grid_shape[1:] != (Sg, Ag, Rg):
            raise ValueError(
                "context and target patch grids differ: "
                f"context={(Sg, Ag, Rg)}, target={target.grid_shape[1:]}"
            )
        pooled = self._temporal_readout(latent_grid).reshape(B, Sg * Ag * Rg, -1)
        residual = self.pred_head(pooled)
        gate = None
        if self.gate_head is not None:
            gate = torch.sigmoid(self.gate_head(pooled))
            residual = (
                residual.reshape(B, residual.shape[1], -1, int(self.config.data_channels))
                * gate.reshape(B, gate.shape[1], 1, int(self.config.data_channels))
            ).reshape_as(residual)
        pred = forecast_base.patches + residual
        valid_patches = None
        if target_valid is not None:
            valid_patches = patchify_5d(target_valid.to(dtype=x_data.dtype), self.config.patch).patches

        mask = torch.ones((B, pred.shape[1]), dtype=x_data.dtype, device=x_data.device)
        return RVFMNextVolumeOutput(
            pred=pred,
            target=target.patches,
            persistence=persistence.patches,
            forecast_base=forecast_base.patches,
            mask=mask,
            latent_context=latent,
            context_grid_shape=embedded.grid_shape,
            target_grid_shape=target.grid_shape,
            valid_patches=valid_patches,
            residual_gate=gate,
        )
