from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import RVFMModelConfig
from .decoder import MAEDecoder
from .encoder import RVFMTransformerEncoder
from .masking import RandomTokenMasker
from .patch_embed import PolarTubeletEmbed, patchify_5d
from .position import RadarGeometryPositionalEncoding


@dataclass(frozen=True)
class RVFMMAEOutput:
    pred: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    ids_restore: torch.Tensor
    latent_visible: torch.Tensor
    grid_shape: tuple[int, int, int, int]
    valid_patches: torch.Tensor | None = None


class RadarVideoMaskedAutoencoder(nn.Module):
    def __init__(self, config: RVFMModelConfig | None = None):
        super().__init__()
        self.config = config or RVFMModelConfig()
        self.patch_embed = PolarTubeletEmbed(
            self.config.patch,
            input_channels=self.config.input_channels,
            hidden_dim=self.config.encoder.hidden_dim,
        )
        self.pos_embed = RadarGeometryPositionalEncoding(self.config.encoder.hidden_dim, self.config.position)
        self.masker = RandomTokenMasker(self.config.mask_ratio)
        self.encoder = RVFMTransformerEncoder(self.config.encoder)
        self.decoder = MAEDecoder(
            self.config.decoder,
            encoder_dim=self.config.encoder.hidden_dim,
            patch_data_dim=self.config.patch_data_dim,
            position_config=self.config.position,
        )

    def forward(
        self,
        x_data: torch.Tensor,
        x_aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> RVFMMAEOutput:
        embedded = self.patch_embed(x_data, x_aux)
        target = patchify_5d(x_data, self.config.patch).patches
        if valid_mask is None:
            valid_patches = None
        else:
            valid_patches = patchify_5d(valid_mask.to(dtype=x_data.dtype), self.config.patch).patches
        tokens = embedded.patches + self.pos_embed(embedded.grid_shape, device=x_data.device)
        masked = self.masker(tokens)
        latent = self.encoder(masked.visible_tokens)
        pred = self.decoder(latent, ids_restore=masked.ids_restore, grid_shape=embedded.grid_shape)
        return RVFMMAEOutput(
            pred=pred,
            target=target,
            mask=masked.mask,
            ids_restore=masked.ids_restore,
            latent_visible=latent,
            grid_shape=embedded.grid_shape,
            valid_patches=valid_patches,
        )

