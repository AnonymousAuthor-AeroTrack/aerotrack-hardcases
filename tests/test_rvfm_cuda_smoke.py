from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.aerotrack.models.rvfm.config import (
    RVFMDecoderConfig,
    RVFMEncoderConfig,
    RVFMModelConfig,
    RVFMPatchConfig,
    RVFMPositionConfig,
)
from src.aerotrack.models.rvfm.losses import masked_patch_mse_loss
from src.aerotrack.models.rvfm.model import RadarVideoMaskedAutoencoder
from src.aerotrack.models.rvfm.runtime import autocast_context, resolve_device, select_amp_dtype


def _tiny_config() -> RVFMModelConfig:
    return RVFMModelConfig(
        data_channels=9,
        aux_channels=10,
        mask_ratio=0.5,
        patch=RVFMPatchConfig(pT=1, pS=1, pA=8, pR=8),
        encoder=RVFMEncoderConfig(hidden_dim=32, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        decoder=RVFMDecoderConfig(hidden_dim=24, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        position=RVFMPositionConfig(max_time_tokens=4, max_sweep_tokens=2, max_azimuth_tokens=4, max_range_tokens=4),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_rvfm_cuda_forward_backward_smoke() -> None:
    device = resolve_device("cuda_if_available")
    cfg = _tiny_config()
    model = RadarVideoMaskedAutoencoder(cfg).to(device)
    x_data = torch.randn(1, 2, 1, 16, 16, cfg.data_channels, device=device)
    x_aux = torch.randn(1, 2, 1, 16, 16, cfg.aux_channels, device=device)
    valid = torch.ones_like(x_data, dtype=torch.bool, device=device)

    with autocast_context(device, "bf16_or_fp16"):
        output = model(x_data, x_aux, valid_mask=valid)
        loss = masked_patch_mse_loss(output.pred, output.target, output.mask, valid_patches=output.valid_patches)
    loss.backward()

    assert output.pred.device.type == "cuda"
    assert output.latent_visible.device.type == "cuda"
    assert select_amp_dtype(device, "bf16_or_fp16") in {torch.bfloat16, torch.float16}
    assert torch.isfinite(loss.detach())
    assert model.patch_embed.proj.weight.grad is not None

