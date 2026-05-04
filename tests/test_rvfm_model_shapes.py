from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.aerotrack.ingest import build_synthetic_volume
from src.aerotrack.models.rvfm import RVFMTensorConfig, tensorize_volume
from src.aerotrack.models.rvfm.config import (
    RVFMDecoderConfig,
    RVFMEncoderConfig,
    RVFMModelConfig,
    RVFMPatchConfig,
    RVFMPositionConfig,
)
from src.aerotrack.models.rvfm.losses import channel_weighted_masked_patch_mse_loss, masked_patch_mse_loss
from src.aerotrack.models.rvfm.masking import RandomTokenMasker
from src.aerotrack.models.rvfm.model import RadarVideoMaskedAutoencoder
from src.aerotrack.models.rvfm.next_volume import RadarVideoNextVolumePredictor
from src.aerotrack.models.rvfm.patch_embed import PolarTubeletEmbed, patchify_5d


def _small_config(*, mask_ratio: float = 0.5) -> RVFMModelConfig:
    return RVFMModelConfig(
        data_channels=9,
        aux_channels=10,
        mask_ratio=mask_ratio,
        patch=RVFMPatchConfig(pT=1, pS=1, pA=8, pR=8),
        encoder=RVFMEncoderConfig(hidden_dim=32, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        decoder=RVFMDecoderConfig(hidden_dim=24, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        position=RVFMPositionConfig(max_time_tokens=8, max_sweep_tokens=2, max_azimuth_tokens=8, max_range_tokens=8),
    )


def test_patchify_and_tubelet_embedding_shapes() -> None:
    cfg = _small_config()
    x_data = torch.randn(2, 4, 1, 16, 16, cfg.data_channels)
    x_aux = torch.randn(2, 4, 1, 16, 16, cfg.aux_channels)

    patchified = patchify_5d(x_data, cfg.patch)
    embedded = PolarTubeletEmbed(cfg.patch, input_channels=cfg.input_channels, hidden_dim=cfg.encoder.hidden_dim)(
        x_data,
        x_aux,
    )

    assert patchified.grid_shape == (4, 1, 2, 2)
    assert patchified.patches.shape == (2, 16, 576)
    assert embedded.grid_shape == (4, 1, 2, 2)
    assert embedded.patches.shape == (2, 16, 32)


def test_random_masker_preserves_restore_bookkeeping() -> None:
    tokens = torch.randn(3, 20, 16)
    masked = RandomTokenMasker(mask_ratio=0.75)(tokens)

    assert masked.visible_tokens.shape == (3, 5, 16)
    assert masked.ids_keep.shape == (3, 5)
    assert masked.ids_restore.shape == (3, 20)
    assert masked.mask.shape == (3, 20)
    assert masked.mask.sum(dim=1).tolist() == [15, 15, 15]


def test_mae_forward_shapes_and_loss_backward() -> None:
    cfg = _small_config(mask_ratio=0.5)
    model = RadarVideoMaskedAutoencoder(cfg)
    x_data = torch.randn(2, 2, 1, 16, 16, cfg.data_channels)
    x_aux = torch.randn(2, 2, 1, 16, 16, cfg.aux_channels)
    valid = torch.ones_like(x_data, dtype=torch.bool)

    output = model(x_data, x_aux, valid_mask=valid)
    loss = masked_patch_mse_loss(output.pred, output.target, output.mask, valid_patches=output.valid_patches)
    loss.backward()

    assert output.grid_shape == (2, 1, 2, 2)
    assert output.pred.shape == (2, 8, cfg.patch_data_dim)
    assert output.target.shape == output.pred.shape
    assert output.mask.shape == (2, 8)
    assert torch.isfinite(loss)
    assert model.patch_embed.proj.weight.grad is not None


def test_channel_weighted_masked_patch_loss_changes_channel_emphasis() -> None:
    pred = torch.zeros(1, 1, 4)
    target = torch.tensor([[[1.0, 3.0, 1.0, 3.0]]])
    mask = torch.ones(1, 1)

    plain = masked_patch_mse_loss(pred, target, mask)
    weighted = channel_weighted_masked_patch_mse_loss(
        pred,
        target,
        mask,
        data_channels=2,
        channel_weights=torch.tensor([10.0, 1.0]),
    )

    assert weighted < plain


def test_next_volume_forward_shapes_and_loss_backward() -> None:
    cfg = _small_config(mask_ratio=0.0)
    model = RadarVideoNextVolumePredictor(cfg)
    x_data = torch.randn(2, 3, 1, 16, 16, cfg.data_channels)
    x_aux = torch.randn(2, 3, 1, 16, 16, cfg.aux_channels)
    valid = torch.ones_like(x_data, dtype=torch.bool)

    output = model(x_data, x_aux, valid_mask=valid)
    assert torch.allclose(output.pred, output.persistence)
    loss = masked_patch_mse_loss(output.pred, output.target, output.mask, valid_patches=output.valid_patches)
    loss.backward()

    assert output.context_grid_shape == (2, 1, 2, 2)
    assert output.target_grid_shape == (1, 1, 2, 2)
    assert output.pred.shape == (2, 4, cfg.patch_data_dim)
    assert output.target.shape == output.pred.shape
    assert output.persistence.shape == output.pred.shape
    assert output.forecast_base.shape == output.pred.shape
    assert torch.allclose(output.forecast_base, output.persistence)
    assert output.mask.shape == (2, 4)
    assert output.residual_gate is not None
    assert output.residual_gate.shape == (2, 4, cfg.data_channels)
    assert torch.all((output.residual_gate >= 0.0) & (output.residual_gate <= 1.0))
    assert torch.isfinite(loss)
    assert model.patch_embed.proj.weight.grad is not None


def test_next_volume_can_disable_residual_gate() -> None:
    cfg = RVFMModelConfig(
        data_channels=9,
        aux_channels=10,
        mask_ratio=0.0,
        next_residual_gate="none",
        patch=RVFMPatchConfig(pT=1, pS=1, pA=8, pR=8),
        encoder=RVFMEncoderConfig(hidden_dim=32, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        decoder=RVFMDecoderConfig(hidden_dim=24, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        position=RVFMPositionConfig(max_time_tokens=8, max_sweep_tokens=2, max_azimuth_tokens=8, max_range_tokens=8),
    )
    model = RadarVideoNextVolumePredictor(cfg)
    x_data = torch.randn(1, 3, 1, 16, 16, cfg.data_channels)
    x_aux = torch.randn(1, 3, 1, 16, 16, cfg.aux_channels)

    output = model(x_data, x_aux, valid_mask=torch.ones_like(x_data, dtype=torch.bool))

    assert model.gate_head is None
    assert output.residual_gate is None
    assert torch.allclose(output.pred, output.persistence)


def test_next_volume_can_use_reflectivity_trend_base() -> None:
    cfg = RVFMModelConfig(
        data_channels=9,
        aux_channels=10,
        mask_ratio=0.0,
        next_residual_gate="none",
        next_reflectivity_trend_scale=-0.5,
        patch=RVFMPatchConfig(pT=1, pS=1, pA=8, pR=8),
        encoder=RVFMEncoderConfig(hidden_dim=32, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        decoder=RVFMDecoderConfig(hidden_dim=24, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        position=RVFMPositionConfig(max_time_tokens=8, max_sweep_tokens=2, max_azimuth_tokens=8, max_range_tokens=8),
    )
    model = RadarVideoNextVolumePredictor(cfg)
    x_data = torch.zeros(1, 3, 1, 16, 16, cfg.data_channels)
    x_data[:, 0, ..., 0] = 1.0
    x_data[:, 1, ..., 0] = 3.0
    x_aux = torch.randn(1, 3, 1, 16, 16, cfg.aux_channels)

    output = model(x_data, x_aux, valid_mask=torch.ones_like(x_data, dtype=torch.bool))
    pred_channels = output.pred.reshape(1, output.pred.shape[1], -1, cfg.data_channels)
    base_channels = output.forecast_base.reshape(1, output.forecast_base.shape[1], -1, cfg.data_channels)
    persistence_channels = output.persistence.reshape(1, output.persistence.shape[1], -1, cfg.data_channels)

    assert torch.allclose(persistence_channels[..., 0], torch.full_like(persistence_channels[..., 0], 3.0))
    assert torch.allclose(base_channels[..., 0], torch.full_like(base_channels[..., 0], 2.0))
    assert torch.allclose(pred_channels[..., 0], torch.full_like(pred_channels[..., 0], 2.0))
    assert torch.allclose(pred_channels[..., 1:], persistence_channels[..., 1:])


def test_next_volume_can_use_channel_trend_base() -> None:
    cfg = RVFMModelConfig(
        data_channels=9,
        aux_channels=10,
        mask_ratio=0.0,
        next_residual_gate="none",
        next_channel_trend_scales={
            "reflectivity_dbz": -0.5,
            "velocity_sin": -0.25,
            "valid_mask": -1.0,
        },
        patch=RVFMPatchConfig(pT=1, pS=1, pA=8, pR=8),
        encoder=RVFMEncoderConfig(hidden_dim=32, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        decoder=RVFMDecoderConfig(hidden_dim=24, layers=1, heads=4, dropout=0.0, attention_dropout=0.0),
        position=RVFMPositionConfig(max_time_tokens=8, max_sweep_tokens=2, max_azimuth_tokens=8, max_range_tokens=8),
    )
    model = RadarVideoNextVolumePredictor(cfg)
    x_data = torch.zeros(1, 3, 1, 16, 16, cfg.data_channels)
    x_data[:, 0, ..., 0] = 1.0
    x_data[:, 1, ..., 0] = 3.0
    x_data[:, 0, ..., 1] = 2.0
    x_data[:, 1, ..., 1] = 6.0
    x_data[:, 0, ..., 8] = 0.25
    x_data[:, 1, ..., 8] = 1.0
    x_aux = torch.randn(1, 3, 1, 16, 16, cfg.aux_channels)

    output = model(x_data, x_aux, valid_mask=torch.ones_like(x_data, dtype=torch.bool))
    base_channels = output.forecast_base.reshape(1, output.forecast_base.shape[1], -1, cfg.data_channels)
    persistence_channels = output.persistence.reshape(1, output.persistence.shape[1], -1, cfg.data_channels)

    assert torch.allclose(base_channels[..., 0], torch.full_like(base_channels[..., 0], 2.0))
    assert torch.allclose(base_channels[..., 1], torch.full_like(base_channels[..., 1], 5.0))
    assert torch.allclose(base_channels[..., 8], torch.full_like(base_channels[..., 8], 0.25))
    assert torch.allclose(base_channels[..., 2:8], persistence_channels[..., 2:8])


def test_mae_runs_on_tensorized_synthetic_volume() -> None:
    cfg = _small_config(mask_ratio=0.5)
    volume = build_synthetic_volume(T=2, A=16, R=16)
    clip = tensorize_volume(volume, RVFMTensorConfig(target_time=2, target_azimuth=16, target_range=16))
    model = RadarVideoMaskedAutoencoder(cfg)

    x_data = torch.from_numpy(np.asarray(clip.x_data)).unsqueeze(0)
    x_aux = torch.from_numpy(np.asarray(clip.x_aux)).unsqueeze(0)
    valid = torch.from_numpy(np.asarray(clip.valid_mask)).unsqueeze(0)
    output = model(x_data, x_aux, valid_mask=valid)
    loss = masked_patch_mse_loss(output.pred, output.target, output.mask, valid_patches=output.valid_patches)

    assert output.pred.shape == (1, 8, cfg.patch_data_dim)
    assert torch.isfinite(loss)
