from __future__ import annotations

import numpy as np

from src.aerotrack.models.rvfm.normalization import (
    RVFMNormalizationConfig,
    fill_invalid,
    normalize_reflectivity_dbz,
    phase_sin_cos,
    transform_rhohv,
    velocity_sin_cos,
)


def test_reflectivity_normalization_clips_and_standardizes() -> None:
    cfg = RVFMNormalizationConfig(reflectivity_clip_dbz=(-30.0, 60.0), reflectivity_mu=10.0, reflectivity_sigma=20.0)

    out = normalize_reflectivity_dbz(np.asarray([-100.0, 10.0, 100.0], dtype=np.float32), cfg)

    assert np.allclose(out, np.asarray([-2.0, 0.0, 2.5], dtype=np.float32))


def test_velocity_uses_periodic_nyquist_encoding() -> None:
    sin_v, cos_v = velocity_sin_cos(np.asarray([-32.0, 0.0, 32.0], dtype=np.float32), nyquist_velocity_mps=32.0)

    assert np.allclose(sin_v, np.asarray([0.0, 0.0, 0.0], dtype=np.float32), atol=1.0e-6)
    assert np.allclose(cos_v, np.asarray([-1.0, 1.0, -1.0], dtype=np.float32), atol=1.0e-6)


def test_phase_and_rhohv_transforms_are_finite() -> None:
    ph_sin, ph_cos = phase_sin_cos(np.asarray([0.0, 90.0, 180.0], dtype=np.float32))
    rho = transform_rhohv(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))

    assert np.allclose(ph_sin, np.asarray([0.0, 1.0, 0.0], dtype=np.float32), atol=1.0e-6)
    assert np.all(np.isfinite(rho))


def test_fill_invalid_replaces_nan_and_infinity() -> None:
    out = fill_invalid(np.asarray([1.0, np.nan, np.inf, -np.inf], dtype=np.float32), fill_value=-7.0)

    assert np.allclose(out, np.asarray([1.0, -7.0, -7.0, -7.0], dtype=np.float32))

