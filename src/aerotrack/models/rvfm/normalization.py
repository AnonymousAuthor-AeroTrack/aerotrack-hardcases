from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RVFMNormalizationConfig:
    reflectivity_clip_dbz: tuple[float, float] = (-30.0, 60.0)
    reflectivity_mu: float = 10.0
    reflectivity_sigma: float = 20.0
    nyquist_velocity_mps: float = 32.0
    spectrum_width_max_mps: float = 20.0
    zdr_clip_db: tuple[float, float] = (-5.0, 10.0)
    zdr_mu: float = 0.0
    zdr_sigma: float = 3.0
    rhohv_clip: tuple[float, float] = (0.05, 0.999)
    rhohv_epsilon: float = 1.0e-4


def _as_float32(values: np.ndarray | float) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _safe_denominator(value: float, *, fallback: float = 1.0) -> float:
    value = float(value)
    if not np.isfinite(value) or abs(value) <= 1.0e-6:
        return float(fallback)
    return value


def finite_mask(values: np.ndarray) -> np.ndarray:
    return np.isfinite(np.asarray(values, dtype=np.float32))


def fill_invalid(values: np.ndarray, *, fill_value: float = 0.0) -> np.ndarray:
    arr = _as_float32(values)
    return np.where(np.isfinite(arr), arr, float(fill_value)).astype(np.float32)


def normalize_reflectivity_dbz(
    values: np.ndarray,
    config: RVFMNormalizationConfig = RVFMNormalizationConfig(),
) -> np.ndarray:
    arr = _as_float32(values)
    lo, hi = config.reflectivity_clip_dbz
    clipped = np.clip(arr, float(lo), float(hi))
    return ((clipped - float(config.reflectivity_mu)) / _safe_denominator(config.reflectivity_sigma)).astype(
        np.float32
    )


def velocity_sin_cos(
    values: np.ndarray,
    *,
    nyquist_velocity_mps: float,
) -> tuple[np.ndarray, np.ndarray]:
    nyquist = _safe_denominator(nyquist_velocity_mps, fallback=32.0)
    scaled = np.clip(_as_float32(values) / nyquist, -1.0, 1.0)
    return np.sin(np.pi * scaled).astype(np.float32), np.cos(np.pi * scaled).astype(np.float32)


def normalize_spectrum_width(
    values: np.ndarray,
    config: RVFMNormalizationConfig = RVFMNormalizationConfig(),
) -> np.ndarray:
    arr = np.clip(_as_float32(values), 0.0, float(config.spectrum_width_max_mps))
    return np.log1p(arr).astype(np.float32)


def normalize_zdr(
    values: np.ndarray,
    config: RVFMNormalizationConfig = RVFMNormalizationConfig(),
) -> np.ndarray:
    arr = _as_float32(values)
    lo, hi = config.zdr_clip_db
    clipped = np.clip(arr, float(lo), float(hi))
    return ((clipped - float(config.zdr_mu)) / _safe_denominator(config.zdr_sigma)).astype(np.float32)


def transform_rhohv(
    values: np.ndarray,
    config: RVFMNormalizationConfig = RVFMNormalizationConfig(),
) -> np.ndarray:
    lo, hi = config.rhohv_clip
    eps = float(config.rhohv_epsilon)
    rho = np.clip(_as_float32(values), float(lo), float(hi))
    return np.log((rho + eps) / (1.0 - rho + eps)).astype(np.float32)


def phase_sin_cos(values_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radians = np.deg2rad(_as_float32(values_deg))
    return np.sin(radians).astype(np.float32), np.cos(radians).astype(np.float32)

