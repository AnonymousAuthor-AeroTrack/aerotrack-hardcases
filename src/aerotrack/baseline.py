from __future__ import annotations

import numpy as np

from .schemas import AeroTrackConfig, BioPosterior, RadarMomentVolume


REFLECTIVITY_ALIASES = ("reflectivity", "dbzh", "ref", "z")
RHOHV_ALIASES = ("cross_correlation_ratio", "rhohv", "rho_hv")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _field(volume: RadarMomentVolume, aliases: tuple[str, ...], default: float | None = None) -> np.ndarray:
    return volume.field(aliases, default=default)


def weather_clutter_risk(volume: RadarMomentVolume, config: AeroTrackConfig) -> np.ndarray:
    reflectivity = _field(volume, REFLECTIVITY_ALIASES, default=-10.0)
    rhohv = _field(volume, RHOHV_ALIASES, default=0.75)
    high_corr = _sigmoid((rhohv - float(config.weather_rhohv_threshold)) / 0.025)
    high_ref = _sigmoid((reflectivity - 20.0) / 4.0)
    invalid = ~volume.valid()
    risk = np.clip(high_corr * high_ref, 0.0, 1.0).astype(np.float32)
    risk[invalid] = 1.0
    return risk


def fixed_threshold_bioscatter(
    volume: RadarMomentVolume,
    config: AeroTrackConfig | None = None,
) -> BioPosterior:
    """Build a conservative moment-domain bioscatter posterior.

    This is intentionally a baseline, not a claim of state-of-the-art biology
    classification. It provides stable input for temporal ablations.
    """

    config = config or AeroTrackConfig()
    reflectivity = _field(volume, REFLECTIVITY_ALIASES, default=-10.0)
    rhohv = _field(volume, RHOHV_ALIASES, default=0.75)
    valid = volume.valid()

    lower = _sigmoid((reflectivity - float(config.min_reflectivity_dbz)) / 2.5)
    upper = _sigmoid((float(config.max_bio_reflectivity_dbz) - reflectivity) / 4.0)
    moderate_reflectivity = lower * upper
    non_weather_corr = 1.0 - _sigmoid((rhohv - float(config.weather_rhohv_threshold)) / 0.03)
    p_bio = np.clip(moderate_reflectivity * (0.55 + 0.45 * non_weather_corr), 0.0, 1.0)
    p_bio = np.where(valid, p_bio, 0.0).astype(np.float32)

    weather = weather_clutter_risk(volume, config)
    density_proxy = np.clip(reflectivity - float(config.min_reflectivity_dbz), 0.0, None).astype(np.float32)
    uncertain = np.clip(1.0 - np.maximum(p_bio, weather), 0.0, 1.0).astype(np.float32)
    reliability = np.clip(np.maximum(p_bio, 1.0 - p_bio) * (1.0 - 0.75 * weather), 0.0, 1.0).astype(
        np.float32
    )
    zeros = np.zeros_like(p_bio, dtype=np.float32)

    return BioPosterior(
        p_bio=p_bio,
        p_bird=zeros,
        p_insect=zeros,
        p_weather_or_clutter=weather,
        p_uncertain=uncertain,
        density_proxy=density_proxy,
        reliability_score=reliability,
    )


def naive_temporal_smoother(p_bio: np.ndarray, *, alpha: float = 0.65) -> np.ndarray:
    p = np.asarray(p_bio, dtype=np.float32)
    if p.ndim != 3:
        raise ValueError(f"p_bio must be (T,A,R), got {p.shape}")
    if p.shape[0] == 0:
        return p.copy()
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = np.zeros_like(p, dtype=np.float32)
    out[0] = p[0]
    for t in range(1, p.shape[0]):
        out[t] = alpha * p[t] + (1.0 - alpha) * out[t - 1]
    return np.clip(out, 0.0, 1.0)
