from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .schemas import RadarMomentVolume


VELOCITY_ALIASES = ("radial_velocity", "velocity", "vel", "vradh")
WIDTH_ALIASES = ("spectrum_width", "width", "sw", "wradh")


def _log_gaussian_diag(x0: np.ndarray, x1: np.ndarray, mean: tuple[float, float], var: tuple[float, float]) -> np.ndarray:
    v0 = max(float(var[0]), 1e-6)
    v1 = max(float(var[1]), 1e-6)
    return -0.5 * (((x0 - float(mean[0])) ** 2) / v0 + ((x1 - float(mean[1])) ** 2) / v1 + np.log(v0 * v1))


def bird_insect_mixture(
    volume: RadarMomentVolume,
    p_bio: np.ndarray,
    *,
    config: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate unconditional bird/insect/uncertain probabilities.

    The feature model is deliberately simple: airspeed proxy is `abs(radial_velocity)`
    and spread proxy is spectrum width. If either field is missing, all biological
    mass is marked uncertain.
    """

    config = dict(config or {})
    p = np.clip(np.asarray(p_bio, dtype=np.float32), 0.0, 1.0)
    try:
        airspeed = np.abs(volume.field(VELOCITY_ALIASES)).astype(np.float32)
        spread = np.clip(volume.field(WIDTH_ALIASES), 0.0, None).astype(np.float32)
    except KeyError:
        zeros = np.zeros_like(p, dtype=np.float32)
        return zeros, zeros, p.copy()
    finite_features = np.isfinite(airspeed) & np.isfinite(spread)
    airspeed = np.where(finite_features, airspeed, 0.0).astype(np.float32)
    spread = np.where(finite_features, spread, 0.0).astype(np.float32)

    bird_mean = tuple(config.get("bird_mean", (12.0, 2.5)))
    insect_mean = tuple(config.get("insect_mean", (3.0, 0.8)))
    bird_var = tuple(config.get("bird_var", (25.0, 2.0)))
    insect_var = tuple(config.get("insect_var", (9.0, 0.5)))
    prior_bird = float(config.get("prior_bird", 0.5))
    prior_bird = float(np.clip(prior_bird, 1e-4, 1.0 - 1e-4))

    log_bird = np.log(prior_bird) + _log_gaussian_diag(airspeed, spread, bird_mean, bird_var)
    log_insect = np.log(1.0 - prior_bird) + _log_gaussian_diag(airspeed, spread, insect_mean, insect_var)
    max_log = np.maximum(log_bird, log_insect)
    bird_cond = np.exp(log_bird - max_log)
    insect_cond = np.exp(log_insect - max_log)
    denom = np.maximum(bird_cond + insect_cond, 1e-12)
    bird_cond = bird_cond / denom
    insect_cond = insect_cond / denom

    confidence = np.abs(bird_cond - insect_cond).astype(np.float32)
    uncertain_cond = np.clip(1.0 - confidence, 0.0, 1.0)
    class_mass = np.clip(1.0 - uncertain_cond, 0.0, 1.0)
    p_bird = np.where(finite_features, p * class_mass * bird_cond, 0.0).astype(np.float32)
    p_insect = np.where(finite_features, p * class_mass * insect_cond, 0.0).astype(np.float32)
    p_uncertain = np.where(finite_features, np.clip(p - p_bird - p_insect, 0.0, 1.0), p).astype(np.float32)
    return p_bird, p_insect, p_uncertain
