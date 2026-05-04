from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .baseline import fixed_threshold_bioscatter, naive_temporal_smoother
from .calibration import labeled_reliability_metrics
from .ingest import build_synthetic_volume, load_config, read_moment_sequence
from .mixture import bird_insect_mixture
from .schemas import (
    AeroTrackCase,
    AeroTrackConfig,
    AeroTrackResult,
    BioPosterior,
    DecisionFlag,
    RadarMomentVolume,
    ReliabilityMetrics,
)
from .temporal import bioscatter_tbd_tracks


def _resolve_volume(case: AeroTrackCase, volume: RadarMomentVolume | None) -> RadarMomentVolume:
    if volume is not None:
        return volume
    if case.case_id == "synthetic_smoke" or case.category.startswith("synthetic"):
        return build_synthetic_volume(site_id=case.site_id, include_signal=True, weak=True)
    if case.local_paths:
        return read_moment_sequence(case.local_paths, site_id=case.site_id)
    raise ValueError(f"case {case.case_id!r} has no local_paths and is not synthetic")


def _decision_flags(
    *,
    posterior: BioPosterior,
    reliability_threshold: float,
    event_threshold: float,
    enable_curtailment_candidate: bool,
) -> tuple[DecisionFlag, ...]:
    flags: list[DecisionFlag] = []
    p_bio_max = float(np.max(posterior.p_bio)) if posterior.p_bio.size else 0.0
    weather_mean = float(np.mean(posterior.p_weather_or_clutter)) if posterior.p_bio.size else 1.0
    reliability_mean = float(np.mean(posterior.reliability_score)) if posterior.p_bio.size else 0.0
    uncertain_mean = float(np.mean(posterior.p_uncertain)) if posterior.p_bio.size else 1.0

    if weather_mean > 0.65:
        flags.append(DecisionFlag.MASK_REGION)
    if p_bio_max >= float(event_threshold) and posterior.event_tracks:
        flags.append(DecisionFlag.PROBABLE_BIO_EVENT)
    if reliability_mean >= float(reliability_threshold) and weather_mean <= 0.65:
        flags.append(DecisionFlag.USE_PROFILE)
    if uncertain_mean > 0.45 or reliability_mean < float(reliability_threshold):
        flags.append(DecisionFlag.UNCERTAIN_DO_NOT_TREND)
    if enable_curtailment_candidate and posterior.event_tracks and float(np.max(posterior.p_bird)) > 0.5:
        flags.append(DecisionFlag.CURTAILMENT_TRIGGER_CANDIDATE)
    return tuple(dict.fromkeys(flags))


def run_case(
    case: AeroTrackCase | Mapping[str, Any],
    config: AeroTrackConfig | Mapping[str, Any] | str | Path | None = None,
    *,
    volume: RadarMomentVolume | None = None,
) -> AeroTrackResult:
    case_obj = case if isinstance(case, AeroTrackCase) else AeroTrackCase.from_mapping(case)
    cfg = config if isinstance(config, AeroTrackConfig) else load_config(config)
    vol = _resolve_volume(case_obj, volume)
    warnings: list[str] = []

    baseline = fixed_threshold_bioscatter(vol, cfg)
    p_bio = naive_temporal_smoother(baseline.p_bio, alpha=cfg.smoothing_alpha)
    tracks = bioscatter_tbd_tracks(
        p_bio,
        vol,
        params=cfg.tbd,
        score_threshold=float(cfg.tbd.get("score_threshold", 0.02)),
    )
    p_bird, p_insect, p_mix_uncertain = bird_insect_mixture(vol, p_bio, config=cfg.mixture)
    p_uncertain = np.clip(np.maximum(baseline.p_uncertain, p_mix_uncertain), 0.0, 1.0).astype(np.float32)
    reliability = np.clip(
        np.maximum(p_bio, 1.0 - p_bio) * (1.0 - 0.75 * baseline.p_weather_or_clutter),
        0.0,
        1.0,
    ).astype(np.float32)

    provisional = BioPosterior(
        p_bio=p_bio,
        p_bird=p_bird,
        p_insect=p_insect,
        p_weather_or_clutter=baseline.p_weather_or_clutter,
        p_uncertain=p_uncertain,
        density_proxy=baseline.density_proxy,
        reliability_score=reliability,
        event_tracks=tracks,
        calibration={
            "bio_threshold": cfg.bio_threshold,
            "event_threshold": cfg.event_threshold,
            "method": "fixed_threshold_plus_temporal_smoothing_v0",
        },
    )
    flags = _decision_flags(
        posterior=provisional,
        reliability_threshold=cfg.reliability_threshold,
        event_threshold=cfg.event_threshold,
        enable_curtailment_candidate=cfg.enable_curtailment_candidate,
    )
    posterior = BioPosterior(
        p_bio=provisional.p_bio,
        p_bird=provisional.p_bird,
        p_insect=provisional.p_insect,
        p_weather_or_clutter=provisional.p_weather_or_clutter,
        p_uncertain=provisional.p_uncertain,
        density_proxy=provisional.density_proxy,
        reliability_score=provisional.reliability_score,
        decision_flags=flags,
        event_tracks=provisional.event_tracks,
        calibration=provisional.calibration,
    )

    label_mask = vol.metadata.get("label_mask") if isinstance(vol.metadata, Mapping) else None
    if label_mask is not None:
        metrics = labeled_reliability_metrics(posterior.p_bio, np.asarray(label_mask, dtype=bool), threshold=cfg.bio_threshold)
    else:
        warnings.append("no label_mask available; reliability metrics are unlabeled summaries only")
        metrics = ReliabilityMetrics(
            threshold_metrics={
                "threshold": cfg.bio_threshold,
                "cell_alert_rate": float(np.mean(posterior.p_bio >= cfg.bio_threshold)),
            }
        )

    return AeroTrackResult(
        case=case_obj,
        config_hash=cfg.stable_hash(),
        volume_summary=vol.summary_dict(),
        posterior=posterior,
        metrics=metrics,
        warnings=tuple(warnings),
    )
