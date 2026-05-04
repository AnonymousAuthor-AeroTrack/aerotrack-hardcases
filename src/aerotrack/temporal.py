from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.scoring.tbd_viterbi import TBDViterbiParams, tbd_viterbi_score

from .schemas import EventTrack, RadarMomentVolume


def _params_from_mapping(data: Mapping[str, Any] | None) -> TBDViterbiParams:
    data = dict(data or {})
    allowed = {
        "r_max_bins",
        "d_max_bins",
        "lambda_v",
        "lambda_d",
        "lambda_a",
        "top_p_per_frame",
        "max_paths",
        "tube_radius",
        "trim_quantile",
        "allow_start",
        "start_bonus",
        "epsilon",
        "fallback_topk_frac",
        "reduce",
        "presence_mode",
        "presence_topk_frac_active",
        "presence_trim_q",
    }
    return TBDViterbiParams(**{k: v for k, v in data.items() if k in allowed})


def bioscatter_tbd_tracks(
    p_bio: np.ndarray,
    volume: RadarMomentVolume,
    *,
    params: Mapping[str, Any] | TBDViterbiParams | None = None,
    score_threshold: float = 0.05,
) -> tuple[EventTrack, ...]:
    """Extract temporally coherent bioscatter tracks from `(T,A,R)` probabilities."""

    p = np.asarray(p_bio, dtype=np.float32)
    if p.ndim != 3:
        raise ValueError(f"p_bio must be (T,A,R), got {p.shape}")
    if isinstance(params, TBDViterbiParams):
        tbd_params = params
    else:
        tbd_params = _params_from_mapping(params)

    evidence = np.clip(p, 0.0, 1.0) + float(tbd_params.epsilon)
    sums = evidence.sum(axis=(1, 2), keepdims=True)
    evidence = evidence / np.maximum(sums, float(tbd_params.epsilon))
    score, paths, meta = tbd_viterbi_score(evidence, tbd_params, check_and_softmax=False)
    if score < float(score_threshold):
        return ()

    tracks: list[EventTrack] = []
    T = p.shape[0]
    for path in paths:
        valid = (path.d_idx >= 0) & (path.r_idx >= 0)
        time_idx = np.arange(T, dtype=np.int32)[valid]
        if time_idx.size == 0:
            continue
        tracks.append(
            EventTrack(
                score=float(path.presence_score if path.presence_score > 0 else score),
                time_indices=tuple(int(v) for v in time_idx.tolist()),
                azimuth_indices=tuple(int(v) for v in path.d_idx[valid].tolist()),
                range_indices=tuple(int(v) for v in path.r_idx[valid].tolist()),
                start_time_utc=volume.time_utc[int(time_idx[0])],
                end_time_utc=volume.time_utc[int(time_idx[-1])],
                metadata={
                    "total_score": float(path.total_score),
                    "birth_t": float(path.meta.get("birth_t", 0.0)),
                    "tbd_meta": dict(meta),
                },
            )
        )
    return tuple(tracks)
