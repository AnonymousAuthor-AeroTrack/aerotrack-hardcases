from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np


class DecisionFlag(str, Enum):
    USE_PROFILE = "use_profile"
    MASK_REGION = "mask_region"
    PROBABLE_BIO_EVENT = "probable_bio_event"
    UNCERTAIN_DO_NOT_TREND = "uncertain_do_not_trend"
    CURTAILMENT_TRIGGER_CANDIDATE = "curtailment_trigger_candidate"


@dataclass(frozen=True)
class AeroTrackCase:
    case_id: str
    site_id: str
    start_utc: str | None = None
    end_utc: str | None = None
    category: str = "unspecified"
    source_uris: tuple[str, ...] = ()
    local_paths: tuple[str, ...] = ()
    label_policy: str = "unlabeled"
    notes: str = ""

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "AeroTrackCase":
        return cls(
            case_id=str(data["case_id"]),
            site_id=str(data.get("site_id", "UNKNOWN")),
            start_utc=data.get("start_utc"),
            end_utc=data.get("end_utc"),
            category=str(data.get("category", "unspecified")),
            source_uris=tuple(str(v) for v in data.get("source_uris", ())),
            local_paths=tuple(str(v) for v in data.get("local_paths", ())),
            label_policy=str(data.get("label_policy", "unlabeled")),
            notes=str(data.get("notes", "")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "site_id": self.site_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "category": self.category,
            "source_uris": list(self.source_uris),
            "local_paths": list(self.local_paths),
            "label_policy": self.label_policy,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class RadarMomentVolume:
    """Common AeroTrack tensor schema.

    Moment fields are stored as `(time, azimuth, range)` arrays. Elevation is a
    per-azimuth or per-time/azimuth descriptor, not a fourth tensor dimension.
    """

    time_utc: tuple[str, ...]
    site_id: str
    fields: Mapping[str, np.ndarray]
    range_m: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    beam_height_m: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fields:
            raise ValueError("RadarMomentVolume requires at least one moment field")
        shapes = {str(k): np.asarray(v).shape for k, v in self.fields.items()}
        first_shape = next(iter(shapes.values()))
        if len(first_shape) != 3:
            raise ValueError(f"moment fields must be (T,A,R); got {first_shape}")
        for name, shape in shapes.items():
            if shape != first_shape:
                raise ValueError(f"field '{name}' shape {shape} does not match {first_shape}")
        T, A, R = first_shape
        if len(self.time_utc) != T:
            raise ValueError(f"time_utc length {len(self.time_utc)} does not match T={T}")
        if np.asarray(self.range_m).reshape(-1).size != R:
            raise ValueError("range_m length must match field range dimension")
        az = np.asarray(self.azimuth_deg)
        if az.shape not in {(A,), (T, A)}:
            raise ValueError("azimuth_deg must have shape (A,) or (T,A)")
        el = np.asarray(self.elevation_deg)
        if el.shape not in {(), (A,), (T, A)}:
            raise ValueError("elevation_deg must be scalar, (A,), or (T,A)")
        if self.valid_mask is not None and np.asarray(self.valid_mask).shape != first_shape:
            raise ValueError("valid_mask must match moment field shape")
        if self.beam_height_m is not None:
            bh = np.asarray(self.beam_height_m)
            if bh.shape not in {(R,), (A, R), first_shape}:
                raise ValueError("beam_height_m must have shape (R,), (A,R), or (T,A,R)")

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(map(int, next(iter(self.fields.values())).shape))  # type: ignore[return-value]

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(str(k) for k in self.fields.keys())

    def field(self, names: str | Sequence[str], *, default: float | None = None) -> np.ndarray:
        candidates = (names,) if isinstance(names, str) else tuple(names)
        lower_to_key = {str(k).lower(): str(k) for k in self.fields.keys()}
        for name in candidates:
            key = lower_to_key.get(str(name).lower())
            if key is not None:
                return np.asarray(self.fields[key], dtype=np.float32)
        if default is None:
            raise KeyError(f"none of the requested fields are available: {candidates}")
        return np.full(self.shape, float(default), dtype=np.float32)

    def valid(self) -> np.ndarray:
        if self.valid_mask is None:
            return np.ones(self.shape, dtype=bool)
        return np.asarray(self.valid_mask, dtype=bool)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "shape": list(self.shape),
            "field_names": list(self.field_names),
            "time_start_utc": self.time_utc[0] if self.time_utc else None,
            "time_end_utc": self.time_utc[-1] if self.time_utc else None,
        }


@dataclass(frozen=True)
class EventTrack:
    score: float
    time_indices: tuple[int, ...]
    azimuth_indices: tuple[int, ...]
    range_indices: tuple[int, ...]
    start_time_utc: str | None = None
    end_time_utc: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": float(self.score),
            "time_indices": list(self.time_indices),
            "azimuth_indices": list(self.azimuth_indices),
            "range_indices": list(self.range_indices),
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ReliabilityMetrics:
    brier_score: float | None = None
    reliability_bins: tuple[Mapping[str, Any], ...] = ()
    false_dropout_rate: float | None = None
    threshold_metrics: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "brier_score": self.brier_score,
            "reliability_bins": [dict(v) for v in self.reliability_bins],
            "false_dropout_rate": self.false_dropout_rate,
            "threshold_metrics": dict(self.threshold_metrics),
        }


@dataclass(frozen=True)
class BioPosterior:
    p_bio: np.ndarray
    p_bird: np.ndarray
    p_insect: np.ndarray
    p_weather_or_clutter: np.ndarray
    p_uncertain: np.ndarray
    density_proxy: np.ndarray
    reliability_score: np.ndarray
    decision_flags: tuple[DecisionFlag, ...] = ()
    event_tracks: tuple[EventTrack, ...] = ()
    calibration: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = np.asarray(self.p_bio).shape
        if len(shape) != 3:
            raise ValueError("p_bio must be (T,A,R)")
        for name in (
            "p_bird",
            "p_insect",
            "p_weather_or_clutter",
            "p_uncertain",
            "density_proxy",
            "reliability_score",
        ):
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must match p_bio shape")

    def summary_dict(self) -> dict[str, Any]:
        p_bio = np.asarray(self.p_bio, dtype=np.float32)
        reliability = np.asarray(self.reliability_score, dtype=np.float32)
        return {
            "shape": list(p_bio.shape),
            "p_bio_max": float(np.max(p_bio)) if p_bio.size else 0.0,
            "p_bio_mean": float(np.mean(p_bio)) if p_bio.size else 0.0,
            "reliability_mean": float(np.mean(reliability)) if reliability.size else 0.0,
            "decision_flags": [flag.value for flag in self.decision_flags],
            "event_tracks": [track.as_dict() for track in self.event_tracks],
            "calibration": dict(self.calibration),
        }


@dataclass(frozen=True)
class AeroTrackConfig:
    bio_threshold: float = 0.55
    event_threshold: float = 0.65
    min_reflectivity_dbz: float = 0.0
    max_bio_reflectivity_dbz: float = 35.0
    weather_rhohv_threshold: float = 0.90
    smoothing_alpha: float = 0.65
    reliability_threshold: float = 0.55
    enable_curtailment_candidate: bool = False
    tbd: Mapping[str, Any] = field(default_factory=dict)
    mixture: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "AeroTrackConfig":
        data = dict(data or {})
        return cls(
            bio_threshold=float(data.get("bio_threshold", cls.bio_threshold)),
            event_threshold=float(data.get("event_threshold", cls.event_threshold)),
            min_reflectivity_dbz=float(data.get("min_reflectivity_dbz", cls.min_reflectivity_dbz)),
            max_bio_reflectivity_dbz=float(
                data.get("max_bio_reflectivity_dbz", cls.max_bio_reflectivity_dbz)
            ),
            weather_rhohv_threshold=float(
                data.get("weather_rhohv_threshold", cls.weather_rhohv_threshold)
            ),
            smoothing_alpha=float(data.get("smoothing_alpha", cls.smoothing_alpha)),
            reliability_threshold=float(data.get("reliability_threshold", cls.reliability_threshold)),
            enable_curtailment_candidate=bool(
                data.get("enable_curtailment_candidate", cls.enable_curtailment_candidate)
            ),
            tbd=dict(data.get("tbd", {})),
            mixture=dict(data.get("mixture", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "bio_threshold": self.bio_threshold,
            "event_threshold": self.event_threshold,
            "min_reflectivity_dbz": self.min_reflectivity_dbz,
            "max_bio_reflectivity_dbz": self.max_bio_reflectivity_dbz,
            "weather_rhohv_threshold": self.weather_rhohv_threshold,
            "smoothing_alpha": self.smoothing_alpha,
            "reliability_threshold": self.reliability_threshold,
            "enable_curtailment_candidate": self.enable_curtailment_candidate,
            "tbd": dict(self.tbd),
            "mixture": dict(self.mixture),
        }

    def stable_hash(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class AeroTrackResult:
    case: AeroTrackCase
    config_hash: str
    volume_summary: Mapping[str, Any]
    posterior: BioPosterior
    metrics: ReliabilityMetrics
    warnings: tuple[str, ...] = ()
    artifact_paths: Mapping[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case.as_dict(),
            "config_hash": self.config_hash,
            "volume_summary": dict(self.volume_summary),
            "posterior": self.posterior.summary_dict(),
            "metrics": self.metrics.as_dict(),
            "warnings": list(self.warnings),
            "artifact_paths": dict(self.artifact_paths),
        }
