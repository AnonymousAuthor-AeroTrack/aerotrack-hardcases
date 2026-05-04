from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .eventing import probability_event_score


FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "reflectivity": ("reflectivity", "reflectivity_dbz", "REF", "DBZH", "DBZ"),
    "velocity": ("velocity", "radial_velocity", "VEL", "VRADH", "VRAD"),
    "spectrum_width": ("spectrum_width", "SW", "WRADH"),
    "differential_reflectivity": ("differential_reflectivity", "zdr_db", "ZDR"),
    "cross_correlation_ratio": ("cross_correlation_ratio", "rhohv", "rho_hv", "RHOHV"),
    "differential_phase": ("differential_phase", "phidp_deg", "PHIDP"),
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"array_shape": list(value.shape), "array_dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@dataclass(frozen=True)
class RadarVolume:
    volume_id: str
    radar_id: str
    time_utc: str
    fields: Mapping[str, np.ndarray]
    sweeps: tuple[int, ...] = ()
    azimuth: np.ndarray | None = None
    range_m: np.ndarray | None = None
    elevation_deg: np.ndarray | None = None
    nyquist_velocity: float | None = None
    vcp: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fields:
            raise ValueError("RadarVolume requires at least one field")
        shapes = {name: np.asarray(values).shape for name, values in self.fields.items()}
        first = next(iter(shapes.values()))
        for name, shape in shapes.items():
            if shape != first:
                raise ValueError(f"field {name!r} shape {shape} does not match {first}")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(map(int, next(iter(self.fields.values())).shape))

    def field(self, canonical_or_alias: str, *, default: float | None = None) -> np.ndarray:
        names = FIELD_ALIASES.get(str(canonical_or_alias), (str(canonical_or_alias),))
        lower_to_key = {str(k).lower(): str(k) for k in self.fields}
        for name in names:
            key = lower_to_key.get(name.lower())
            if key is not None:
                return np.asarray(self.fields[key], dtype=np.float32)
        if default is None:
            raise KeyError(f"field {canonical_or_alias!r} is not available")
        return np.full(self.shape, float(default), dtype=np.float32)

    def as_json_dict(self) -> dict[str, Any]:
        return {
            "volume_id": self.volume_id,
            "radar_id": self.radar_id,
            "time_utc": self.time_utc,
            "field_names": sorted(str(k) for k in self.fields),
            "shape": list(self.shape),
            "sweeps": list(self.sweeps),
            "nyquist_velocity": self.nyquist_velocity,
            "vcp": self.vcp,
            "metadata": _json_safe(self.metadata),
        }


@dataclass(frozen=True)
class WeatherContext:
    masks: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WindContext:
    u_mps: np.ndarray | None = None
    v_mps: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseBundle:
    case_id: str
    radar_id: str
    start_time_utc: str
    end_time_utc: str
    volumes: tuple[RadarVolume, ...]
    grid: Mapping[str, Any] | None = None
    weather_context: WeatherContext | None = None
    wind_context: WindContext | None = None
    masks: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_case_json(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "radar_id": self.radar_id,
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "volumes": [volume.as_json_dict() for volume in self.volumes],
            "grid": _json_safe(self.grid),
            "masks": {name: {"shape": list(mask.shape)} for name, mask in self.masks.items()},
            "metadata": _json_safe(self.metadata),
        }


@dataclass(frozen=True)
class PredictedEvent:
    event_id: str
    case_id: str
    event_type: str
    start_time_utc: str
    end_time_utc: str
    score: float
    peak_time_utc: str | None = None
    region_mask_id: str | None = None
    confidence: float | None = None
    p_bird_like: float | None = None
    p_insect_like: float | None = None
    weather_risk: float | None = None
    clutter_risk: float | None = None
    estimated_integrated_density: float | None = None
    estimated_direction_deg: float | None = None
    estimated_speed_mps: float | None = None

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "PredictedEvent":
        return cls(
            event_id=str(row["event_id"]),
            case_id=str(row["case_id"]),
            event_type=str(row.get("event_type", "unknown")),
            start_time_utc=str(row.get("start_time_utc", "")),
            peak_time_utc=None if row.get("peak_time_utc") is None else str(row.get("peak_time_utc")),
            end_time_utc=str(row.get("end_time_utc", "")),
            region_mask_id=None if row.get("region_mask_id") is None else str(row.get("region_mask_id")),
            score=float(row.get("score", 0.0)),
            confidence=None if row.get("confidence") is None else float(row.get("confidence")),
            p_bird_like=None if row.get("p_bird_like") is None else float(row.get("p_bird_like")),
            p_insect_like=None if row.get("p_insect_like") is None else float(row.get("p_insect_like")),
            weather_risk=None if row.get("weather_risk") is None else float(row.get("weather_risk")),
            clutter_risk=None if row.get("clutter_risk") is None else float(row.get("clutter_risk")),
            estimated_integrated_density=(
                None if row.get("estimated_integrated_density") is None else float(row.get("estimated_integrated_density"))
            ),
            estimated_direction_deg=None if row.get("estimated_direction_deg") is None else float(row.get("estimated_direction_deg")),
            estimated_speed_mps=None if row.get("estimated_speed_mps") is None else float(row.get("estimated_speed_mps")),
        )

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class MethodOutput:
    case_id: str
    method_name: str
    method_version: str
    p_bio: np.ndarray
    p_bird_like: np.ndarray | None = None
    p_insect_like: np.ndarray | None = None
    p_weather: np.ndarray | None = None
    p_clutter: np.ndarray | None = None
    p_unknown: np.ndarray | None = None
    eta_bio: np.ndarray | None = None
    density: np.ndarray | None = None
    u_velocity: np.ndarray | None = None
    v_velocity: np.ndarray | None = None
    confidence: np.ndarray | None = None
    uncertainty: np.ndarray | None = None
    lower_interval: np.ndarray | None = None
    upper_interval: np.ndarray | None = None
    events: tuple[PredictedEvent, ...] = ()
    runtime_seconds: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = np.asarray(self.p_bio).shape
        if len(shape) < 3:
            raise ValueError("p_bio must be at least 3D")
        for name in (
            "p_bird_like",
            "p_insect_like",
            "p_weather",
            "p_clutter",
            "p_unknown",
            "eta_bio",
            "density",
            "u_velocity",
            "v_velocity",
            "confidence",
            "uncertainty",
            "lower_interval",
            "upper_interval",
        ):
            value = getattr(self, name)
            if value is not None and np.asarray(value).shape != shape:
                raise ValueError(f"{name} must match p_bio shape")

    def event_score(self, *, alert_fraction: float = 0.01) -> float:
        if self.events:
            return float(max(event.score for event in self.events))
        return probability_event_score(self.p_bio, alert_fraction=alert_fraction)

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {"p_bio": np.asarray(self.p_bio, dtype=np.float32)}
        for name in (
            "p_bird_like",
            "p_insect_like",
            "p_weather",
            "p_clutter",
            "p_unknown",
            "eta_bio",
            "density",
            "u_velocity",
            "v_velocity",
            "confidence",
            "uncertainty",
            "lower_interval",
            "upper_interval",
        ):
            value = getattr(self, name)
            if value is not None:
                arrays[name] = np.asarray(value, dtype=np.float32)
        metadata = {
            "case_id": self.case_id,
            "method_name": self.method_name,
            "method_version": self.method_version,
            "runtime_seconds": float(self.runtime_seconds),
            "events": [event.as_dict() for event in self.events],
            "metadata": _json_safe(self.metadata),
        }
        arrays["method_output_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
        np.savez_compressed(out, **arrays)
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "MethodOutput":
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["method_output_json"].item()))
            kwargs = {name: np.asarray(payload[name], dtype=np.float32) for name in payload.files if name != "method_output_json"}
        return cls(
            case_id=str(metadata["case_id"]),
            method_name=str(metadata["method_name"]),
            method_version=str(metadata["method_version"]),
            runtime_seconds=float(metadata.get("runtime_seconds", 0.0)),
            events=tuple(PredictedEvent.from_mapping(row) for row in metadata.get("events", ())),
            metadata=dict(metadata.get("metadata", {})),
            **kwargs,
        )
