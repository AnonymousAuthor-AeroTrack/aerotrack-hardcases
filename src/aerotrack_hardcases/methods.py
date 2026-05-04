from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

try:  # Support both repo-root execution and installed/PYTHONPATH=src execution.
    from aerotrack.baseline import fixed_threshold_bioscatter, naive_temporal_smoother
    from aerotrack.pipeline import run_case
    from aerotrack.schemas import AeroTrackCase, AeroTrackConfig, EventTrack, RadarMomentVolume
except ImportError:  # pragma: no cover - repo-root fallback
    from src.aerotrack.baseline import fixed_threshold_bioscatter, naive_temporal_smoother
    from src.aerotrack.pipeline import run_case
    from src.aerotrack.schemas import AeroTrackCase, AeroTrackConfig, EventTrack, RadarMomentVolume

from .schemas import CaseBundle, MethodOutput, PredictedEvent
from .eventing import probability_event_components


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _finite(values: np.ndarray, *, nan: float = 0.0) -> np.ndarray:
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=float(nan), posinf=float(nan), neginf=float(nan))


def _bundle_volume(bundle: CaseBundle) -> RadarMomentVolume:
    existing = dict(bundle.metadata).get("_aerotrack_volume")
    if isinstance(existing, RadarMomentVolume):
        return existing
    if not bundle.volumes:
        raise ValueError(f"{bundle.case_id}: no volumes available")
    volume = bundle.volumes[0]
    fields = {str(k): np.asarray(v, dtype=np.float32) for k, v in volume.fields.items()}
    shape = next(iter(fields.values())).shape
    if len(shape) != 3:
        raise ValueError("HardCases v0 methods expect sequence fields shaped (time, azimuth, range)")
    T = int(shape[0])
    times = tuple(str(v) for v in volume.metadata.get("time_utc", [volume.time_utc] * T))
    return RadarMomentVolume(
        time_utc=times,
        site_id=bundle.radar_id,
        fields=fields,
        range_m=np.asarray(volume.range_m if volume.range_m is not None else np.arange(shape[2]), dtype=np.float32),
        azimuth_deg=np.asarray(volume.azimuth if volume.azimuth is not None else np.arange(shape[1]), dtype=np.float32),
        elevation_deg=np.asarray(volume.elevation_deg if volume.elevation_deg is not None else np.zeros(shape[1]), dtype=np.float32),
        metadata={"converted_from": "aerotrack_hardcases.RadarVolume"},
    )


def _simple_event(bundle: CaseBundle, p_bio: np.ndarray, *, method: str) -> tuple[PredictedEvent, ...]:
    components = probability_event_components(p_bio)
    score = float(components["score"])
    if score <= 0.0:
        return ()
    return (
        PredictedEvent(
            event_id=f"{bundle.case_id}:{method}:max",
            case_id=bundle.case_id,
            event_type="unknown",
            start_time_utc=bundle.start_time_utc,
            peak_time_utc=None,
            end_time_utc=bundle.end_time_utc,
            score=score,
            confidence=float(np.clip(score, 0.0, 1.0)),
            estimated_integrated_density=float(components["mean_area_cells"]),
        ),
    )


def _track_events(bundle: CaseBundle, tracks: tuple[EventTrack, ...], *, method: str) -> tuple[PredictedEvent, ...]:
    events: list[PredictedEvent] = []
    for idx, track in enumerate(tracks):
        score = float(track.score)
        events.append(
            PredictedEvent(
                event_id=f"{bundle.case_id}:{method}:track:{idx}",
                case_id=bundle.case_id,
                event_type="migration",
                start_time_utc=track.start_time_utc or bundle.start_time_utc,
                peak_time_utc=None,
                end_time_utc=track.end_time_utc or bundle.end_time_utc,
                score=score,
                confidence=float(np.clip(score, 0.0, 1.0)),
                estimated_integrated_density=float(len(track.time_indices)),
            )
        )
    return tuple(events)


@dataclass(frozen=True)
class MethodRunner:
    name: str
    version: str = "0.1.0"

    def run(self, bundle: CaseBundle) -> MethodOutput:  # pragma: no cover - abstract contract
        raise NotImplementedError


class FixedThresholdMethod(MethodRunner):
    def __init__(self, config: AeroTrackConfig | None = None) -> None:
        super().__init__("fixed_threshold")
        object.__setattr__(self, "config", config or AeroTrackConfig())

    def run(self, bundle: CaseBundle) -> MethodOutput:
        start = time.perf_counter()
        posterior = fixed_threshold_bioscatter(_bundle_volume(bundle), self.config)
        return MethodOutput(
            case_id=bundle.case_id,
            method_name=self.name,
            method_version=self.version,
            p_bio=posterior.p_bio,
            p_weather=posterior.p_weather_or_clutter,
            confidence=posterior.reliability_score,
            uncertainty=posterior.p_uncertain,
            density=posterior.density_proxy,
            events=_simple_event(bundle, posterior.p_bio, method=self.name),
            runtime_seconds=time.perf_counter() - start,
        )


class ScanLocalMethod(FixedThresholdMethod):
    def __init__(self, config: AeroTrackConfig | None = None) -> None:
        super().__init__(config=config)
        object.__setattr__(self, "name", "scan_local")

    def run(self, bundle: CaseBundle) -> MethodOutput:
        start = time.perf_counter()
        volume = _bundle_volume(bundle)
        posterior = fixed_threshold_bioscatter(volume, self.config)
        velocity = _finite(volume.field(("radial_velocity", "velocity"), default=0.0), nan=0.0)
        width = _finite(volume.field(("spectrum_width", "sw"), default=1.0), nan=1.0)
        zdr = _finite(volume.field(("differential_reflectivity", "zdr"), default=0.0), nan=0.0)

        motion_support = _sigmoid((np.abs(velocity) - 1.0) / 2.5)
        width_support = _sigmoid((width - 0.25) / 0.5) * _sigmoid((9.0 - width) / 2.0)
        zdr_support = _sigmoid((4.0 - np.abs(zdr)) / 1.5)
        modifier = np.clip(0.60 + 0.25 * motion_support + 0.10 * width_support + 0.05 * zdr_support, 0.25, 1.15)
        p_bio = np.clip(posterior.p_bio * modifier * (1.0 - 0.35 * posterior.p_weather_or_clutter), 0.0, 1.0).astype(np.float32)
        uncertainty = np.clip(1.0 - np.maximum(p_bio, posterior.p_weather_or_clutter), 0.0, 1.0).astype(np.float32)
        return MethodOutput(
            case_id=bundle.case_id,
            method_name=self.name,
            method_version=self.version,
            p_bio=p_bio,
            p_weather=posterior.p_weather_or_clutter,
            confidence=np.clip(1.0 - uncertainty, 0.0, 1.0).astype(np.float32),
            uncertainty=uncertainty,
            density=posterior.density_proxy,
            events=_simple_event(bundle, p_bio, method=self.name),
            runtime_seconds=time.perf_counter() - start,
        )


class NaiveSmootherMethod(MethodRunner):
    def __init__(self, config: AeroTrackConfig | None = None, *, alpha: float | None = None) -> None:
        super().__init__("naive_smoother")
        cfg = config or AeroTrackConfig()
        object.__setattr__(self, "config", cfg)
        object.__setattr__(self, "alpha", float(cfg.smoothing_alpha if alpha is None else alpha))

    def run(self, bundle: CaseBundle) -> MethodOutput:
        start = time.perf_counter()
        baseline = fixed_threshold_bioscatter(_bundle_volume(bundle), self.config)
        p_bio = naive_temporal_smoother(baseline.p_bio, alpha=self.alpha)
        uncertainty = np.clip(1.0 - np.maximum(p_bio, baseline.p_weather_or_clutter), 0.0, 1.0).astype(np.float32)
        return MethodOutput(
            case_id=bundle.case_id,
            method_name=self.name,
            method_version=self.version,
            p_bio=p_bio,
            p_weather=baseline.p_weather_or_clutter,
            confidence=np.clip(1.0 - uncertainty, 0.0, 1.0).astype(np.float32),
            uncertainty=uncertainty,
            density=baseline.density_proxy,
            events=_simple_event(bundle, p_bio, method=self.name),
            runtime_seconds=time.perf_counter() - start,
        )


class AeroTrackCurrentMethod(MethodRunner):
    def __init__(self, config: AeroTrackConfig | None = None) -> None:
        super().__init__("aerotrack_current")
        cfg = config or AeroTrackConfig()
        if not cfg.tbd:
            cfg = replace(
                cfg,
                tbd={
                    "score_threshold": 0.0,
                    "max_paths": 2,
                    "top_p_per_frame": 256,
                },
            )
        object.__setattr__(self, "config", cfg)

    def run(self, bundle: CaseBundle) -> MethodOutput:
        start = time.perf_counter()
        case = dict(bundle.metadata).get("case", {})
        result = run_case(
            AeroTrackCase(
                case_id=bundle.case_id,
                site_id=bundle.radar_id,
                start_utc=bundle.start_time_utc,
                end_utc=bundle.end_time_utc,
                category=str(case.get("case_class", "hardcases")),
                source_uris=tuple(case.get("source_files", ())),
                local_paths=tuple(case.get("local_paths", ())),
                label_policy=str(case.get("label_policy", "unlabeled")),
            ),
            self.config,
            volume=_bundle_volume(bundle),
        )
        posterior = result.posterior
        events = _track_events(bundle, posterior.event_tracks, method=self.name) or _simple_event(
            bundle, posterior.p_bio, method=self.name
        )
        return MethodOutput(
            case_id=bundle.case_id,
            method_name=self.name,
            method_version=self.version,
            p_bio=posterior.p_bio,
            p_bird_like=posterior.p_bird,
            p_insect_like=posterior.p_insect,
            p_weather=posterior.p_weather_or_clutter,
            p_unknown=posterior.p_uncertain,
            confidence=posterior.reliability_score,
            uncertainty=posterior.p_uncertain,
            density=posterior.density_proxy,
            events=events,
            runtime_seconds=time.perf_counter() - start,
            metadata={"aerotrack_summary": result.as_dict()},
        )


class OracleMethod(MethodRunner):
    def __init__(self) -> None:
        super().__init__("oracle")

    def run(self, bundle: CaseBundle) -> MethodOutput:
        start = time.perf_counter()
        if "truth_bio" not in bundle.masks:
            raise ValueError(f"{bundle.case_id}: oracle requires truth_bio mask")
        p_bio = np.asarray(bundle.masks["truth_bio"], dtype=np.float32)
        return MethodOutput(
            case_id=bundle.case_id,
            method_name=self.name,
            method_version=self.version,
            p_bio=p_bio,
            confidence=np.ones_like(p_bio, dtype=np.float32),
            uncertainty=np.zeros_like(p_bio, dtype=np.float32),
            events=_simple_event(bundle, p_bio, method=self.name),
            runtime_seconds=time.perf_counter() - start,
        )


METHODS = {
    "fixed_threshold": FixedThresholdMethod,
    "scan_local": ScanLocalMethod,
    "naive_smoother": NaiveSmootherMethod,
    "aerotrack_current": AeroTrackCurrentMethod,
    "oracle": OracleMethod,
}


def run_named_method(name: str, bundle: CaseBundle, *, config: AeroTrackConfig | Mapping[str, float] | None = None) -> MethodOutput:
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; available: {sorted(METHODS)}")
    cfg = config if isinstance(config, AeroTrackConfig) else AeroTrackConfig.from_mapping(config)
    if name == "oracle":
        return METHODS[name]().run(bundle)
    return METHODS[name](config=cfg).run(bundle)  # type: ignore[misc]
