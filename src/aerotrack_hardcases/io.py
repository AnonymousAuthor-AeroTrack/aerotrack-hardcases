from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:  # Support both repo-root execution and installed/PYTHONPATH=src execution.
    from aerotrack.ingest import read_moment_sequence
    from aerotrack.schemas import RadarMomentVolume
    from aerotrack.stressors import apply_stressor
    from aerotrack.validation import limit_volume_grid
except ImportError:  # pragma: no cover - repo-root fallback
    from src.aerotrack.ingest import read_moment_sequence
    from src.aerotrack.schemas import RadarMomentVolume
    from src.aerotrack.stressors import apply_stressor
    from src.aerotrack.validation import limit_volume_grid

from .manifest import HardCase
from .schemas import CaseBundle, RadarVolume


def _volume_from_aerotrack(volume: RadarMomentVolume, *, volume_id: str) -> RadarVolume:
    return RadarVolume(
        volume_id=volume_id,
        radar_id=volume.site_id,
        time_utc=volume.time_utc[0] if volume.time_utc else "",
        fields={str(k): np.asarray(v, dtype=np.float32) for k, v in volume.fields.items()},
        sweeps=(0,),
        azimuth=np.asarray(volume.azimuth_deg, dtype=np.float32),
        range_m=np.asarray(volume.range_m, dtype=np.float32),
        elevation_deg=np.asarray(volume.elevation_deg, dtype=np.float32),
        metadata={
            "source_schema": "src.aerotrack.RadarMomentVolume",
            "time_utc": list(volume.time_utc),
            "shape": list(volume.shape),
            "metadata": {k: v for k, v in dict(volume.metadata).items() if k != "label_mask"},
        },
    )


def _truth_masks_from_volume(volume: RadarMomentVolume) -> dict[str, np.ndarray]:
    if "label_mask" not in volume.metadata:
        return {}
    mask = np.asarray(volume.metadata["label_mask"], dtype=bool)
    return {"truth_bio": mask} if mask.shape == volume.shape else {}


def load_case_bundle(
    case: HardCase | Mapping[str, Any],
    *,
    apply_case_stressor: bool = True,
    max_files: int | None = None,
    max_times: int | None = None,
    max_azimuth: int | None = None,
    max_range: int | None = None,
    azimuth_stride: int = 1,
    range_stride: int = 1,
) -> CaseBundle:
    hardcase = case if isinstance(case, HardCase) else HardCase.from_mapping(case)
    if not hardcase.local_paths:
        raise ValueError(f"{hardcase.case_id}: local_paths are required to load a CaseBundle")
    local_paths = hardcase.local_paths[: max(1, int(max_files))] if max_files is not None else hardcase.local_paths
    base = read_moment_sequence(local_paths, site_id=hardcase.radar_id)
    base = limit_volume_grid(
        base,
        max_times=max_times,
        max_azimuth=max_azimuth,
        max_range=max_range,
        azimuth_stride=azimuth_stride,
        range_stride=range_stride,
    )
    volume = (
        apply_stressor(
            base,
            stressor_type=hardcase.stressor_type,
            params=hardcase.stressor_parameters,
        )
        if apply_case_stressor
        else base
    )
    return CaseBundle(
        case_id=hardcase.case_id,
        radar_id=hardcase.radar_id,
        start_time_utc=hardcase.start_time_utc,
        end_time_utc=hardcase.end_time_utc,
        volumes=(_volume_from_aerotrack(volume, volume_id=f"{hardcase.case_id}:sequence"),),
        masks=_truth_masks_from_volume(volume),
        metadata={
            "case": hardcase.as_dict(),
            "_aerotrack_volume": volume,
        },
    )


def case_bundle_to_json(bundle: CaseBundle, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle.as_case_json(), indent=2, sort_keys=True), encoding="utf-8")
    return out
