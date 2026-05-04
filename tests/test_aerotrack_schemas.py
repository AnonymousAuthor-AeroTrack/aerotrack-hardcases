from __future__ import annotations

import numpy as np
import pytest

from src.aerotrack import AeroTrackCase, AeroTrackConfig, RadarMomentVolume, build_synthetic_volume


def test_case_and_config_serialization_are_stable() -> None:
    case = AeroTrackCase.from_mapping(
        {
            "case_id": "c1",
            "site_id": "KXXX",
            "source_uris": ["s3://example"],
            "local_paths": ["local.npz"],
        }
    )
    cfg = AeroTrackConfig.from_mapping({"bio_threshold": 0.6, "tbd": {"r_max_bins": 3}})

    assert case.as_dict()["case_id"] == "c1"
    assert cfg.as_dict()["bio_threshold"] == 0.6
    assert cfg.stable_hash() == AeroTrackConfig.from_mapping(cfg.as_dict()).stable_hash()


def test_radar_moment_volume_validates_shapes() -> None:
    vol = build_synthetic_volume(T=4, A=5, R=6)
    assert vol.shape == (4, 5, 6)
    assert "reflectivity" in vol.field_names
    assert vol.field(("missing",), default=2.0).shape == (4, 5, 6)

    with pytest.raises(ValueError, match="shape"):
        RadarMomentVolume(
            time_utc=("t0",),
            site_id="BAD",
            fields={"reflectivity": np.zeros((1, 2, 3)), "radial_velocity": np.zeros((1, 2, 4))},
            range_m=np.arange(3),
            azimuth_deg=np.arange(2),
            elevation_deg=np.zeros((2,)),
        )
