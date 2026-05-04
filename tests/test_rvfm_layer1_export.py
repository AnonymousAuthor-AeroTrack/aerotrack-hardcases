from __future__ import annotations

from pathlib import Path

from src.aerotrack.ingest import build_synthetic_volume
from src.aerotrack.models.rvfm import RVFMTensorConfig, extract_layer1_feature_bundle, save_npz_shard, tensorize_volume
from src.aerotrack.models.rvfm.train import load_train_config


def test_extract_layer1_feature_bundle_exports_raw_features_and_metadata(tmp_path: Path) -> None:
    volume = build_synthetic_volume(T=2, A=16, R=16, seed=601)
    clip = tensorize_volume(
        volume,
        RVFMTensorConfig(target_time=2, target_azimuth=16, target_range=16),
        metadata={
            "case_id": "export_case",
            "case_class": "H0_CLEAR",
            "radar_id": "KTLX",
            "split": "train",
        },
    )
    save_npz_shard(clip, tmp_path / "export_case" / "clip_000000.npz")

    bundle = extract_layer1_feature_bundle(
        shard_root=tmp_path,
        config=load_train_config("configs/rvfm/rvfm_smoke_tiny.json"),
        splits=("train",),
    )

    assert bundle.raw.shape == (1, 90)
    assert bundle.rvfm is None
    assert bundle.case_ids == ("export_case",)
    assert len(bundle.raw_feature_names) == 90
    assert bundle.metadata[0]["radar_id"] == "KTLX"
