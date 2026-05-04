"""Method-agnostic stress benchmark utilities for radar aeroecology."""

from .io import case_bundle_to_json, load_case_bundle
from .downloads import attach_downloaded_paths, plan_case_downloads
from .manifest import HardCase, load_manifest, manifest_summary, validate_manifest, write_manifest_csv, write_manifest_jsonl
from .methods import (
    AeroTrackCurrentMethod,
    FixedThresholdMethod,
    NaiveSmootherMethod,
    OracleMethod,
    ScanLocalMethod,
    run_named_method,
)
from .schemas import CaseBundle, MethodOutput, PredictedEvent, RadarVolume, WeatherContext, WindContext
from .scoring import aggregate_leaderboard, calibrate_thresholds, score_outputs
from .splits import freeze_splits, split_report

__all__ = [
    "AeroTrackCurrentMethod",
    "CaseBundle",
    "FixedThresholdMethod",
    "freeze_splits",
    "HardCase",
    "MethodOutput",
    "NaiveSmootherMethod",
    "OracleMethod",
    "PredictedEvent",
    "RadarVolume",
    "ScanLocalMethod",
    "WeatherContext",
    "WindContext",
    "aggregate_leaderboard",
    "attach_downloaded_paths",
    "calibrate_thresholds",
    "case_bundle_to_json",
    "load_case_bundle",
    "load_manifest",
    "manifest_summary",
    "plan_case_downloads",
    "run_named_method",
    "score_outputs",
    "split_report",
    "validate_manifest",
    "write_manifest_csv",
    "write_manifest_jsonl",
]
