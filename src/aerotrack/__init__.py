"""AeroTrack utilities for radar aeroecology stress benchmarking."""

from .baseline import fixed_threshold_bioscatter, naive_temporal_smoother
from .assets import (
    DownloadAsset,
    S3ObjectInfo,
    build_download_plan,
    fetch_download_plan,
    load_download_plan,
    parse_s3_objects,
    write_download_plan,
    write_fetch_results,
)
from .benchmark import (
    aggregate_method_metrics,
    calibrate_thresholds_from_train_h0,
    evaluate_curated_benchmark,
    evaluate_case_scores,
    score_curated_cases,
)
from .calibration import (
    brier_score,
    detection_metrics_at_threshold,
    reliability_bins,
    threshold_at_false_event_rate,
)
from .curation import (
    LABEL_POLICIES,
    case_assessment_csv_rows,
    control_case_row,
    curation_summary,
    curation_summary_csv_rows,
    curated_case_from_assessment,
    label_from_assessment,
    split_rows,
    validate_curated_cases,
)
from .diagnostics import assess_case_diagnostics, build_case_diagnostics, distribution_summary
from .ingest import build_synthetic_volume, load_cases_manifest, load_config, read_moment_sequence, read_moment_volume
from .fetch import materialize_case_sources, parse_s3_list_objects, select_keys_for_window
from .injection import evaluate_injection_methods, inject_bioscatter_event, inject_bioscatter_path
from .mixture import bird_insect_mixture
from .pipeline import run_case
from .schemas import (
    AeroTrackCase,
    AeroTrackConfig,
    AeroTrackResult,
    BioPosterior,
    DecisionFlag,
    EventTrack,
    RadarMomentVolume,
    ReliabilityMetrics,
)
from .stress_benchmark import (
    aggregate_stress_method_metrics,
    calibrate_stress_thresholds,
    evaluate_stress_benchmark,
    evaluate_stress_case_scores,
    materialize_stressed_volumes,
    write_stress_benchmark_artifacts,
)
from .stress_manifest import (
    StressBenchmarkCase,
    build_stress_cases_from_materialized,
    load_stress_cases,
    stress_manifest_summary,
    validate_stress_cases,
    write_stress_cases,
)
from .stressors import apply_stressor, proxy_truth_mask
from .temporal import bioscatter_tbd_tracks
from .validation import (
    calibrate_thresholds_from_background,
    limit_volume_grid,
    method_probability_maps,
    metrics_for_scores,
    run_injection_amplitude_sweep,
)

__all__ = [
    "AeroTrackCase",
    "AeroTrackConfig",
    "AeroTrackResult",
    "BioPosterior",
    "DecisionFlag",
    "DownloadAsset",
    "EventTrack",
    "LABEL_POLICIES",
    "RadarMomentVolume",
    "ReliabilityMetrics",
    "S3ObjectInfo",
    "StressBenchmarkCase",
    "aggregate_stress_method_metrics",
    "apply_stressor",
    "bird_insect_mixture",
    "bioscatter_tbd_tracks",
    "brier_score",
    "aggregate_method_metrics",
    "build_download_plan",
    "build_stress_cases_from_materialized",
    "build_synthetic_volume",
    "build_case_diagnostics",
    "case_assessment_csv_rows",
    "assess_case_diagnostics",
    "calibrate_thresholds_from_background",
    "calibrate_thresholds_from_train_h0",
    "calibrate_stress_thresholds",
    "control_case_row",
    "curation_summary",
    "curation_summary_csv_rows",
    "curated_case_from_assessment",
    "detection_metrics_at_threshold",
    "distribution_summary",
    "fixed_threshold_bioscatter",
    "evaluate_injection_methods",
    "evaluate_case_scores",
    "evaluate_curated_benchmark",
    "evaluate_stress_benchmark",
    "evaluate_stress_case_scores",
    "fetch_download_plan",
    "label_from_assessment",
    "load_cases_manifest",
    "load_config",
    "load_download_plan",
    "load_stress_cases",
    "limit_volume_grid",
    "materialize_case_sources",
    "materialize_stressed_volumes",
    "method_probability_maps",
    "metrics_for_scores",
    "naive_temporal_smoother",
    "parse_s3_list_objects",
    "parse_s3_objects",
    "proxy_truth_mask",
    "read_moment_sequence",
    "read_moment_volume",
    "reliability_bins",
    "run_case",
    "run_injection_amplitude_sweep",
    "select_keys_for_window",
    "score_curated_cases",
    "split_rows",
    "stress_manifest_summary",
    "inject_bioscatter_event",
    "inject_bioscatter_path",
    "threshold_at_false_event_rate",
    "validate_curated_cases",
    "validate_stress_cases",
    "write_download_plan",
    "write_fetch_results",
    "write_stress_benchmark_artifacts",
    "write_stress_cases",
]
