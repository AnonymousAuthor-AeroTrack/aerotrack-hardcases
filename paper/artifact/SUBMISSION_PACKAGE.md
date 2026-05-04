# Submission Package Map

This file lists the repository components needed for AeroTrack HardCases Prototype v0.1. It separates files bundled directly in git from large generated artifacts distributed as release assets.

## Paper Files

- `paper/aerotrack_hardcases.tex`
- `paper/aerotrack_hardcases.pdf`
- `paper/references.bib`
- `paper/neurips_2026.sty`
- `paper/checklist_hardcases.tex`
- `paper/figures/*.png`

## Artifact Documentation

- `paper/artifact/README.md`
- `paper/artifact/LICENSES_AND_TERMS.md`
- `paper/artifact/SUBMISSION_PACKAGE.md`
- `paper/artifact/croissant_hardcases_prototype_v0_1.json`
- `paper/artifact/artifact_checksums.csv`
- `paper/artifact/boundary_h0_counts/*.csv`
- `paper/artifact/injection_moment_ablation/*.csv`
- `paper/artifact/real_h1_sanity/*.csv`
- `paper/artifact/real_h1_sanity/*.json`

## Required Configs

- `configs/rvfm/layer1_v0_baseline_20260427.json`
- `configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json`
- `configs/rvfm/rvfm_next_channel_trend_base_no_gate_v0.json`

## Required Source Modules

- `src/aerotrack/ingest.py`
- `src/aerotrack/injection.py`
- `src/aerotrack/schemas.py`
- `src/aerotrack/models/rvfm/*.py`

## Required Scripts

- `scripts/rvfm_layer1_closeout.py`
- `scripts/rvfm_baseline_event_scores.py`
- `scripts/rvfm_boundary_baseline_table.py`
- `scripts/rvfm_clean_event_scores.py`
- `scripts/rvfm_compute_report.py`
- `scripts/rvfm_event_panels.py`
- `scripts/rvfm_extra_paper_diagnostics.py`
- `scripts/rvfm_freeze_manifest.py`
- `scripts/rvfm_injection_moment_ablation.py`
- `scripts/rvfm_leakage_audit.py`
- `scripts/rvfm_level2_event_baselines.py`
- `scripts/rvfm_paper_artifacts.py`
- `scripts/rvfm_real_h1_sanity.py`
- `scripts/rvfm_scorer_ablation_report.py`
- `scripts/validate_croissant_metadata.py`
- `scripts/run_level2_baseline_full_161.sh`
- `examples/external_method_dummy.py`
- `examples/README.md`

## Required Generated Results

- `runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/audits_leakage_clean/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/leakage_clean_scores/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/baselines_leakage_clean/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/level2_baselines_leakage_clean_full_161/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/paper_artifacts_leakage_clean/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/paper_extra_diagnostics/`
- `paper/artifact/boundary_h0_counts/`
- `paper/artifact/injection_moment_ablation/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/compute/`
- `runs/rvfm/layer1_paper_gap_closeout_20260427/scorer_ablation_leakage_clean/`
- `paper/artifact/real_h1_sanity/`

## Large Artifact Directories

These generated directories are distributed as release-asset archives rather than committed directly to git:

- `data/rvfm_patch_truth_event_v3_h0_rebalanced_plus_bg_shortpad_20260427/` around 1.4 GB
- `runs/rvfm/next_scaled_case_pyart_merged_channel_trend_base_no_gate_20260427_095615/` around 134 MB
- `runs/rvfm/layer1_paper_gap_closeout_20260427/` paper closeout artifacts plus direct Level-II outputs

## Public Repository And Release Assets

- Source repository: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases`
- Prototype shards release asset: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases/releases/download/v0.1/aerotrack_hardcases_prototype_shards_v0_1.tar.gz`
- Paper closeout artifacts release asset: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases/releases/download/v0.1/aerotrack_hardcases_closeout_artifacts_v0_1.tar.gz`
- Source-only archive release asset: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases/releases/download/v0.1/aerotrack_hardcases_source_artifact_v0_1.tar.gz`
- Preserve checksums for hosted large archives with the release assets.
