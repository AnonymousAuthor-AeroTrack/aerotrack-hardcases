# AeroTrack HardCases Prototype v0.1 Artifact Notes

This artifact note documents the repository and hosted artifacts needed to reproduce the paper's prototype gate result. The source repository is `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases`; large generated artifacts are distributed separately as release assets.

## Scope

The artifact supports the paper claim that the HardCases Prototype v0.1 pipeline can:

- load cached NEXRAD-derived RVFM shards,
- score fixed-threshold and naive-smoothing tensor proxy baselines,
- score the selected `raw_rvfm` Layer 1 event target,
- remove cross-split derived background-window cases identified by the leakage audit,
- apply the leakage-clean finite-sample threshold policy,
- reproduce the table/figure artifacts used in the paper.

It does not establish ecological validity, species identification, or a full frozen 72-case benchmark.

## Primary Reproduction Commands

Run source-level validation from the repository root:

```bash
SKIP_LARGE_ARTIFACTS=1 ./reproduce_closeout.sh
```

After extracting the release assets into the repository root, run the full
closeout:

```bash
./reproduce_closeout.sh
```

The full script validates Croissant metadata, runs focused tests, regenerates
paper tables and figures, builds extra diagnostics, and builds the PDF when
`latexmk` is available.

The individual commands are:

```bash
python scripts/rvfm_layer1_closeout.py \
  --config configs/rvfm/layer1_v0_baseline_20260427.json

python scripts/rvfm_baseline_event_scores.py \
  --config configs/rvfm/layer1_v0_baseline_20260427.json \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/baselines

python scripts/rvfm_freeze_manifest.py \
  --config configs/rvfm/layer1_v0_baseline_20260427.json \
  --exclude-cross-split-derived \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean

python scripts/rvfm_clean_event_scores.py \
  --config configs/rvfm/layer1_v0_baseline_20260427.json \
  --manifest-jsonl runs/rvfm/layer1_paper_gap_closeout_20260427/freeze/hardcases_prototype_v0_1_manifest.jsonl \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/leakage_clean_scores

python scripts/rvfm_clean_event_scores.py \
  --config configs/rvfm/layer1_v0_baseline_20260427.json \
  --manifest-jsonl runs/rvfm/layer1_paper_gap_closeout_20260427/freeze/hardcases_prototype_v0_1_manifest.jsonl \
  --patch-scores runs/rvfm/layer1_paper_gap_closeout_20260427/baselines/baseline_patch_scores.csv \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/baselines_leakage_clean

python scripts/rvfm_paper_artifacts.py \
  --config configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json \
  --baseline-dir runs/rvfm/layer1_paper_gap_closeout_20260427/baselines_leakage_clean \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/paper_artifacts_leakage_clean

python scripts/rvfm_extra_paper_diagnostics.py \
  --event-scores runs/rvfm/layer1_paper_gap_closeout_20260427/leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv \
  --baseline-event-scores runs/rvfm/layer1_paper_gap_closeout_20260427/baselines_leakage_clean/baseline_event_scores.csv \
  --level2-event-scores runs/rvfm/layer1_paper_gap_closeout_20260427/level2_baselines_leakage_clean_full_161/level2_event_scores.csv \
  --manifest runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean/hardcases_prototype_v0_1_manifest.csv \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/paper_extra_diagnostics

python scripts/rvfm_boundary_baseline_table.py \
  --boundary-cases runs/rvfm/patch_transfer_event_injection_v3_h0_rebalanced_finite_sample_20260427/event_panels/boundary_cases.csv \
  --event-score-csv runs/rvfm/layer1_paper_gap_closeout_20260427/leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv \
  --event-score-csv runs/rvfm/layer1_paper_gap_closeout_20260427/baselines_leakage_clean/baseline_event_scores.csv \
  --event-score-csv runs/rvfm/layer1_paper_gap_closeout_20260427/level2_baselines_leakage_clean_full_161/level2_event_scores.csv \
  --out-dir paper/artifact/boundary_h0_counts

RUN_INJECTION_MOMENT_ABLATION=1 ./reproduce_closeout.sh

# Equivalent direct command, when the RVFM checkpoint is available:
python scripts/rvfm_injection_moment_ablation.py \
  --config configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json \
  --out-dir runs/rvfm/layer1_paper_gap_closeout_20260427/injection_moment_ablation
```

An optional contextual real-H1 strong-candidate sanity summary can be regenerated
when the legacy v0-lite method outputs are available locally:

```bash
python scripts/rvfm_real_h1_sanity.py \
  --manifest data/aerotrack/manifests/real_h1_sanity_v0_1.csv \
  --output-root /path/to/hardcases_v0_lite_outputs \
  --raw-root /path/to/raw_level2_case_dirs \
  --out-dir paper/artifact/real_h1_sanity \
  --redact-paths
```

The bundled CSV/JSON summary is included for paper context, but this sanity set
is not part of the main HardCases v0.1 Pd/FPR gate.

Build the paper:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error aerotrack_hardcases.tex
```

Run the focused regression tests:

```bash
python -m pytest \
  tests/test_croissant_metadata.py \
  tests/test_rvfm_extra_paper_diagnostics.py \
  tests/test_rvfm_layer1_closeout.py \
  tests/test_rvfm_boundary_scorer_sweep.py \
  tests/test_rvfm_event_panels.py \
  tests/test_rvfm_event_scoring.py \
  tests/test_rvfm_baseline_event_scores.py \
  tests/test_rvfm_paper_artifacts.py \
  tests/test_rvfm_boundary_baseline_table.py \
  tests/test_rvfm_injection_moment_ablation.py \
  tests/test_external_method_dummy.py
```

## Key Artifact Inputs

| Path | Role | Approx. size |
| --- | --- | ---: |
| `configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json` | leakage-clean paper config | small |
| `data/rvfm_patch_truth_event_v3_h0_rebalanced_plus_bg_shortpad_20260427/` | cached prototype shards | 1.4 GB expanded / 916 MB release archive |
| `runs/rvfm/next_scaled_case_pyart_merged_channel_trend_base_no_gate_20260427_095615/` | selected RVFM checkpoint/run | 134 MB |
| `runs/rvfm/patch_transfer_event_injection_v3_h0_rebalanced_plus_bg_shortpad_policy_20260427/` | selected patch/event transfer outputs | run artifact |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/` | paper baseline/artifact closeout | 1.4 GB expanded / 127 MB release archive |

## Key Outputs

| Path | Description |
| --- | --- |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean/manifest_freeze_report.json` | leakage-clean manifest hash and counts |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/audits_leakage_clean/leakage_audit_report.json` | leakage and selection audit |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/leakage_clean_scores/leakage_clean_report.json` | cleaned selected scorer, threshold, boundary/test gate result |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/baselines_leakage_clean/leakage_clean_summary.csv` | leakage-clean tensor-shard fixed-threshold and naive-smoother baseline summary |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/paper_artifacts_leakage_clean/paper_method_comparison.csv` | table used in the paper |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/paper_artifacts_leakage_clean/paper_manifest_counts.csv` | manifest-count table used in the paper |
| `runs/rvfm/layer1_paper_gap_closeout_20260427/paper_extra_diagnostics/` | H0-type breakdown, source-control injection ablation, injection-variant coverage, and explicit real-H1 availability gap for the main leakage-clean manifest |
| `paper/artifact/boundary_h0_counts/boundary_h0_counts_by_method.csv` | boundary-H0 counts for all reported event baselines |
| `paper/artifact/injection_moment_ablation/injection_moment_ablation_summary.csv` | reflectivity-only / reflectivity+velocity / full-current injection sensitivity table |
| `paper/artifact/real_h1_sanity/` | Contextual strong-H1 candidate sanity summaries; not used for main Pd/FPR metrics |
| `paper/figures/*.png` | figures copied into the paper |

## Current Closeout Result

The selected target is:

```text
feature_set: raw_rvfm
event_scorer: large_component_mass_top3
target_fpr: 0.05
threshold_policy: finite_sample_conservative
event_threshold: 4.781751040696631
```

Gate counts:

```text
boundary H0 alerts: 0 / 8
held-out test H0 alerts: 0 / 10
synthetic-injection H1 detections: 6 / 6
```

Tensor-shard proxy baselines using the same event scorer:

```text
fixed_threshold_proxy: 0 / 10 test H0 alerts, 0 / 6 test H1 detections
naive_smoother_alpha065: 0 / 10 test H0 alerts, 0 / 6 test H1 detections
raw feature scorer: 3 / 10 test H0 alerts, 1 / 6 test H1 detections
```

Boundary-H0 alerts by method:

```text
fixed_threshold_proxy: 0 / 8
naive_smoother_alpha065: 0 / 8
level2_fixed_threshold: 0 / 8
level2_naive_smoother_alpha065: 0 / 8
raw feature scorer: 2 / 8
raw_rvfm selected scorer: 0 / 8
```

Direct Level-II moment-domain baselines using the same event scorer:

```text
level2_fixed_threshold: 0 / 10 test H0 alerts, 0 / 6 test H1 detections
level2_naive_smoother_alpha065: 0 / 10 test H0 alerts, 0 / 6 test H1 detections
runtime: 5033.5 seconds
failure_count: 0
```

Injection moment ablation for the selected raw/RVFM scorer:

```text
reflectivity-only injection: 4 / 6 test H1 detections
reflectivity+velocity injection: 6 / 6 test H1 detections
full-current injection: 6 / 6 test H1 detections
```

Fixed-threshold and naive-smoother tensor proxies remain 0 / 6 test H1 detections
under all three injection variants.

The external-method smoke example is documented in `examples/README.md` and
implements the case JSON / `MethodOutput` NPZ contract with an all-zero
probability field.

## Data and License Notes

- Raw weather radar source: public NEXRAD Level-II data.
- Derived artifact: tensorized shards and synthetic-injection prototype cases.
- Code license: MIT.
- Derived benchmark artifacts and documentation license: CC BY 4.0 under `LICENSE-DATA.md`.
- License and attribution boundaries are summarized in `paper/artifact/LICENSES_AND_TERMS.md`.
- Submission package contents are summarized in `paper/artifact/SUBMISSION_PACKAGE.md`.
- Checksums for paper-critical files are listed in `paper/artifact/artifact_checksums.csv`.
- Directory-level size summaries for large local artifacts are listed in `paper/artifact/artifact_directory_summary.csv`.
- A source/paper/config-only archive is available at `paper/artifact/aerotrack_hardcases_source_artifact_v0_1.tar.gz`, with SHA-256 in the adjacent `.sha256` file.

## Hosted Artifact URLs

- Source repository: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases`
- Prototype shards release asset: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases/releases/download/v0.1/aerotrack_hardcases_prototype_shards_v0_1.tar.gz`
- Paper closeout artifacts release asset: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases/releases/download/v0.1/aerotrack_hardcases_closeout_artifacts_v0_1.tar.gz`
- Source-only archive release asset: `https://github.com/AnonymousAuthor-AeroTrack/aerotrack-hardcases/releases/download/v0.1/aerotrack_hardcases_source_artifact_v0_1.tar.gz`

## Release Asset Checksums

```text
123c1654d4f0c3b87fdecece7548ef59f5079067c08d9019b4665bd06975993a  aerotrack_hardcases_closeout_artifacts_v0_1.tar.gz
854ada6054fdca6c4e440d4cf4fc16590ba4cd4ad297d017908f4b3eeb2538bf  aerotrack_hardcases_prototype_shards_v0_1.tar.gz
```

The source-only archive checksum is stored in the adjacent
`aerotrack_hardcases_source_artifact_v0_1.tar.gz.sha256` file.

Large generated artifacts are distributed separately from the git repository as release assets.
