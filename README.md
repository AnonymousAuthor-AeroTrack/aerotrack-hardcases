# AeroTrack HardCases

AeroTrack HardCases is a prototype stress benchmark for biological weather-radar inference. It tests whether radar-video representations and temporal methods can recover weak synthetic-in-real bioscatter while preserving false-positive resistance on hard negative controls.

The repository accompanies the paper:

> AeroTrack HardCases: A Stress Benchmark for Low-SNR Biological Weather-Radar Inference

This release packages HardCases Prototype v0.1 source code, paper materials, artifact documentation, Layer 1/RVFM utilities, baseline scorers, and regression tests. It is intentionally scoped as benchmark metrology, not as a full aerial-biosphere observatory.

## What Is Included

- NEXRAD Level-II ingest and synthetic bioscatter injection utilities.
- Method-agnostic HardCases interfaces for case manifests, method outputs, event scoring, and leaderboard-style aggregation.
- RVFM/Layer 1 prototype modules for radar-video tensorization, feature export, event scoring, and smoke training/evaluation.
- Fixed-threshold, raw-feature, naive-smoothing, direct Level-II, and selected raw/RVFM scorer scripts.
- True injection moment ablation utilities covering reflectivity-only, reflectivity+velocity, and full-current synthetic injections.
- A minimal external-method smoke example proving the case JSON / method output contract.
- Paper source, compiled PDF, figures, artifact notes, source archive checksum, and submission package map.
- Contextual real-H1 strong-candidate sanity summaries, kept separate from the main Pd/FPR benchmark gate.
- Tests for manifest hygiene, event scoring, Layer 1 exports, figures, and paper artifacts.

## Current v0.1 Result

The selected closeout configuration is:

```text
feature_set: raw_rvfm
event_scorer: large_component_mass_top3
target_fpr: 0.05
threshold_policy: finite_sample_conservative
event_threshold: 4.781751040696631
```

On the current leakage-clean prototype gate, it produced:

```text
boundary H0 alerts: 0 / 8
held-out test H0 alerts: 0 / 10
synthetic-injection H1 detections: 6 / 6
```

Direct Level-II moment-domain proxy baselines produced zero detections on the six current synthetic-injection H1 cases. These results validate the benchmark plumbing and Layer 1 event-scoring substrate; they do not establish ecological validity.

A moment-channel ablation is included for the synthetic positives: the selected raw/RVFM scorer detects 4/6 reflectivity-only test injections, 6/6 reflectivity+velocity test injections, and 6/6 full-current test injections, while fixed-threshold and naive-smoother tensor proxies remain 0/6 for all three variants.

The release also includes an auxiliary real-data sanity set of eight pre-existing strong-H1 candidate windows. Those cases are not expert-adjudicated and are not used for the main threshold calibration or Pd/FPR result.

## Non-Claims

This release does not claim:

- species identification,
- a publication-grade frozen 72-case benchmark,
- ecological validity across real migration, insect, weather, and clutter regimes,
- a scaled foundation model trained on millions of radar volumes,
- replacement of bioRad, BirdCast, MistNet, MRMS, or related radar-aeroecology workflows.

## Repository Layout

```text
configs/rvfm/                 Layer 1 and closeout configs
paper/                        paper source, figures, artifact notes, source archive checksum
scripts/rvfm_*.py             RVFM/HardCases closeout, scoring, figures, reports
scripts/run_level2_baseline_full_161.sh
src/aerotrack/                radar ingest, injection, RVFM, and support code
src/aerotrack_hardcases/      method-agnostic benchmark interfaces
tests/                        regression tests for the prototype release
```

Large generated artifacts are distributed separately as release assets. See [paper/artifact/SUBMISSION_PACKAGE.md](paper/artifact/SUBMISSION_PACKAGE.md) for the release-asset map and artifact layout.

## Setup

For a lightweight Python environment:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,rvfm]"
pip install -r requirements-dev.txt
```

For radar file ingest experiments, install the optional radar dependencies:

```bash
pip install -e ".[radar,dev,rvfm]"
```

An environment file is also provided:

```bash
conda env create -f environment.yml
conda activate aerotrack-env
```

## Source-Level Checks

Run the focused regression suite:

```bash
PYTHONPATH=src python -m pytest \
  tests/test_croissant_metadata.py \
  tests/test_rvfm_extra_paper_diagnostics.py \
  tests/test_rvfm_layer1_closeout.py \
  tests/test_rvfm_boundary_scorer_sweep.py \
  tests/test_rvfm_event_panels.py \
  tests/test_rvfm_event_scoring.py \
  tests/test_rvfm_baseline_event_scores.py \
  tests/test_rvfm_paper_artifacts.py \
  tests/test_rvfm_real_h1_sanity.py \
  tests/test_rvfm_boundary_baseline_table.py \
  tests/test_rvfm_injection_moment_ablation.py \
  tests/test_external_method_dummy.py
```

Run source-level artifact validation:

```bash
SKIP_LARGE_ARTIFACTS=1 ./reproduce_closeout.sh
```

After extracting the release assets into the repository root, run the full
closeout entry point:

```bash
./reproduce_closeout.sh
```

Build the paper:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error aerotrack_hardcases.tex
```

Run the external-method smoke example:

```bash
PYTHONPATH=src python -m aerotrack_hardcases.cli run-external \
  --manifest runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean/hardcases_prototype_v0_1_manifest.jsonl \
  --method-name external_dummy \
  --output-dir runs/external_dummy \
  --command "python examples/external_method_dummy.py --case-json {case_json} --output {output}" \
  --max-cases 1 \
  --max-files 1 \
  --max-times 2 \
  --max-azimuth 16 \
  --max-range 16
```

## Reproduction Notes

This git repository does not include local radar shards, model checkpoints, or generated run outputs. The paper-critical artifact map is documented in:

- [paper/artifact/README.md](paper/artifact/README.md)
- [paper/artifact/SUBMISSION_PACKAGE.md](paper/artifact/SUBMISSION_PACKAGE.md)
- [paper/artifact/artifact_checksums.csv](paper/artifact/artifact_checksums.csv)
- [paper/artifact/LICENSES_AND_TERMS.md](paper/artifact/LICENSES_AND_TERMS.md)
- [paper/artifact/croissant_hardcases_prototype_v0_1.json](paper/artifact/croissant_hardcases_prototype_v0_1.json)

The source/paper/config archive checksum is recorded in [paper/artifact/aerotrack_hardcases_source_artifact_v0_1.tar.gz.sha256](paper/artifact/aerotrack_hardcases_source_artifact_v0_1.tar.gz.sha256).

## License

Code is released under the MIT License. Derived benchmark artifacts, metadata,
figures, manifests, and documentation are released under CC BY 4.0 as described
in [LICENSE-DATA.md](LICENSE-DATA.md). NEXRAD-derived artifacts must preserve
upstream NOAA/NEXRAD attribution and are not official NOAA products.
