#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON:-python}"
RUN_ROOT="${AEROTRACK_RUN_ROOT:-runs/rvfm/layer1_paper_gap_closeout_20260427}"
CONFIG="${AEROTRACK_CLOSEOUT_CONFIG:-configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json}"
BASELINE_DIR="${AEROTRACK_BASELINE_DIR:-$RUN_ROOT/baselines_leakage_clean}"
PAPER_OUT="${AEROTRACK_PAPER_OUT:-$RUN_ROOT/paper_artifacts_leakage_clean}"
EXTRA_OUT="${AEROTRACK_EXTRA_OUT:-$RUN_ROOT/paper_extra_diagnostics}"
BOUNDARY_OUT="${AEROTRACK_BOUNDARY_OUT:-paper/artifact/boundary_h0_counts}"
INJECTION_ABLATION_OUT="${AEROTRACK_INJECTION_ABLATION_OUT:-$RUN_ROOT/injection_moment_ablation}"

echo "== AeroTrack HardCases v0.1 reproduction entry point =="
echo "repo: $ROOT"
echo "python: $($PYTHON_BIN -c 'import sys; print(sys.executable)')"

echo "== Validate metadata =="
"$PYTHON_BIN" scripts/validate_croissant_metadata.py \
  --metadata paper/artifact/croissant_hardcases_prototype_v0_1.json

echo "== Run focused source tests =="
"$PYTHON_BIN" -m pytest \
  tests/test_croissant_metadata.py \
  tests/test_rvfm_extra_paper_diagnostics.py \
  tests/test_rvfm_layer1_closeout.py \
  tests/test_rvfm_boundary_scorer_sweep.py \
  tests/test_rvfm_event_scoring.py \
  tests/test_rvfm_baseline_event_scores.py \
  tests/test_rvfm_paper_artifacts.py \
  tests/test_rvfm_real_h1_sanity.py \
  tests/test_rvfm_boundary_baseline_table.py \
  tests/test_rvfm_injection_moment_ablation.py \
  tests/test_external_method_dummy.py

if [[ "${SKIP_LARGE_ARTIFACTS:-0}" == "1" ]]; then
  echo "SKIP_LARGE_ARTIFACTS=1 set; source-level validation complete."
  exit 0
fi

required_paths=(
  "$RUN_ROOT/leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv"
  "$RUN_ROOT/baselines_leakage_clean/baseline_event_scores.csv"
  "$RUN_ROOT/level2_baselines_leakage_clean_full_161/level2_event_scores.csv"
  "$RUN_ROOT/freeze_leakage_clean/hardcases_prototype_v0_1_manifest.csv"
)

missing=()
for path in "${required_paths[@]}"; do
  if [[ ! -e "$path" ]]; then
    missing+=("$path")
  fi
done

if (( ${#missing[@]} > 0 )); then
  echo "Missing large/generated artifacts needed for full closeout reproduction:" >&2
  printf '  - %s\n' "${missing[@]}" >&2
  echo "Extract the release assets into the repository root, or run with SKIP_LARGE_ARTIFACTS=1 for source-only validation." >&2
  exit 2
fi

CONFIG_BOUNDARY_CASES="$(CONFIG="$CONFIG" "$PYTHON_BIN" - <<'PY'
import os
import json
from pathlib import Path
config = json.loads(Path(os.environ["CONFIG"]).read_text(encoding="utf-8"))
print(config.get("boundary_cases", ""))
PY
)"
if [[ -n "$CONFIG_BOUNDARY_CASES" && ! -e "$CONFIG_BOUNDARY_CASES" && -e "$RUN_ROOT/review_packet_source/event_panels/boundary_cases.csv" ]]; then
  echo "== Restore configured boundary-case path from closeout artifact copy =="
  mkdir -p "$(dirname "$CONFIG_BOUNDARY_CASES")"
  cp -a "$RUN_ROOT/review_packet_source/event_panels/." "$(dirname "$CONFIG_BOUNDARY_CASES")/"
fi

echo "== Rebuild paper artifact tables and figures =="
"$PYTHON_BIN" scripts/rvfm_paper_artifacts.py \
  --config "$CONFIG" \
  --baseline-dir "$BASELINE_DIR" \
  --out-dir "$PAPER_OUT"

echo "== Build extra diagnostics =="
"$PYTHON_BIN" scripts/rvfm_extra_paper_diagnostics.py \
  --event-scores "$RUN_ROOT/leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv" \
  --baseline-event-scores "$RUN_ROOT/baselines_leakage_clean/baseline_event_scores.csv" \
  --level2-event-scores "$RUN_ROOT/level2_baselines_leakage_clean_full_161/level2_event_scores.csv" \
  --manifest "$RUN_ROOT/freeze_leakage_clean/hardcases_prototype_v0_1_manifest.csv" \
  --out-dir "$EXTRA_OUT"

BOUNDARY_CASES="${AEROTRACK_BOUNDARY_CASES:-runs/rvfm/patch_transfer_event_injection_v3_h0_rebalanced_finite_sample_20260427/event_panels/boundary_cases.csv}"
if [[ ! -e "$BOUNDARY_CASES" && -e "$RUN_ROOT/review_packet_source/event_panels/boundary_cases.csv" ]]; then
  BOUNDARY_CASES="$RUN_ROOT/review_packet_source/event_panels/boundary_cases.csv"
fi

if [[ -e "$BOUNDARY_CASES" ]]; then
  echo "== Build boundary-H0 counts by method =="
  "$PYTHON_BIN" scripts/rvfm_boundary_baseline_table.py \
    --boundary-cases "$BOUNDARY_CASES" \
    --event-score-csv "$RUN_ROOT/leakage_clean_scores/patch_transfer_event_scores_leakage_clean.csv" \
    --event-score-csv "$RUN_ROOT/baselines_leakage_clean/baseline_event_scores.csv" \
    --event-score-csv "$RUN_ROOT/level2_baselines_leakage_clean_full_161/level2_event_scores.csv" \
    --out-dir "$BOUNDARY_OUT"
else
  echo "Boundary cases CSV not found; using bundled boundary-H0 counts table."
fi

if [[ "${RUN_INJECTION_MOMENT_ABLATION:-0}" == "1" ]]; then
  echo "== Build optional injection moment ablation =="
  "$PYTHON_BIN" scripts/rvfm_injection_moment_ablation.py \
    --config "$CONFIG" \
    --out-dir "$INJECTION_ABLATION_OUT"
else
  echo "RUN_INJECTION_MOMENT_ABLATION=1 not set; using bundled injection moment ablation summary."
fi

if [[ -n "${AEROTRACK_REAL_H1_OUTPUT_ROOT:-}" && -d "${AEROTRACK_REAL_H1_OUTPUT_ROOT}" ]]; then
  echo "== Build optional real-H1 strong-candidate sanity summary =="
  real_h1_args=(
    scripts/rvfm_real_h1_sanity.py
    --manifest data/aerotrack/manifests/real_h1_sanity_v0_1.csv
    --output-root "$AEROTRACK_REAL_H1_OUTPUT_ROOT"
    --out-dir "${AEROTRACK_REAL_H1_OUT:-paper/artifact/real_h1_sanity}"
    --redact-paths
  )
  if [[ -n "${AEROTRACK_REAL_H1_RAW_ROOT:-}" ]]; then
    real_h1_args+=(--raw-root "$AEROTRACK_REAL_H1_RAW_ROOT")
  fi
  "$PYTHON_BIN" "${real_h1_args[@]}"
else
  echo "AEROTRACK_REAL_H1_OUTPUT_ROOT not set; using bundled real-H1 sanity summary tables."
fi

if command -v latexmk >/dev/null 2>&1; then
  echo "== Build paper PDF =="
  (cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error aerotrack_hardcases.tex)
else
  echo "latexmk not found; skipping PDF build."
fi

echo "Reproduction complete."
