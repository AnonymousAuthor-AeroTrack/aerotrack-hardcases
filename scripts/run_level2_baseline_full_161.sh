#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

OUT_DIR="runs/rvfm/layer1_paper_gap_closeout_20260427/level2_baselines_leakage_clean_full_161"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

{
  date -Is
  .venv/bin/python scripts/rvfm_level2_event_baselines.py \
    --config configs/rvfm/layer1_v0_baseline_leakage_clean_20260428.json \
    --manifest-jsonl runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean/hardcases_prototype_v0_1_manifest.jsonl \
    --out-dir "${OUT_DIR}" \
    --target-fprs 0.01,0.05,0.10 \
    --volume-cache-size 2
  date -Is
} > "${LOG_DIR}/run.log" 2>&1
