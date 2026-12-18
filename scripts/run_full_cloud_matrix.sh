#!/usr/bin/env bash
# Single-command Cloud GPU (A100/H100/RTX 4090) reproduction script for Risk R1:
# Scales to the full 75K-generation matrix (5 Arms x 3 Seeds x 2 Frozen LLMs x Full Hold-Out Split)
# and L_raw >= 16K long-context stress test using vLLM / llama.cpp CUDA acceleration.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PROJECT_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EXOMIND_FULL_CLOUD_MATRIX=1
export EXOMIND_SEEDS="${EXOMIND_SEEDS:-42,100,2026}"
export EXOMIND_MODELS="${EXOMIND_MODELS:-llama3:8b,qwen2.5:7b}"
export EXOMIND_BUDGETS="${EXOMIND_BUDGETS:-500,1000,1500,2000}"
export EXOMIND_MIN_LRAW_STRESS="${EXOMIND_MIN_LRAW_STRESS:-16384}"

echo "=================================================================="
echo " ExoMind Full Cloud GPU Matrix (Risk R1 Full-Scale Protocol)"
echo " GPU: ${CUDA_VISIBLE_DEVICES} | Seeds: ${EXOMIND_SEEDS}"
echo " Models: ${EXOMIND_MODELS} | Budgets: ${EXOMIND_BUDGETS}"
echo " Long-context stress floor: L_raw >= ${EXOMIND_MIN_LRAW_STRESS} tokens"
echo "=================================================================="

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

echo "[1/7] Verifying test suite & zero-leakage guarantees..."
"${PYTHON}" -m pytest tests/

echo "[2/7] Preparing datasets (MSC + LoCoMo + TR-Rules, 20% val / 80% test)..."
"${PYTHON}" scripts/prepare_datasets.py

echo "[3/7] Caching BGE-M3 FP16 embeddings & running Optuna TPE (50 trials, val split ONLY)..."
"${PYTHON}" scripts/run_calibration.py

echo "[4/7] Running full 5-Arm x 3-Seed retrieval ablation & RQ3 budget sensitivity..."
"${PYTHON}" scripts/run_ablation_matrix.py
"${PYTHON}" scripts/run_budget_sensitivity.py

echo "[5/7] Running full-scale GPU LLM generation matrix (all hold-out queries x 5 arms x 3 seeds x 2 LLMs)..."
"${PYTHON}" scripts/run_llm_generation.py --full-matrix

echo "[6/7] Running conversation-level Wilcoxon + Holm-Bonferroni + 1000x Bootstrap 95% CI..."
"${PYTHON}" scripts/run_statistical_tests.py --require-all --n-boot 1000 --seed 42

echo "[7/7] Regenerating 300 DPI PNG + vector PDF figures..."
"${PYTHON}" scripts/generate_figures.py

echo "[DONE] Full Cloud GPU Matrix completed. Tables: results/tables/ | Figures: figures/"
