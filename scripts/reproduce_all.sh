#!/usr/bin/env bash
# Single-command Linux/macOS end-to-end reproduction script for ExoMind (TUBITAK 2209-A).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PROJECT_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi

echo "[1/8] Running unit & leakage test suite..."
"${PYTHON}" -m pytest tests/

echo "[2/8] Preparing deterministic 20% val / 80% test datasets..."
"${PYTHON}" scripts/prepare_datasets.py

echo "[3/8] Running BGE-M3 embedding cache & Optuna TPE calibration (20% val split ONLY)..."
"${PYTHON}" scripts/run_calibration.py

echo "[4/8] Running 5-Arm x 3-Seed hold-out retrieval ablation (80% test split)..."
"${PYTHON}" scripts/run_ablation_matrix.py

echo "[5/8] Running RQ3 token budget sensitivity & R2/R3 B-plan benchmarks..."
"${PYTHON}" scripts/run_budget_sensitivity.py

echo "[6/8] Running frozen GPU LLM generation & non-circular external CR% evaluation..."
"${PYTHON}" scripts/run_llm_generation.py

echo "[7/8] Running conversation-level Wilcoxon + Holm-Bonferroni + Bootstrap 95% CI tests..."
"${PYTHON}" scripts/run_statistical_tests.py --require-all

echo "[8/8] Generating 5 publication figures (300 DPI PNG + vector PDF)..."
"${PYTHON}" scripts/generate_figures.py

echo "[DONE] Full ExoMind reproduction completed successfully."
