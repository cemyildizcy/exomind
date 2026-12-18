<#
.SYNOPSIS
    Single-command Windows PowerShell 5.1 end-to-end reproduction script for ExoMind (TUBITAK 2209-A).
.DESCRIPTION
    Reproduces dataset preparation, Optuna validation calibration, 5-arm x 3-seed hold-out retrieval
    ablation, RQ3 token budget sensitivity, R2/R3/R4 B-plan benchmarks, frozen local GPU LLM generation,
    conversation-level statistical significance tests, and 300 DPI publication figures.
#>

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Virtual environment not found at $Python. Create .venv and run 'pip install -e .[dev]' first."
}

Write-Host "[1/8] Running unit & leakage test suite..."
& $Python -m pytest tests/
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }

Write-Host "[2/8] Preparing deterministic 20% val / 80% test datasets..."
& $Python scripts/prepare_datasets.py
if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed." }

Write-Host "[3/8] Running BGE-M3 embedding cache & Optuna TPE calibration (20% val split ONLY)..."
& $Python scripts/run_calibration.py
if ($LASTEXITCODE -ne 0) { throw "Calibration failed." }

Write-Host "[4/8] Running 5-Arm x 3-Seed hold-out retrieval ablation (80% test split)..."
& $Python scripts/run_ablation_matrix.py
if ($LASTEXITCODE -ne 0) { throw "Retrieval ablation failed." }

Write-Host "[5/8] Running RQ3 token budget sensitivity & R2/R3 B-plan benchmarks..."
& $Python scripts/run_budget_sensitivity.py
if ($LASTEXITCODE -ne 0) { throw "Budget sensitivity failed." }

Write-Host "[6/8] Running frozen GPU LLM generation & non-circular external CR% evaluation..."
& $Python scripts/run_llm_generation.py
if ($LASTEXITCODE -ne 0) { throw "LLM generation failed." }

Write-Host "[7/8] Running conversation-level Wilcoxon + Holm-Bonferroni + Bootstrap 95% CI tests..."
& $Python scripts/run_statistical_tests.py --require-all
if ($LASTEXITCODE -ne 0) { throw "Statistical tests failed." }

Write-Host "[8/8] Generating 5 publication figures (300 DPI PNG + vector PDF)..."
& $Python scripts/generate_figures.py
if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }

Write-Host "[DONE] Full ExoMind reproduction completed successfully."
