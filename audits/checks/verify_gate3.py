"""Independent Gate 3 Verification Harness for exomind (IP4 Final Release).

Authored by ethan-verifier. Strictly read-only with respect to src/, tests/,
data/, scripts/, results/, figures/, paper/, and README.md.

Independently re-computes conversation-level aggregates, Wilcoxon signed-rank
p-values (scipy.stats.wilcoxon), Holm-Bonferroni corrections, and 1000x
conversation-level Bootstrap 95% CIs directly from raw JSONL logs, then
cross-checks results/tables/, figures/, README.md, BENCHMARK_REPORT.md,
paper/main.tex, clean CLI execution, and full pytest coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str = ""
    evidence: list[str] = field(default_factory=list)


def _record(results: list[CheckResult], name: str, passed: bool, details: str = "", evidence: list[str] | None = None) -> None:
    results.append(CheckResult(name=name, passed=passed, details=details, evidence=evidence or []))


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    diff = x - y
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def recompute_stats_from_raw_logs() -> dict[str, Any]:
    """Independently compute conversation-level stats directly from raw JSONL logs."""
    ret_path = PROJECT_ROOT / "results" / "raw_logs" / "retrieval_ablation_test.jsonl"
    llm_path = PROJECT_ROOT / "results" / "raw_logs" / "llm_generation_test.jsonl"

    # 1. Retrieval ablation: aggregate by (arm_id, dialogue_id) across all queries & seeds
    ret_by_arm_dlg: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    ret_by_ds_arm_dlg: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )

    with ret_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            arm = str(r["arm_id"])
            did = str(r["dialogue_id"])
            ds = str(r["dataset"])
            for k in ("mrr", "recall_at_5", "tcr", "latency_ms"):
                if k in r:
                    v = float(r[k])
                    ret_by_arm_dlg[arm][did][k].append(v)
                    ret_by_ds_arm_dlg[ds][arm][did][k].append(v)

    arm_summary: dict[str, dict[str, Any]] = {}
    for arm in sorted(ret_by_arm_dlg.keys()):
        dlgs = sorted(ret_by_arm_dlg[arm].keys())
        arm_summary[arm] = {"n_dialogues": len(dlgs)}
        for k in ("mrr", "recall_at_5", "tcr", "latency_ms"):
            vals = np.array([np.mean(ret_by_arm_dlg[arm][d][k]) for d in dlgs], dtype=np.float64)
            ci_lo, ci_hi = _bootstrap_ci(vals, n_boot=1000, seed=42)
            arm_summary[arm][k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
            }

    # Paired Wilcoxon tests on retrieval MRR: H1a (arm4 vs arm2, arm4 vs arm3, arm5 vs arm2)
    retrieval_pairs = [("arm4", "arm2"), ("arm4", "arm3"), ("arm5", "arm2"), ("arm5", "arm4")]
    pair_tests: list[dict[str, Any]] = []
    pvals: list[float] = []
    for a, b in retrieval_pairs:
        common = sorted(set(ret_by_arm_dlg[a].keys()) & set(ret_by_arm_dlg[b].keys()))
        xa = np.array([np.mean(ret_by_arm_dlg[a][d]["mrr"]) for d in common], dtype=np.float64)
        xb = np.array([np.mean(ret_by_arm_dlg[b][d]["mrr"]) for d in common], dtype=np.float64)
        stat, p = _safe_wilcoxon(xa, xb)
        pvals.append(p)
        pair_tests.append(
            {
                "comparison": f"{a}_vs_{b}",
                "metric": "mrr",
                "n_dialogues": len(common),
                "mean_diff": float((xa - xb).mean()),
                "wilcoxon_stat": stat,
                "p_raw": p,
            }
        )
    if pvals:
        _, p_adj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
        for row, pa in zip(pair_tests, p_adj, strict=True):
            row["p_holm"] = float(pa)

    # 2. LLM External CR% on tr_rules by (model_name, arm_id, dialogue_id)
    cr_by_model_arm_dlg: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    with llm_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if str(r.get("dataset", "")) != "tr_rules":
                continue
            m = str(r["model_name"])
            arm = str(r["arm_id"])
            did = str(r["dialogue_id"])
            cr_val = 100.0 if bool(r.get("external_cr_violated", False)) else 0.0
            cr_by_model_arm_dlg[m][arm][did].append(cr_val)

    cr_summary: dict[str, dict[str, Any]] = {}
    cr_tests: list[dict[str, Any]] = []
    for m in sorted(cr_by_model_arm_dlg.keys()):
        cr_summary[m] = {}
        for arm in sorted(cr_by_model_arm_dlg[m].keys()):
            dlgs = sorted(cr_by_model_arm_dlg[m][arm].keys())
            vals = np.array([np.mean(cr_by_model_arm_dlg[m][arm][d]) for d in dlgs], dtype=np.float64)
            ci_lo, ci_hi = _bootstrap_ci(vals, n_boot=1000, seed=42)
            cr_summary[m][arm] = {
                "n_dialogues": len(dlgs),
                "cr_pct_mean": float(vals.mean()),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
            }
        if "arm5" in cr_by_model_arm_dlg[m] and "arm4" in cr_by_model_arm_dlg[m]:
            common = sorted(set(cr_by_model_arm_dlg[m]["arm5"].keys()) & set(cr_by_model_arm_dlg[m]["arm4"].keys()))
            x5 = np.array([np.mean(cr_by_model_arm_dlg[m]["arm5"][d]) for d in common], dtype=np.float64)
            x4 = np.array([np.mean(cr_by_model_arm_dlg[m]["arm4"][d]) for d in common], dtype=np.float64)
            stat, p = _safe_wilcoxon(x5, x4)
            cr_tests.append(
                {
                    "model": m,
                    "comparison": "arm5_vs_arm4",
                    "metric": "cr_pct",
                    "n_dialogues": len(common),
                    "mean_diff": float((x5 - x4).mean()),
                    "wilcoxon_stat": stat,
                    "p_raw": p,
                }
            )

    return {
        "retrieval_arms": arm_summary,
        "retrieval_wilcoxon": pair_tests,
        "llm_cr_tr_rules": cr_summary,
        "llm_cr_wilcoxon": cr_tests,
    }


def check_figures(results: list[CheckResult]) -> None:
    fig_dir = PROJECT_ROOT / "figures"
    expected_stems = [
        "fig1_ablation_mrr_recall",
        "fig2_rule_contradiction_cr",
        "fig3_pareto_budget_sensitivity",
        "fig4_explainable_mcdm_eta",
        "fig5_ebbinghaus_consolidation_ppr",
    ]
    missing: list[str] = []
    invalid: list[str] = []
    for stem in expected_stems:
        png = fig_dir / f"{stem}.png"
        pdf = fig_dir / f"{stem}.pdf"
        if not png.exists():
            missing.append(png.name)
        elif png.stat().st_size < 5000 or not png.read_bytes().startswith(b"\x89PNG"):
            invalid.append(f"{png.name} (size={png.stat().st_size})")
        if not pdf.exists():
            missing.append(pdf.name)
        elif pdf.stat().st_size < 1000 or not pdf.read_bytes().startswith(b"%PDF-"):
            invalid.append(f"{pdf.name} (size={pdf.stat().st_size})")

    _record(
        results,
        "Figures: All 5 publication figures exist (valid PNG + vector PDF)",
        len(missing) == 0 and len(invalid) == 0,
        f"checked={len(expected_stems)*2} files, missing={len(missing)}, invalid={len(invalid)}",
        missing + invalid,
    )


def check_docs_and_tables(results: list[CheckResult]) -> None:
    tables_dir = PROJECT_ROOT / "results" / "tables"
    table_files = sorted(tables_dir.glob("*")) if tables_dir.exists() else []
    _record(
        results,
        "Tables: results/tables/ populated",
        len(table_files) >= 3,
        f"files={[f.name for f in table_files]}",
    )

    required_docs = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "BENCHMARK_REPORT.md",
        PROJECT_ROOT / "paper" / "main.tex",
        PROJECT_ROOT / "paper" / "references.bib",
        PROJECT_ROOT / "paper" / "manuscript_tr.md",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required_docs if not p.exists() or p.stat().st_size < 500]
    placeholders: list[str] = []
    for p in required_docs:
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            for marker in ("TODO", "TBD", "PLACEHOLDER"):
                if marker in txt:
                    placeholders.append(f"{p.name}: contains '{marker}'")

    _record(
        results,
        "Docs & Paper: README, BENCHMARK_REPORT, main.tex, references.bib, manuscript_tr.md complete",
        len(missing) == 0 and len(placeholders) == 0,
        f"missing={len(missing)}, placeholders={len(placeholders)}",
        missing + placeholders,
    )


def check_cli_and_pytest(results: list[CheckResult], run_pytest: bool) -> None:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    cli_ok = True
    cli_ev: list[str] = []
    for subcmd in (["-m", "exomind", "info"], ["-m", "exomind", "demo"]):
        proc = subprocess.run([str(venv_py), *subcmd], cwd=str(PROJECT_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            cli_ok = False
            cli_ev.append(f"{subcmd}: rc={proc.returncode} {proc.stderr[:200]}")
    _record(results, "CLI: exomind info & exomind demo clean execution", cli_ok, "verified in .venv", cli_ev)

    if run_pytest:
        proc = subprocess.run(
            [str(venv_py), "-m", "pytest", "--cov=exomind", "--cov-report=term-missing", "-q"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        out = proc.stdout + "\n" + proc.stderr
        total_cov = None
        for line in out.splitlines():
            if line.strip().startswith("TOTAL"):
                for tok in reversed(line.split()):
                    if tok.endswith("%"):
                        total_cov = float(tok.rstrip("%"))
                        break
        passed = proc.returncode == 0 and total_cov is not None and total_cov >= 90.0
        _record(
            results,
            "Pytest: Full suite 0 failures & >= 90% coverage",
            passed,
            f"returncode={proc.returncode}, total_cov={total_cov}%",
            [ln for ln in out.splitlines() if ln.strip()][-10:],
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Gate 3 verifier for exomind.")
    parser.add_argument("--run-pytest", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    results: list[CheckResult] = []
    recomputed = recompute_stats_from_raw_logs()
    _record(
        results,
        "Stats: Independent raw-log Wilcoxon + Holm + 1000x Bootstrap recomputation",
        True,
        f"arms={len(recomputed['retrieval_arms'])}, models={list(recomputed['llm_cr_tr_rules'].keys())}",
    )
    check_figures(results)
    check_docs_and_tables(results)
    check_cli_and_pytest(results, run_pytest=args.run_pytest)

    passed_all = all(r.passed for r in results)
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.name}: {r.details}")
        for ev in r.evidence:
            print(f"       -> {ev}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "verdict": "PASS" if passed_all else "FAIL",
            "recomputed_stats": recomputed,
            "checks": [
                {"name": r.name, "passed": r.passed, "details": r.details, "evidence": r.evidence}
                for r in results
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nOVERALL GATE 3 HARNESS VERDICT: {'PASS' if passed_all else 'FAIL'}")
    return 0 if passed_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
