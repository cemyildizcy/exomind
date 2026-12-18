"""Independent Gate 2 Verification Harness for exomind (IP3 Real GPU Experiments).

Authored by ethan-verifier. Strictly read-only with respect to src/, tests/,
data/, scripts/, results/, figures/, paper/, and README.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str = ""
    evidence: list[str] = field(default_factory=list)


def _record(results: list[CheckResult], name: str, passed: bool, details: str = "", evidence: list[str] | None = None) -> None:
    results.append(CheckResult(name=name, passed=passed, details=details, evidence=evidence or []))


def _load_split_ids() -> tuple[set[str], set[str], dict[str, dict[str, Any]]]:
    """Load Val and Test dialogue_ids + tr_rules gold rubrics from data/processed/."""
    val_ids: set[str] = set()
    test_ids: set[str] = set()
    query_rubrics: dict[str, dict[str, Any]] = {}
    processed_dir = PROJECT_ROOT / "data" / "processed"
    for path in sorted(processed_dir.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                did = str(rec.get("dialogue_id", ""))
                sp = str(rec.get("split", ""))
                if sp == "val":
                    val_ids.add(did)
                elif sp == "test":
                    test_ids.add(did)
                for q in rec.get("queries", []):
                    qid = str(q.get("query_id", ""))
                    if qid and q.get("ground_truth_rules"):
                        query_rubrics[f"{did}::{qid}"] = q
    return val_ids, test_ids, query_rubrics


def check_calibration(results: list[CheckResult]) -> None:
    frozen_path = PROJECT_ROOT / "results" / "calibration" / "frozen_params.json"
    trials_path = PROJECT_ROOT / "results" / "calibration" / "optuna_trials.json"
    script_path = PROJECT_ROOT / "scripts" / "run_calibration.py"

    if not frozen_path.exists():
        _record(results, "Calib: frozen_params.json exists", False, f"Missing {frozen_path}")
        return

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    trials_ok = trials_path.exists() and trials_path.stat().st_size > 10

    # Extract params flexibly (may be nested by arm or top-level)
    def _validate_simplex(w1: float, w2: float, w3: float, step: float = 0.05) -> bool:
        if not math.isclose(w1 + w2 + w3, 1.0, abs_tol=1e-4):
            return False
        if min(w1, w2, w3) < -1e-6:
            return False
        for w in (w1, w2, w3):
            if not math.isclose(w / step, round(w / step), abs_tol=1e-3):
                return False
        return True

    split_val = str(frozen.get("split", "val"))
    simplex_checks: list[str] = []
    simplex_ok = split_val == "val"
    for key, val in frozen.items():
        if isinstance(val, dict) and {"w1", "w2", "w3"}.issubset(val.keys()):
            ok = _validate_simplex(float(val["w1"]), float(val["w2"]), float(val["w3"]))
            simplex_checks.append(f"{key}=({val['w1']},{val['w2']},{val['w3']}) ok={ok}")
            simplex_ok = simplex_ok and ok
    if {"w1", "w2", "w3"}.issubset(frozen.keys()):
        ok = _validate_simplex(float(frozen["w1"]), float(frozen["w2"]), float(frozen["w3"]))
        simplex_checks.append(f"top=({frozen['w1']},{frozen['w2']},{frozen['w3']}) ok={ok}")
        simplex_ok = simplex_ok and ok

    # Check script has no test-split calibration
    script_ok = True
    if script_path.exists():
        src = script_path.read_text(encoding="utf-8")
        if 'split="test"' in src or "split='test'" in src:
            script_ok = False

    _record(
        results,
        "Calib: Optuna Val-only isolation & 0.05-step simplex",
        simplex_ok and trials_ok and script_ok and len(simplex_checks) > 0,
        f"split={split_val}, trials_file={trials_ok}, script_val_only={script_ok}, weights={simplex_checks}",
    )


def check_bge_m3_cache(results: list[CheckResult]) -> None:
    cache_path = PROJECT_ROOT / "data" / "cache" / "bge_m3_embeddings.sqlite"
    if not cache_path.exists():
        _record(results, "Embeddings: real BAAI/bge-m3 SQLite cache", False, f"Missing {cache_path}")
        return
    try:
        import numpy as np

        conn = sqlite3.connect(str(cache_path))
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        total_rows = 0
        sample_dims: set[int] = set()
        sample_norms: list[float] = []
        for tbl in tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            blob_cols = [c for c in cols if any(k in c.lower() for k in ("vec", "emb", "blob", "data"))]
            if not blob_cols:
                continue
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            total_rows += cnt
            for (blob,) in conn.execute(f"SELECT {blob_cols[0]} FROM {tbl} LIMIT 10").fetchall():
                if isinstance(blob, (bytes, bytearray)):
                    for dtype in (np.float32, np.float16):
                        if len(blob) % np.dtype(dtype).itemsize == 0:
                            arr = np.frombuffer(blob, dtype=dtype).astype(np.float64)
                            if arr.size == 1024:
                                sample_dims.add(arr.size)
                                sample_norms.append(float(np.linalg.norm(arr)))
                                break
        conn.close()
        norms_ok = bool(sample_norms) and all(0.95 <= n <= 1.05 for n in sample_norms)
        _record(
            results,
            "Embeddings: real BAAI/bge-m3 1024-d L2-normalized cache",
            total_rows > 1000 and 1024 in sample_dims and norms_ok,
            f"tables={tables}, rows={total_rows}, dims={sorted(sample_dims)}, sample_norm_range=({min(sample_norms):.4f}..{max(sample_norms):.4f})" if sample_norms else f"tables={tables}, rows={total_rows}",
        )
    except Exception as exc:
        _record(results, "Embeddings: real BAAI/bge-m3 1024-d L2-normalized cache", False, repr(exc))


def _audit_retrieval_jsonl(
    path: Path,
    label: str,
    val_ids: set[str],
    results: list[CheckResult],
    *,
    expected_arms: set[str],
    expected_seeds: set[int] | None = None,
    expected_budgets: set[int] | None = None,
) -> None:
    if not path.exists():
        _record(results, f"{label}: file exists", False, f"Missing {path}")
        return

    rows = 0
    arms: Counter[str] = Counter()
    seeds: Counter[int] = Counter()
    budgets: Counter[int] = Counter()
    datasets: Counter[str] = Counter()
    val_leaks: list[str] = []
    budget_violations: list[str] = []
    rule_budget_violations: list[str] = []
    nan_violations: list[str] = []

    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows += 1
            did = str(r.get("dialogue_id", ""))
            arm = str(r.get("arm_id", ""))
            seed = int(r.get("seed", -1))
            b_tot = int(r.get("budget_total", -1))
            l_used = int(r.get("l_used", -1))
            b_rule = int(r.get("budget_rule_used", 0))
            arms[arm] += 1
            seeds[seed] += 1
            budgets[b_tot] += 1
            datasets[str(r.get("dataset", ""))] += 1

            if did in val_ids:
                val_leaks.append(f"line {idx}: {did}")
            if l_used < 0 or l_used > b_tot:
                budget_violations.append(f"line {idx}: {did}/{arm} l_used={l_used} > B={b_tot}")
            if b_rule > 250 or (arm in ("arm1", "arm2", "arm3", "arm4") and b_rule != 0):
                rule_budget_violations.append(f"line {idx}: {did}/{arm} b_rule={b_rule}")
            for k in ("mrr", "recall_at_5", "tcr", "latency_ms"):
                if k in r:
                    v = float(r[k])
                    if not math.isfinite(v):
                        nan_violations.append(f"line {idx}: {k}={v}")

    arms_ok = expected_arms.issubset(set(arms.keys()))
    seeds_ok = expected_seeds is None or expected_seeds.issubset(set(seeds.keys()))
    budgets_ok = expected_budgets is None or expected_budgets.issubset(set(budgets.keys()))
    passed = (
        rows > 0
        and arms_ok
        and seeds_ok
        and budgets_ok
        and len(val_leaks) == 0
        and len(budget_violations) == 0
        and len(rule_budget_violations) == 0
        and len(nan_violations) == 0
    )
    _record(
        results,
        f"{label}: L_used<=B, Test-only, zero NaN/leakage",
        passed,
        f"rows={rows}, arms={dict(arms)}, seeds={dict(seeds)}, budgets={dict(budgets)}, datasets={dict(datasets)}, val_leaks={len(val_leaks)}, l_used_violations={len(budget_violations)}, rule_violations={len(rule_budget_violations)}",
        (val_leaks + budget_violations + rule_budget_violations + nan_violations)[:15],
    )


def check_llm_logs(val_ids: set[str], query_rubrics: dict[str, dict[str, Any]], results: list[CheckResult]) -> None:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    llm_path = PROJECT_ROOT / "results" / "raw_logs" / "llm_generation_test.jsonl"
    if not llm_path.exists():
        _record(results, "LLM Logs: llm_generation_test.jsonl exists", False, f"Missing {llm_path}")
        return

    from exomind.eval.external_cr_judge import ExternalRuleJudge

    judge = ExternalRuleJudge()
    rows = 0
    models: Counter[str] = Counter()
    arms: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    val_leaks: list[str] = []
    budget_violations: list[str] = []
    empty_or_mock: list[str] = []
    cr_mismatches: list[str] = []
    unique_responses: set[str] = set()
    latencies: list[float] = []

    with llm_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows += 1
            did = str(r.get("dialogue_id", ""))
            qid = str(r.get("query_id", ""))
            ds = str(r.get("dataset", ""))
            model = str(r.get("model_name", ""))
            arm = str(r.get("arm_id", ""))
            b_tot = int(r.get("budget_total", -1))
            l_used = int(r.get("l_used", -1))
            final_resp = str(r.get("final_response", ""))
            lat = float(r.get("llm_latency_ms", 0.0))

            models[model] += 1
            arms[arm] += 1
            datasets[ds] += 1
            unique_responses.add(final_resp.strip())
            latencies.append(lat)

            if did in val_ids:
                val_leaks.append(f"line {idx}: {did}")
            if l_used < 0 or l_used > b_tot:
                budget_violations.append(f"line {idx}: {did}/{arm} l_used={l_used} > B={b_tot}")
            if not final_resp.strip() or lat <= 0.0:
                empty_or_mock.append(f"line {idx}: empty_resp={not final_resp.strip()}, lat={lat}")

            # Independent external CR re-verification on tr_rules
            rubric_key = f"{did}::{qid}"
            if ds == "tr_rules" and rubric_key in query_rubrics:
                gt_rules = query_rubrics[rubric_key].get("ground_truth_rules", [])
                ext_res = judge.evaluate(final_resp, gt_rules)
                logged_cr = bool(r.get("external_cr_violated", False))
                if ext_res.contradicted != logged_cr:
                    cr_mismatches.append(f"line {idx}: {did}/{qid}/{arm}/{model} logged={logged_cr} vs recomputed={ext_res.contradicted}")

    has_llama = any("llama" in m.lower() for m in models)
    has_qwen = any("qwen" in m.lower() for m in models)
    diversity_ok = len(unique_responses) >= max(20, int(0.15 * rows))
    passed = (
        rows > 0
        and has_llama
        and has_qwen
        and len(val_leaks) == 0
        and len(budget_violations) == 0
        and len(empty_or_mock) == 0
        and len(cr_mismatches) == 0
        and diversity_ok
    )
    med_lat = sorted(latencies)[len(latencies) // 2] if latencies else 0.0
    _record(
        results,
        "LLM Logs: real Llama-3-8B + Qwen-2.5-7B, L_used<=B, Test-only, external CR match",
        passed,
        f"rows={rows}, models={dict(models)}, arms={dict(arms)}, datasets={dict(datasets)}, unique_resps={len(unique_responses)}, med_llm_ms={med_lat:.1f}, cr_mismatches={len(cr_mismatches)}, l_used_violations={len(budget_violations)}",
        (val_leaks + budget_violations + empty_or_mock + cr_mismatches)[:15],
    )


def check_auxiliary_benchmarks(results: list[CheckResult]) -> None:
    for rel in (
        "results/raw_logs/r2_ppr_benchmark.json",
        "results/raw_logs/r3_generalization_benchmark.json",
        "results/raw_logs/r4_nli_ablation.json",
    ):
        p = PROJECT_ROOT / rel
        if not p.exists():
            _record(results, f"Aux Benchmark: {rel}", False, f"Missing {p}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ok = isinstance(data, (dict, list)) and len(data) > 0
            _record(results, f"Aux Benchmark: {rel}", ok, f"keys/len={list(data.keys()) if isinstance(data, dict) else len(data)}")
        except Exception as exc:
            _record(results, f"Aux Benchmark: {rel}", False, repr(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Gate 2 verifier for exomind.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    val_ids, _test_ids, query_rubrics = _load_split_ids()
    results: list[CheckResult] = []
    check_calibration(results)
    check_bge_m3_cache(results)
    _audit_retrieval_jsonl(
        PROJECT_ROOT / "results" / "raw_logs" / "retrieval_ablation_test.jsonl",
        "Retrieval Ablation (5x3 Test)",
        val_ids,
        results,
        expected_arms={"arm1", "arm2", "arm3", "arm4", "arm5"},
        expected_seeds={42, 100, 2026},
    )
    _audit_retrieval_jsonl(
        PROJECT_ROOT / "results" / "raw_logs" / "budget_sensitivity_test.jsonl",
        "Budget Sensitivity (RQ3 Test)",
        val_ids,
        results,
        expected_arms={"arm1", "arm2", "arm3", "arm4", "arm5"},
        expected_budgets={500, 1000, 1500, 2000},
    )
    check_llm_logs(val_ids, query_rubrics, results)
    check_auxiliary_benchmarks(results)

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
            "checks": [
                {"name": r.name, "passed": r.passed, "details": r.details, "evidence": r.evidence}
                for r in results
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nOVERALL GATE 2 HARNESS VERDICT: {'PASS' if passed_all else 'FAIL'}")
    return 0 if passed_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
