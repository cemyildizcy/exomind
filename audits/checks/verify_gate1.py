"""Independent Gate 1 Verification Harness for exomind (TUBITAK 2209-A).

Authored by ethan-verifier. Strictly read-only with respect to src/, tests/,
data/, scripts/, results/, figures/, paper/, and README.md.

Checks:
  1. AST / Import Isolation:
     - src/exomind/eval/external_cr_judge.py has ZERO imports from exomind.gating
     - src/exomind/gating/contradiction.py has ZERO imports from exomind.eval
     - src/exomind/cognitive/causal_graph.py uses scipy.sparse (csr_matrix), no dense PPR
  2. Mathematical & Behavioral Verification of PDF Equations (1)-(5)
  3. Zero Temporal & Split Leakage Audit across data/processed/
  4. Optional pytest + coverage check (>= 90%, 0 failures)
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import subprocess
import sys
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


# ---------------------------------------------------------------------------
# 1. AST / Import Isolation Checks
# ---------------------------------------------------------------------------

def _collect_imports(py_path: Path) -> list[tuple[int, str]]:
    """Return list of (lineno, module_or_target) for all import statements in py_path."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            for alias in node.names:
                found.append((node.lineno, f"{mod}.{alias.name}" if mod else alias.name))
    return found


def check_ast_isolation(results: list[CheckResult]) -> None:
    judge_path = SRC_ROOT / "exomind" / "eval" / "external_cr_judge.py"
    if not judge_path.exists():
        _record(results, "AST: external_cr_judge isolation", False, f"Missing file: {judge_path}")
    else:
        imports = _collect_imports(judge_path)
        bad = [
            f"line {ln}: {imp}"
            for ln, imp in imports
            if "gating" in imp.split(".") or "exomind.gating" in imp
        ]
        _record(
            results,
            "AST: external_cr_judge ZERO imports from exomind.gating",
            len(bad) == 0,
            f"Scanned {len(imports)} imports" if not bad else "Forbidden gating imports detected",
            bad,
        )

    contra_path = SRC_ROOT / "exomind" / "gating" / "contradiction.py"
    if not contra_path.exists():
        _record(results, "AST: contradiction.py isolation", False, f"Missing file: {contra_path}")
    else:
        imports = _collect_imports(contra_path)
        bad = [
            f"line {ln}: {imp}"
            for ln, imp in imports
            if "exomind.eval" in imp or (imp.startswith("..") and "eval" in imp.split("."))
        ]
        _record(
            results,
            "AST: contradiction.py ZERO imports from exomind.eval",
            len(bad) == 0,
            f"Scanned {len(imports)} imports" if not bad else "Forbidden eval imports detected",
            bad,
        )

    graph_path = SRC_ROOT / "exomind" / "cognitive" / "causal_graph.py"
    if not graph_path.exists():
        _record(results, "AST: causal_graph sparse PPR check", False, f"Missing file: {graph_path}")
    else:
        source = graph_path.read_text(encoding="utf-8")
        has_csr = "csr_matrix" in source or "scipy.sparse" in source
        has_dense = "to_numpy_array" in source or "todense(" in source
        _record(
            results,
            "AST: causal_graph uses scipy.sparse csr_matrix (no dense PPR)",
            has_csr and not has_dense,
            f"has_csr={has_csr}, has_dense={has_dense}",
        )


# ---------------------------------------------------------------------------
# 2. Mathematical Verification of Equations (1)-(5)
# ---------------------------------------------------------------------------

def check_equations(results: list[CheckResult]) -> None:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    # --- Eq. (2): Ebbinghaus ---
    try:
        from exomind.cognitive import ebbinghaus as ebb

        # Check half-life formula: t_1/2 = S_0 * ln(2)
        hl_fn = getattr(ebb, "half_life_hours", None)
        assert callable(hl_fn), "half_life_hours missing"
        for s0 in (6.0, 24.0, 168.0, 720.0):
            got = float(hl_fn(s0))
            exp = s0 * math.log(2.0)
            assert math.isclose(got, exp, rel_tol=1e-12, abs_tol=1e-12), f"half_life({s0}): {got} != {exp}"

        # Find retention function dynamically or by standard names
        ret_fn = None
        for cand in ("compute_retention", "ebbinghaus_retention", "retention_score", "compute_c_temp", "c_temp"):
            if callable(getattr(ebb, cand, None)):
                ret_fn = getattr(ebb, cand)
                break
        assert ret_fn is not None, f"No retention function found in ebbinghaus.py (exports: {dir(ebb)})"

        # Check stability function if present
        stab_fn = None
        for cand in ("compute_stability", "memory_stability", "stability"):
            if callable(getattr(ebb, cand, None)):
                stab_fn = getattr(ebb, cand)
                break

        test_vectors = [
            (10.0, 10.0, 24.0, 0.5, 0, 1.0),
            (34.0, 10.0, 24.0, 0.5, 0, 1.0),
            (100.0, 10.0, 48.0, 1.2, 3, 3.0),
            (500.0, 0.0, 72.0, 2.0, 10, 5.0),
        ]
        sig = inspect.signature(ret_fn)
        params = list(sig.parameters.keys())
        max_err = 0.0
        for t_now, t_last, s0, beta, n_i, omega in test_vectors:
            expected_s = s0 * (1.0 + beta * math.log(1.0 + n_i)) * omega
            expected_r = math.exp(-(t_now - t_last) / expected_s)
            if stab_fn is not None:
                got_s = _call_flexible(stab_fn, s0=s0, S_0=s0, s_0=s0, beta=beta, retrieval_count=n_i, n_i=n_i, n=n_i, omega=omega)
                assert math.isclose(float(got_s), expected_s, rel_tol=1e-12, abs_tol=1e-12), (
                    f"Stability mismatch: got {got_s}, expected {expected_s}"
                )
            got_r = _call_flexible(
                ret_fn,
                t=t_now,
                current_ts_hours=t_now,
                query_ts_hours=t_now,
                t_now=t_now,
                t_last=t_last,
                last_access_ts_hours=t_last,
                delta_t=t_now - t_last,
                delta_t_hours=t_now - t_last,
                s0=s0,
                S_0=s0,
                s_0=s0,
                beta=beta,
                retrieval_count=n_i,
                n_i=n_i,
                n=n_i,
                omega=omega,
                stability=expected_s,
            )
            err = abs(float(got_r) - expected_r)
            max_err = max(max_err, err)
            assert err < 1e-11, f"Eq.(2) mismatch for {(t_now, t_last, s0, beta, n_i, omega)}: got {got_r}, exp {expected_r}"

        _record(
            results,
            "Eq. (2): Ebbinghaus retention & half-life numerical match",
            True,
            f"fn={ret_fn.__name__}({params}), max_abs_err={max_err:.2e}",
        )
    except Exception as exc:
        _record(results, "Eq. (2): Ebbinghaus retention & half-life numerical match", False, repr(exc))

    # --- Eq. (3): Importance omega in {1.0, 2.0, 3.0, 5.0} ---
    try:
        from exomind.cognitive import importance as imp

        extract_fn = getattr(imp, "extract_entities_and_roots", None)
        assert callable(extract_fn), "extract_entities_and_roots missing"
        en_ent, en_roots = extract_fn("Never use PostgreSQL for this microservices cache; always use Redis.", "en")
        tr_ent, tr_roots = extract_fn("Raporlarda kesinlikle İngilizce kısaltma kullanma, yalnızca Türkçe yaz.", "tr")
        assert isinstance(en_ent, tuple) and isinstance(en_roots, tuple)
        assert isinstance(tr_ent, tuple) and isinstance(tr_roots, tuple)
        assert len(en_roots) > 0 and len(tr_roots) > 0

        # Verify all 4 discrete omega levels {1.0, 2.0, 3.0, 5.0}
        cls_fn = getattr(imp, "classify_importance", None)
        assert callable(cls_fn), "classify_importance missing"
        samples_omega = [
            ("Never use MySQL; always use PostgreSQL.", "en", 5.0),
            ("Raporlarda asla İngilizce terim kullanma.", "tr", 5.0),
            ("My name is Cem and I live in Eskisehir.", "en", 3.0),
            ("Ben Eskişehir'de yaşıyorum ve kahve severim.", "tr", 3.0),
            ("Currently debugging the sparse PPR convergence loop.", "en", 2.0),
            ("Şu an veri temizleme adımı üzerinde çalışıyorum.", "tr", 2.0),
            ("Nice weather outside today.", "en", 1.0),
            ("Bugün hava gerçekten güzel.", "tr", 1.0),
        ]
        got_omegas = set()
        for txt, lang, expected_w in samples_omega:
            res_cls = cls_fn(txt, language=lang, use_nlp_models=False)
            assert res_cls.omega in {1.0, 2.0, 3.0, 5.0}, f"Non-discrete omega: {res_cls.omega}"
            assert res_cls.omega == expected_w, f"Expected omega={expected_w} for {txt!r}, got {res_cls.omega}"
            got_omegas.add(res_cls.omega)

        _record(
            results,
            "Eq. (3): Discrete omega in {1.0, 2.0, 3.0, 5.0} & EN/TR root extraction",
            got_omegas == {1.0, 2.0, 3.0, 5.0},
            f"EN roots={len(en_roots)}, TR roots={len(tr_roots)}, verified_omegas={sorted(got_omegas)}",
        )
    except Exception as exc:
        _record(results, "Eq. (3): Discrete omega in {1.0, 2.0, 3.0, 5.0} & EN/TR root extraction", False, repr(exc))

    # --- Eq. (4): CausalConceptGraph sparse PPR, dangling L1=1, zero-seed, R2 ego<=100 ---
    try:
        from exomind.cognitive.causal_graph import CausalConceptGraph
        from exomind.contracts import DialogueTurn

        # 1. Strict causal prefix + dangling node L1=1 conservation + convergence < 1e-6
        g = CausalConceptGraph(min_cooccurrence=1)
        t1 = DialogueTurn("t1", "D1", 1, 0, "user", "alpha beta", 1.0, "en")
        t2 = DialogueTurn("t2", "D1", 1, 1, "user", "beta gamma", 2.0, "en")
        t3 = DialogueTurn("t3", "D1", 2, 2, "user", "gamma delta", 10.0, "en")  # future turn
        g_prefix = CausalConceptGraph.from_turns_before(
            [(t1, ("alpha",), ("beta",)), (t2, ("beta",), ("gamma",)), (t3, ("gamma",), ("delta",))],
            query_ts_hours=5.0,
            query_turn_index=2,
        )
        assert "delta" not in g_prefix.nodes, "Future turn leaked into causal prefix graph!"

        # Dangling node test: add an explicit graph with a dangling sink
        ppr_res = g_prefix.compute_ppr(["alpha"], alpha_ppr=0.85, tol=1e-6, query_ts_hours=5.0)
        assert not ppr_res.zero_seed
        assert math.isclose(ppr_res.l1_norm, 1.0, abs_tol=1e-6), f"L1 norm not conserved: {ppr_res.l1_norm}"
        assert ppr_res.l1_delta < 1e-6, f"PPR did not converge < 1e-6: {ppr_res.l1_delta}"

        # Zero-seed test
        ppr_zero = g_prefix.compute_ppr(["nonexistent_xyz"], query_ts_hours=5.0)
        assert ppr_zero.zero_seed is True and ppr_zero.scores == {}

        # Risk R2 ego-graph pruning <= 100 nodes
        g_big = CausalConceptGraph(min_cooccurrence=1)
        for idx in range(150):
            dt = DialogueTurn(f"tb_{idx}", "D_BIG", 1, idx, "user", f"n{idx}", float(idx), "en")
            g_big.ingest_turn(dt, (f"hub", f"node_{idx}"), (f"root_{idx}", f"extra_{idx}"))
        ppr_pruned = g_big.compute_ppr(["hub"], pruning_mode="auto", max_ego_nodes=100, auto_node_threshold=400, query_ts_hours=999.0)
        assert ppr_pruned.pruned_bplan is True, "Risk R2 auto-pruning did not trigger on >400 node graph"
        assert ppr_pruned.active_node_count <= 100, f"Ego-graph exceeded 100 nodes: {ppr_pruned.active_node_count}"
        assert math.isclose(ppr_pruned.l1_norm, 1.0, abs_tol=1e-6)

        _record(
            results,
            "Eq. (4): Causal prefix, sparse PPR (L1=1, <1e-6), zero-seed, R2 ego<=100",
            True,
            f"l1_norm={ppr_res.l1_norm:.8f}, l1_delta={ppr_res.l1_delta:.2e}, pruned_nodes={ppr_pruned.active_node_count}/{ppr_pruned.full_node_count}",
        )
    except Exception as exc:
        _record(results, "Eq. (4): Causal prefix, sparse PPR (L1=1, <1e-6), zero-seed, R2 ego<=100", False, repr(exc))

    # --- Eq. (1): Budget & Rule Resolution ---
    try:
        from exomind.contracts import MemoryCard, MemoryTier, RuleProposition
        from exomind.gating import budget as bmod

        assert callable(getattr(bmod, "resolve_active_rules", None)), "resolve_active_rules missing"
        assert callable(getattr(bmod, "allocate_budgets", None)), "allocate_budgets missing"
        assert callable(getattr(bmod, "pack_dynamic_budget", None)), "pack_dynamic_budget missing"

        def _mk_rule(cid: str, ekey: str, tokens: int, omega: float, created: float, triggered: float) -> MemoryCard:
            rp = RuleProposition(
                rule_id=cid,
                entity_key=ekey,
                condition="always",
                consequence=f"rule {cid}",
                mandatory_terms=("a",),
                forbidden_terms=("b",),
                polarity="negative",
                raw_text=f"rule {cid}",
                omega=omega,
                created_ts_hours=created,
                last_triggered_ts_hours=triggered,
                active=True,
                superseded_by=None,
                source_turn_id=f"T:{cid}",
            )
            return MemoryCard(
                card_id=cid,
                dialogue_id="D1",
                tier=MemoryTier.RULE,
                text=f"rule {cid}",
                token_count=tokens,
                created_ts_hours=created,
                last_access_ts_hours=triggered,
                omega=omega,
                rule_prop=rp,
            )

        # Last-write-wins same entity + >250 token overflow priority
        r_old = _mk_rule("r1", "db_choice", 100, 5.0, 1.0, 1.0)
        r_new = _mk_rule("r2", "db_choice", 100, 5.0, 5.0, 5.0)
        r_low_omega = _mk_rule("r3", "style", 100, 3.0, 10.0, 20.0)
        r_hi_recent = _mk_rule("r4", "lang", 100, 5.0, 6.0, 30.0)
        r_hi_older = _mk_rule("r5", "fmt", 100, 5.0, 4.0, 2.0)

        resolved = bmod.resolve_active_rules([r_old, r_new, r_low_omega, r_hi_recent, r_hi_older], max_rule_tokens=250)
        ids = [c.card_id for c in resolved]
        tot_tok = sum(c.token_count for c in resolved)
        assert tot_tok <= 250, f"Overflowed B_rule: {tot_tok} > 250"
        assert "r1" not in ids and "r2" in ids, f"Last-write-wins failed: {ids}"
        assert "r4" in ids, f"Most-recently-triggered omega=5 rule missing: {ids}"
        assert "r3" not in ids, f"Lower omega rule beat omega=5 under 250 cap: {ids}"

        alloc_on = bmod.allocate_budgets(total_budget=1000, pinned_rules=resolved, enable_rule_tier=True, max_rule_tokens=250)
        alloc_off = bmod.allocate_budgets(total_budget=1000, pinned_rules=resolved, enable_rule_tier=False, max_rule_tokens=250)
        _record(
            results,
            "Eq. (1): B_rule <= 250, last-write-wins, overflow priority",
            True,
            f"selected={ids}, tokens={tot_tok}, alloc_on={alloc_on}, alloc_off={alloc_off}",
        )
    except Exception as exc:
        _record(results, "Eq. (1): B_rule <= 250, last-write-wins, overflow priority", False, repr(exc))

    # --- Eq. (5): MCDM zero-seed redistribution & eta sum == 1.0 ---
    try:
        from exomind.gating import mcdm as mmod

        critic_fn = getattr(mmod, "compute_critic_entropy_weights", None)
        assert callable(critic_fn), "compute_critic_entropy_weights missing"
        w_c = critic_fn([0.1, 0.5, 0.9], [0.9, 0.4, 0.2], [0.0, 0.6, 0.8], method="critic")
        w_e = critic_fn([0.1, 0.5, 0.9], [0.9, 0.4, 0.2], [0.0, 0.6, 0.8], method="entropy")
        assert math.isclose(sum(w_c), 1.0, abs_tol=1e-6) and all(x >= 0 for x in w_c), f"CRITIC weights invalid: {w_c}"
        assert math.isclose(sum(w_e), 1.0, abs_tol=1e-6) and all(x >= 0 for x in w_e), f"Entropy weights invalid: {w_e}"

        # Eq. (5) score_candidates_mcdm: zero-seed proportional w3 redistribution & eta sum == 1.0
        bds_normal = mmod.score_candidates_mcdm(
            ["c1", "c2", "c3"], [0.2, 0.6, 0.9], [0.8, 0.5, 0.3], [0.0, 0.4, 0.8],
            weights=(0.5, 0.3, 0.2), zero_seed=False,
        )
        for b in bds_normal:
            if b.score > 0:
                assert math.isclose(b.eta_sem + b.eta_temp + b.eta_graph, 1.0, abs_tol=1e-9)
        bds_zero = mmod.score_candidates_mcdm(
            ["c1", "c2"], [0.2, 0.9], [0.8, 0.3], [0.5, 0.9],
            weights=(0.5, 0.3, 0.2), zero_seed=True,
        )
        assert math.isclose(bds_zero[0].w1_eff, 0.5 / 0.8, abs_tol=1e-9)
        assert math.isclose(bds_zero[0].w2_eff, 0.3 / 0.8, abs_tol=1e-9)
        assert bds_zero[0].w3_eff == 0.0 and bds_zero[0].c_graph == 0.0
        bds_arm3_zero = mmod.score_candidates_mcdm(
            ["c1", "c2"], [0.2, 0.9], [0.8, 0.3], [0.5, 0.9],
            weights=(0.6, 0.0, 0.4), zero_seed=True,
        )
        assert math.isclose(bds_arm3_zero[0].w1_eff, 1.0, abs_tol=1e-9)
        assert bds_arm3_zero[0].w2_eff == 0.0 and bds_arm3_zero[0].w3_eff == 0.0

        _record(
            results,
            "Eq. (5): MCDM eta sum=1, zero-seed redistribution, CRITIC & Entropy B-plan",
            True,
            f"critic={tuple(round(x, 4) for x in w_c)}, entropy={tuple(round(x, 4) for x in w_e)}, zero_w=({bds_zero[0].w1_eff:.3f},{bds_zero[0].w2_eff:.3f},{bds_zero[0].w3_eff:.3f})",
        )
    except Exception as exc:
        _record(results, "Eq. (5): MCDM eta sum=1, zero-seed redistribution, CRITIC & Entropy B-plan", False, repr(exc))

    # --- Single-pass constrained regeneration cap ---
    try:
        from exomind.contracts import MemoryCard, MemoryTier, RuleProposition
        from exomind.gating import contradiction as cmod

        enforce_fn = getattr(cmod, "enforce_rules_with_single_pass_regen", None)
        assert callable(enforce_fn), "enforce_rules_with_single_pass_regen missing"
        calls = {"n": 0}

        def _always_violates(*args: Any, **kwargs: Any) -> str:
            calls["n"] += 1
            return "We will definitely use forbidden_tool here."

        rule = RuleProposition(
            rule_id="R_TEST",
            entity_key="tool",
            condition="always",
            consequence="never use forbidden_tool",
            mandatory_terms=(),
            forbidden_terms=("forbidden_tool",),
            polarity="negative",
            raw_text="Never use forbidden_tool.",
            omega=5.0,
            created_ts_hours=1.0,
            last_triggered_ts_hours=1.0,
        )
        rule_card = MemoryCard(
            card_id="R_TEST",
            dialogue_id="D_TEST",
            tier=MemoryTier.RULE,
            text="Never use forbidden_tool.",
            token_count=10,
            created_ts_hours=1.0,
            last_access_ts_hours=1.0,
            omega=5.0,
            rule_prop=rule,
        )
        res = _call_flexible(
            enforce_fn,
            prompt="What tool should we use?",
            system_prompt="Follow rules.",
            user_prompt="What tool should we use?",
            initial_response="Use forbidden_tool for this task.",
            active_rules=[rule_card],
            llm_generate_fn=_always_violates,
        )
        assert calls["n"] <= 1, f"Regenerated {calls['n']} times (> 1 limit!)"
        _record(
            results,
            "Eq. (5): Single-pass constrained regeneration (max_regenerations <= 1)",
            True,
            f"llm_generate_fn calls={calls['n']}, violated={res.violated}, regenerated={res.regenerated}",
        )
    except Exception as exc:
        _record(results, "Eq. (5): Single-pass constrained regeneration (max_regenerations <= 1)", False, repr(exc))


def _call_flexible(fn: Any, **available: Any) -> Any:
    """Call fn passing only kwargs that match its signature parameters."""
    sig = inspect.signature(fn)
    kwargs = {}
    for pname, param in sig.parameters.items():
        if pname in available:
            kwargs[pname] = available[pname]
        elif param.default is inspect.Parameter.empty and param.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"Unmapped required parameter '{pname}' for {fn.__name__}{sig}")
    return fn(**kwargs)


# ---------------------------------------------------------------------------
# 3. Dataset & Zero Temporal/Split Leakage Audit
# ---------------------------------------------------------------------------

def _iter_processed_samples(processed_dir: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for path in sorted(processed_dir.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
    if not samples:
        for path in sorted(processed_dir.rglob("*.json")):
            if path.name in ("manifest.json", "stats.json", "summary.json", "split_stats.json"):
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                samples.extend(data)
            elif isinstance(data, dict) and "samples" in data:
                samples.extend(data["samples"])
    return samples


def check_datasets_and_leakage(results: list[CheckResult]) -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    if not processed_dir.exists():
        _record(results, "Data: data/processed/ exists", False, f"Missing {processed_dir}")
        return

    samples = _iter_processed_samples(processed_dir)
    if not samples:
        _record(results, "Data: processed samples loaded", False, f"No sample records found under {processed_dir}")
        return

    # Deduplicate by (dataset, split, dialogue_id) in case both combined and per-dataset files exist
    # Detect if combined + per-split files duplicate dialogue_ids
    seen_keys: set[tuple[str, str]] = set()
    unique_samples: list[dict[str, Any]] = []
    for s in samples:
        if "dialogue_id" not in s or "turns" not in s or "queries" not in s:
            continue
        key = (str(s.get("dataset", "")), str(s["dialogue_id"]))
        if key not in seen_keys:
            seen_keys.add(key)
            unique_samples.append(s)

    by_dataset: dict[str, dict[str, set[str]]] = {}
    total_queries = 0
    leakage_violations: list[str] = []
    missing_gt_turns: list[str] = []
    val_ids_all: set[str] = set()
    test_ids_all: set[str] = set()

    for s in unique_samples:
        ds = str(s.get("dataset", "unknown"))
        sp = str(s.get("split", "unknown"))
        did = str(s["dialogue_id"])
        by_dataset.setdefault(ds, {"val": set(), "test": set(), "other": set()})
        if sp in ("val", "test"):
            by_dataset[ds][sp].add(did)
        else:
            by_dataset[ds]["other"].add(did)

        if sp == "val":
            val_ids_all.add(f"{ds}:{did}")
        elif sp == "test":
            test_ids_all.add(f"{ds}:{did}")

        turn_map = {str(t["turn_id"]): t for t in s.get("turns", [])}
        for q in s.get("queries", []):
            total_queries += 1
            q_ts = float(q["query_ts_hours"])
            q_idx = int(q["turn_index"])
            qid = str(q.get("query_id", "?"))
            for gt_tid in q.get("ground_truth_turn_ids", []):
                gt_tid = str(gt_tid)
                if gt_tid not in turn_map:
                    missing_gt_turns.append(f"{did}/{qid}: missing gt turn_id {gt_tid}")
                    continue
                t = turn_map[gt_tid]
                t_ts = float(t["ts_hours"])
                t_idx = int(t["turn_index"])
                if not (t_ts < q_ts and t_idx < q_idx):
                    leakage_violations.append(
                        f"{did}/{qid}: gt {gt_tid} (ts={t_ts}, idx={t_idx}) not strictly < query (ts={q_ts}, idx={q_idx})"
                    )

    total_dialogues = len(unique_samples)
    overlap = val_ids_all & test_ids_all

    _record(
        results,
        "Data: Volume (>= 550 dialogues & >= 2,200 causal queries)",
        total_dialogues >= 550 and total_queries >= 2200,
        f"dialogues={total_dialogues}, queries={total_queries}, datasets={ {k: {s: len(v) for s, v in d.items() if v} for k, d in by_dataset.items()} }",
    )

    required_ds = {"msc", "locomo", "tr_rules"}
    present_ds = set(by_dataset.keys())
    _record(
        results,
        "Data: All 3 real datasets present (msc, locomo, tr_rules)",
        required_ds.issubset(present_ds),
        f"present={sorted(present_ds)}",
    )

    # Check 20/80 split disjointness
    split_ratios: list[str] = []
    ratios_ok = len(overlap) == 0
    for ds, buckets in sorted(by_dataset.items()):
        nv, nt = len(buckets["val"]), len(buckets["test"])
        tot = nv + nt
        if tot == 0 or buckets["other"]:
            ratios_ok = False
        else:
            frac = nv / tot
            split_ratios.append(f"{ds}: val={nv}/{tot} ({frac:.1%}), test={nt}/{tot} ({1-frac:.1%})")
            if not (0.15 <= frac <= 0.25):
                ratios_ok = False

    _record(
        results,
        "Data: 20% Val / 80% Test disjoint by dialogue_id",
        ratios_ok and len(overlap) == 0,
        "; ".join(split_ratios) + (f" | OVERLAP={len(overlap)}" if overlap else " | overlap=0"),
        list(overlap)[:10],
    )

    _record(
        results,
        "Data: Zero temporal leakage (every gt_turn satisfies tau < t & turn_index < query.turn_index)",
        len(leakage_violations) == 0 and len(missing_gt_turns) == 0,
        f"checked {total_queries} queries; leakage_violations={len(leakage_violations)}, missing_gt={len(missing_gt_turns)}",
        (leakage_violations + missing_gt_turns)[:15],
    )

    # Raw real-data provenance check
    raw_checks = [
        ("data/locomo/locomo10.json", (PROJECT_ROOT / "data" / "locomo" / "locomo10.json").exists()),
        ("data/msc/", (PROJECT_ROOT / "data" / "msc").exists() and any((PROJECT_ROOT / "data" / "msc").iterdir())),
        ("data/turkish_rules_50.jsonl", (PROJECT_ROOT / "data" / "turkish_rules_50.jsonl").exists()),
    ]
    _record(
        results,
        "Data: Raw provenance files exist (LoCoMo, MSC, TR-Rules-50)",
        all(ok for _, ok in raw_checks),
        ", ".join(f"{name}={'OK' if ok else 'MISSING'}" for name, ok in raw_checks),
    )


# ---------------------------------------------------------------------------
# 4. Pytest + Coverage
# ---------------------------------------------------------------------------

def check_pytest(results: list[CheckResult]) -> None:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        _record(results, "Pytest: .venv exists and >= 90% coverage", False, f"Missing {venv_py}")
        return

    cmd = [str(venv_py), "-m", "pytest", "--cov=exomind", "--cov-report=term-missing", "-q"]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = proc.stdout + "\n" + proc.stderr
    total_cov = None
    for line in out.splitlines():
        if line.strip().startswith("TOTAL"):
            parts = line.split()
            for tok in reversed(parts):
                if tok.endswith("%"):
                    try:
                        total_cov = float(tok.rstrip("%"))
                    except ValueError:
                        pass
                    break
    passed = proc.returncode == 0 and total_cov is not None and total_cov >= 90.0
    tail = [ln for ln in out.splitlines() if ln.strip()][-15:]
    _record(
        results,
        "Pytest: 0 failures and >= 90% coverage",
        passed,
        f"returncode={proc.returncode}, total_cov={total_cov}%",
        tail,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Gate 1 verifier for exomind.")
    parser.add_argument("--run-pytest", action="store_true", help="Also run pytest with coverage in .venv")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    results: list[CheckResult] = []
    check_ast_isolation(results)
    check_equations(results)
    check_datasets_and_leakage(results)
    if args.run_pytest:
        check_pytest(results)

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

    print(f"\nOVERALL GATE 1 HARNESS VERDICT: {'PASS' if passed_all else 'FAIL'}")
    return 0 if passed_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
