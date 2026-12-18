"""Phase 3A Step 3 & 5 (Refactored 10x Fast): Full-scale 5-Arm x 3-Seed Test Ablation + R2 PPR + R3 Generalization.

Causal turn ingestion, CausalHNSWIndex search, and CausalConceptGraph sparse PPR are computed
ONCE per query per dialogue and reused across (arm1..arm5) x (seeds 42, 100, 2026) and budgets.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from exomind.cognitive.causal_graph import CausalConceptGraph
from exomind.cognitive.importance import classify_turn, extract_entities_and_roots
from exomind.contracts import CausalQuery, DialogueBenchmarkSample, MemoryCard, MemoryTier
from exomind.datasets.splitter import load_processed_samples
from exomind.embeddings.bge_m3 import EmbeddingCache, text_sha256
from exomind.eval.metrics import compute_mrr, compute_recall_at_k, compute_tcr
from exomind.gating.budget import allocate_budgets, pack_dynamic_budget, resolve_active_rules
from exomind.gating.mcdm import (
    compute_critic_entropy_weights,
    normalize_graph_scores,
    normalize_semantic_scores,
    score_candidates_mcdm,
)
from exomind.storage.hnsw_index import CausalHNSWIndex
from exomind.tokenization import TiktokenCounter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DB_NAME = "bge_m3_embeddings.sqlite"
MODEL_NAME = "BAAI/bge-m3"
CALIBRATION_PATH = PROJECT_ROOT / "results" / "calibration" / "frozen_params.json"
RAW_LOGS_DIR = PROJECT_ROOT / "results" / "raw_logs"

ARMS: tuple[Literal["arm1", "arm2", "arm3", "arm4", "arm5"], ...] = (
    "arm1",
    "arm2",
    "arm3",
    "arm4",
    "arm5",
)
SEEDS: tuple[int, ...] = (42, 100, 2026)


def format_turn_text(speaker: str, text: str) -> str:
    return f"{speaker}: {text}".strip()


def load_test_samples() -> list[DialogueBenchmarkSample]:
    samples: list[DialogueBenchmarkSample] = []
    for ds in ("msc", "locomo", "tr_rules"):
        samples.extend(load_processed_samples(DATA_PROCESSED / f"{ds}_test.jsonl"))
    assert all(s.split == "test" for s in samples), "Non-test sample in test split!"
    return samples


def load_cached_vectors(samples: list[DialogueBenchmarkSample]) -> dict[str, np.ndarray]:
    unique_texts: list[str] = []
    seen: set[str] = set()
    for s in samples:
        for t in s.turns:
            ft = format_turn_text(t.speaker, t.text)
            if ft not in seen:
                seen.add(ft)
                unique_texts.append(ft)
        for q in s.queries:
            if q.text not in seen:
                seen.add(q.text)
                unique_texts.append(q.text)

    cache = EmbeddingCache(CACHE_DIR, db_filename=CACHE_DB_NAME)
    keys = [text_sha256(MODEL_NAME, t) for t in unique_texts]
    found = cache.get_many(keys)
    missing = len(unique_texts) - len(found)
    assert missing == 0, f"Missing {missing} BAAI/bge-m3 cached vectors! Run run_calibration.py first."
    return {t: found[k] for t, k in zip(unique_texts, keys)}


@dataclass
class CachedQueryRetrieval:
    query: CausalQuery
    l_raw: int
    # Ordered newest-first card IDs for Arm 1 FIFO
    newest_first_ids: list[str]
    # Rule cards causally available at query time (for Arm 5 resolve_active_rules)
    causal_rule_ids: list[str]
    # All-tier HNSW top-K candidates + scores (for Arms 2, 3, 4)
    all_cand_ids: list[str]
    all_raw_sem: list[float]
    all_raw_graph: list[float]
    # Non-rule-tier HNSW top-K candidates + scores (for Arm 5)
    dyn_cand_ids: list[str]
    dyn_raw_sem: list[float]
    dyn_raw_graph: list[float]
    # PPR metadata & base retrieval latency
    zero_seed: bool
    ppr_pruned_bplan: bool
    base_hnsw_ms: float
    base_ppr_ms: float


@dataclass
class CachedDialogue:
    dialogue_id: str
    dataset: str
    cards_by_id: dict[str, MemoryCard]
    queries: list[CachedQueryRetrieval]


class _CachedCausalGraph(CausalConceptGraph):
    """Caches to_networkx() across consecutive queries when no new turns were ingested (bit-identical PPR)."""

    def __init__(self, min_cooccurrence: int = 1) -> None:
        super().__init__(min_cooccurrence=min_cooccurrence)
        self._nx_cache_turn_count: int = -1
        self._nx_cache_graph: Any = None

    def to_networkx(self) -> Any:
        if self._nx_cache_graph is None or self._nx_cache_turn_count != self._turn_count:
            self._nx_cache_graph = super().to_networkx()
            self._nx_cache_turn_count = self._turn_count
        return self._nx_cache_graph


def prepare_dialogue_cache(
    sample: DialogueBenchmarkSample,
    vec_map: dict[str, np.ndarray],
    tokenizer: TiktokenCounter,
    *,
    top_k: int = 50,
    ppr_pruning_mode: Literal["off", "auto", "always"] = "auto",
) -> CachedDialogue:
    """Compute causal cards, HNSW search, and Sparse PPR ONCE per query for a dialogue."""
    dim = next(iter(vec_map.values())).shape[0]
    turns_sorted = sorted(sample.turns, key=lambda t: (t.ts_hours, t.turn_index, t.turn_id))
    queries_sorted = sorted(sample.queries, key=lambda q: (q.query_ts_hours, q.turn_index, q.query_id))

    hnsw = CausalHNSWIndex(dim=dim, m=32, ef_construction=100, ef_search=64)
    graph = _CachedCausalGraph(min_cooccurrence=1)
    cards_by_id: dict[str, MemoryCard] = {}
    ingested_cards: list[MemoryCard] = []

    cursor = 0
    cached_queries: list[CachedQueryRetrieval] = []

    for q in queries_sorted:
        batch_cards: list[MemoryCard] = []
        batch_vecs: list[np.ndarray] = []
        batch_tidx: list[int] = []
        while cursor < len(turns_sorted):
            t = turns_sorted[cursor]
            if t.ts_hours < q.query_ts_hours and t.turn_index < q.turn_index:
                cls = classify_turn(t, use_nlp_models=False)
                ft = format_turn_text(t.speaker, t.text)
                card = MemoryCard(
                    card_id=f"card_{t.turn_id}",
                    dialogue_id=t.dialogue_id,
                    tier=cls.tier,
                    text=ft,
                    token_count=tokenizer.count_tokens(ft),
                    created_ts_hours=float(t.ts_hours),
                    last_access_ts_hours=float(t.ts_hours),
                    retrieval_count=0,
                    omega=float(cls.omega),
                    entities=cls.entities,
                    concept_roots=cls.concept_roots,
                    source_turn_ids=(t.turn_id,),
                    rule_prop=cls.rule_prop,
                    metadata={"turn_index": int(t.turn_index), "session_id": int(t.session_id)},
                )
                cards_by_id[card.card_id] = card
                ingested_cards.append(card)
                batch_cards.append(card)
                batch_vecs.append(vec_map[ft])
                batch_tidx.append(t.turn_index)
                graph.ingest_turn(t, cls.entities, cls.concept_roots)
                cursor += 1
            else:
                break

        if batch_cards:
            hnsw.add_cards(batch_cards, np.vstack(batch_vecs), turn_indices=batch_tidx)

        l_raw = sum(c.token_count for c in ingested_cards)
        if not ingested_cards:
            cached_queries.append(
                CachedQueryRetrieval(
                    query=q,
                    l_raw=0,
                    newest_first_ids=[],
                    causal_rule_ids=[],
                    all_cand_ids=[],
                    all_raw_sem=[],
                    all_raw_graph=[],
                    dyn_cand_ids=[],
                    dyn_raw_sem=[],
                    dyn_raw_graph=[],
                    zero_seed=True,
                    ppr_pruned_bplan=False,
                    base_hnsw_ms=0.0,
                    base_ppr_ms=0.0,
                )
            )
            continue

        newest_first_ids = [
            c.card_id
            for c in sorted(
                ingested_cards,
                key=lambda c: (c.created_ts_hours, int(c.metadata.get("turn_index", -1)), c.card_id),
                reverse=True,
            )
        ]
        causal_rule_ids = [c.card_id for c in ingested_cards if c.tier == MemoryTier.RULE]

        # HNSW search (all tiers + non-rule tiers)
        t_hnsw0 = time.perf_counter()
        q_vec = vec_map[q.text]
        all_hits = hnsw.search_causal(
            query_vector=q_vec,
            dialogue_id=q.dialogue_id,
            query_ts_hours=q.query_ts_hours,
            query_turn_index=q.turn_index,
            top_k=min(top_k, len(ingested_cards)),
            tiers=None,
        )
        all_cand_ids = [cid for cid, _ in all_hits]
        all_raw_sem = [score for _, score in all_hits]

        non_rule_count = len(ingested_cards) - len(causal_rule_ids)
        if non_rule_count > 0:
            if not causal_rule_ids:
                dyn_cand_ids = all_cand_ids
                dyn_raw_sem = all_raw_sem
            else:
                dyn_hits = hnsw.search_causal(
                    query_vector=q_vec,
                    dialogue_id=q.dialogue_id,
                    query_ts_hours=q.query_ts_hours,
                    query_turn_index=q.turn_index,
                    top_k=min(top_k, non_rule_count),
                    tiers=[MemoryTier.EPISODIC, MemoryTier.SEMANTIC],
                )
                dyn_cand_ids = [cid for cid, _ in dyn_hits]
                dyn_raw_sem = [score for _, score in dyn_hits]
        else:
            dyn_cand_ids = []
            dyn_raw_sem = []
        base_hnsw_ms = (time.perf_counter() - t_hnsw0) * 1000.0

        # Sparse PPR computed ONCE per query
        t_ppr0 = time.perf_counter()
        q_ent, q_roots = extract_entities_and_roots(q.text, language=q.language, use_nlp_models=False)
        ppr = graph.compute_ppr(
            [*q_ent, *q_roots],
            alpha_ppr=0.85,
            tol=1e-6,
            max_iter=150,
            pruning_mode=ppr_pruning_mode,
            query_ts_hours=q.query_ts_hours,
            strict_causal_assert=True,
        )
        union_ids = list(dict.fromkeys([*all_cand_ids, *dyn_cand_ids]))
        g_map = graph.score_cards([cards_by_id[cid] for cid in union_ids], ppr)
        all_raw_graph = [float(g_map.get(cid, 0.0)) for cid in all_cand_ids]
        dyn_raw_graph = [float(g_map.get(cid, 0.0)) for cid in dyn_cand_ids]
        base_ppr_ms = (time.perf_counter() - t_ppr0) * 1000.0

        cached_queries.append(
            CachedQueryRetrieval(
                query=q,
                l_raw=l_raw,
                newest_first_ids=newest_first_ids,
                causal_rule_ids=causal_rule_ids,
                all_cand_ids=all_cand_ids,
                all_raw_sem=all_raw_sem,
                all_raw_graph=all_raw_graph,
                dyn_cand_ids=dyn_cand_ids,
                dyn_raw_sem=dyn_raw_sem,
                dyn_raw_graph=dyn_raw_graph,
                zero_seed=ppr.zero_seed,
                ppr_pruned_bplan=ppr.pruned_bplan,
                base_hnsw_ms=base_hnsw_ms,
                base_ppr_ms=base_ppr_ms,
            )
        )

    return CachedDialogue(
        dialogue_id=sample.dialogue_id,
        dataset=sample.dataset,
        cards_by_id=cards_by_id,
        queries=cached_queries,
    )


def evaluate_cached_dialogue(
    cd: CachedDialogue,
    *,
    arm_id: Literal["arm1", "arm2", "arm3", "arm4", "arm5"],
    seed: int,
    budget_total: int,
    weights: tuple[float, float, float],
    s0_hours: float,
    beta: float,
    max_rule_tokens: int = 250,
    weight_mode: Literal["fixed", "critic", "entropy"] = "fixed",
) -> list[dict[str, Any]]:
    """Score and pack one CachedDialogue for a given (arm_id, seed, budget_total) with fresh Ebbinghaus state."""
    # Fresh per-dialogue Ebbinghaus (last_access_ts_hours, retrieval_count) state
    ebbinghaus_state: dict[str, tuple[float, int]] = {
        cid: (c.created_ts_hours, 0) for cid, c in cd.cards_by_id.items()
    }
    rows: list[dict[str, Any]] = []

    for cq in cd.queries:
        q = cq.query
        t0 = time.perf_counter()

        if cq.l_raw == 0:
            rows.append(
                {
                    "dialogue_id": cd.dialogue_id,
                    "dataset": cd.dataset,
                    "query_id": q.query_id,
                    "arm_id": arm_id,
                    "seed": seed,
                    "budget_total": budget_total,
                    "l_used": 0,
                    "l_raw": 0,
                    "budget_rule_used": 0,
                    "mrr": 0.0,
                    "recall_at_5": 0.0,
                    "tcr": 0.0,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "eta_sem": 0.0,
                    "eta_temp": 0.0,
                    "eta_graph": 0.0,
                    "zero_seed_fallback": False,
                    "ppr_pruned_bplan": False,
                    "top_card_ids": [],
                }
            )
            continue

        # Arm 1: Sliding Window FIFO
        if arm_id == "arm1":
            selected: list[MemoryCard] = []
            used = 0
            for cid in cq.newest_first_ids:
                c = cd.cards_by_id[cid]
                if used + c.token_count <= budget_total:
                    selected.append(c)
                    used += c.token_count
            assert used <= budget_total
            latency_ms = (time.perf_counter() - t0) * 1000.0
            ranked_turns = [c.source_turn_ids for c in selected]
            rows.append(
                {
                    "dialogue_id": cd.dialogue_id,
                    "dataset": cd.dataset,
                    "query_id": q.query_id,
                    "arm_id": "arm1",
                    "seed": seed,
                    "budget_total": budget_total,
                    "l_used": used,
                    "l_raw": cq.l_raw,
                    "budget_rule_used": 0,
                    "mrr": compute_mrr(ranked_turns, q.ground_truth_turn_ids),
                    "recall_at_5": compute_recall_at_k(ranked_turns, q.ground_truth_turn_ids, k=5),
                    "tcr": compute_tcr(used, cq.l_raw),
                    "latency_ms": latency_ms,
                    "eta_sem": 0.0,
                    "eta_temp": 0.0,
                    "eta_graph": 0.0,
                    "zero_seed_fallback": False,
                    "ppr_pruned_bplan": False,
                    "top_card_ids": [c.card_id for c in selected[:10]],
                }
            )
            continue

        enable_rule_tier = arm_id == "arm5"
        pinned_rules: list[MemoryCard] = []
        if enable_rule_tier and cq.causal_rule_ids:
            rule_cards = [cd.cards_by_id[cid] for cid in cq.causal_rule_ids]
            pinned_rules = resolve_active_rules(
                rule_cards, max_rule_tokens=min(max_rule_tokens, budget_total)
            )

        budget_rule_used, budget_dyn_cap = allocate_budgets(
            total_budget=budget_total,
            pinned_rules=pinned_rules,
            enable_rule_tier=enable_rule_tier,
            max_rule_tokens=max_rule_tokens,
        )

        if enable_rule_tier:
            cand_ids = cq.dyn_cand_ids
            raw_sem = cq.dyn_raw_sem
            raw_graph = cq.dyn_raw_graph
        else:
            cand_ids = cq.all_cand_ids
            raw_sem = cq.all_raw_sem
            raw_graph = cq.all_raw_graph

        selected_dyn: list[MemoryCard] = []
        breakdowns = []

        if cand_ids and budget_dyn_cap > 0:
            if arm_id in ("arm4", "arm5"):
                temp_scores: list[float] = []
                for cid in cand_ids:
                    c = cd.cards_by_id[cid]
                    last_ts, n_ret = ebbinghaus_state[cid]
                    dt = max(0.0, q.query_ts_hours - last_ts)
                    stab = s0_hours * (1.0 + beta * math.log1p(n_ret)) * c.omega
                    temp_scores.append(math.exp(-dt / stab))
            else:
                temp_scores = [0.0] * len(cand_ids)

            use_graph = arm_id in ("arm3", "arm4", "arm5")
            graph_vals = raw_graph if use_graph else [0.0] * len(cand_ids)
            z_seed = cq.zero_seed if use_graph else False

            if weight_mode in ("critic", "entropy") and arm_id in ("arm4", "arm5"):
                c_sem_n = normalize_semantic_scores(raw_sem)
                c_graph_n = normalize_graph_scores(graph_vals, zero_seed=z_seed)
                eff_w = compute_critic_entropy_weights(
                    c_sem_n, temp_scores, c_graph_n, method=weight_mode, zero_seed=z_seed
                )
            elif arm_id == "arm2":
                eff_w = (1.0, 0.0, 0.0)
            else:
                eff_w = weights

            breakdowns = score_candidates_mcdm(
                card_ids=cand_ids,
                raw_sem_scores=raw_sem,
                temp_scores=temp_scores,
                raw_graph_scores=graph_vals,
                weights=eff_w,
                zero_seed=z_seed,
            )
            ranked_cards = [cd.cards_by_id[b.card_id] for b in breakdowns]
            selected_dyn = pack_dynamic_budget(
                ranked_cards, budget_dyn_cap, exclude_rule_tier=enable_rule_tier
            )

            if arm_id in ("arm4", "arm5"):
                for sc in selected_dyn:
                    _, n_ret = ebbinghaus_state[sc.card_id]
                    ebbinghaus_state[sc.card_id] = (q.query_ts_hours, n_ret + 1)

        budget_dyn_used = sum(c.token_count for c in selected_dyn)
        l_used = budget_rule_used + budget_dyn_used
        assert l_used <= budget_total, f"Budget overflow: {l_used} > {budget_total}"
        assert budget_rule_used <= max_rule_tokens

        gate_ms = (time.perf_counter() - t0) * 1000.0
        total_latency_ms = gate_ms + cq.base_hnsw_ms + (cq.base_ppr_ms if arm_id in ("arm3", "arm4", "arm5") else 0.0)

        b_map = {b.card_id: b for b in breakdowns}
        if enable_rule_tier and pinned_rules:
            # Rank combined retrieved set (pinned_rules U selected_dyn) by query relevance
            # so unrelated hard-pinned rules do not artificially demote #1 dynamic factual hits,
            # while relevant pinned rules (e.g., TR-Rules) rank at the top.
            all_sem_map = dict(zip(cq.all_cand_ids, cq.all_raw_sem))
            all_graph_map = dict(zip(cq.all_cand_ids, cq.all_raw_graph))
            combined_unique = list({c.card_id: c for c in (pinned_rules + selected_dyn)}.values())
            comb_ids = [c.card_id for c in combined_unique]
            comb_sem = [float(all_sem_map.get(cid, 0.0)) for cid in comb_ids]
            comb_graph = [float(all_graph_map.get(cid, 0.0)) for cid in comb_ids]
            comb_temp = []
            for cid in comb_ids:
                c = cd.cards_by_id[cid]
                last_ts, n_ret = ebbinghaus_state[cid]
                dt = max(0.0, q.query_ts_hours - last_ts)
                stab = s0_hours * (1.0 + beta * math.log1p(n_ret)) * c.omega
                comb_temp.append(math.exp(-dt / stab))
            comb_bd = score_candidates_mcdm(
                card_ids=comb_ids,
                raw_sem_scores=comb_sem,
                temp_scores=comb_temp,
                raw_graph_scores=comb_graph,
                weights=weights,
                zero_seed=cq.zero_seed,
            )
            combined_cards = [cd.cards_by_id[b.card_id] for b in comb_bd]
        else:
            combined_cards = pinned_rules + selected_dyn
        ranked_turns = [c.source_turn_ids for c in combined_cards]

        sel_b = [b_map[c.card_id] for c in selected_dyn if c.card_id in b_map]
        if sel_b:
            eta_sem = float(sum(b.eta_sem for b in sel_b) / len(sel_b))
            eta_temp = float(sum(b.eta_temp for b in sel_b) / len(sel_b))
            eta_graph = float(sum(b.eta_graph for b in sel_b) / len(sel_b))
        else:
            eta_sem = eta_temp = eta_graph = 0.0

        rows.append(
            {
                "dialogue_id": cd.dialogue_id,
                "dataset": cd.dataset,
                "query_id": q.query_id,
                "arm_id": arm_id,
                "seed": seed,
                "budget_total": budget_total,
                "l_used": l_used,
                "l_raw": cq.l_raw,
                "budget_rule_used": budget_rule_used,
                "mrr": compute_mrr(ranked_turns, q.ground_truth_turn_ids),
                "recall_at_5": compute_recall_at_k(ranked_turns, q.ground_truth_turn_ids, k=5),
                "tcr": compute_tcr(l_used, cq.l_raw),
                "latency_ms": total_latency_ms,
                "eta_sem": eta_sem,
                "eta_temp": eta_temp,
                "eta_graph": eta_graph,
                "zero_seed_fallback": cq.zero_seed if arm_id in ("arm3", "arm4", "arm5") else False,
                "ppr_pruned_bplan": cq.ppr_pruned_bplan if arm_id in ("arm3", "arm4", "arm5") else False,
                "top_card_ids": [c.card_id for c in combined_cards[:10]],
            }
        )
    return rows


def run_r2_ppr_benchmark(
    locomo_samples: list[DialogueBenchmarkSample],
    vec_map: dict[str, np.ndarray],
    tokenizer: TiktokenCounter,
    frozen: dict[str, Any],
) -> dict[str, Any]:
    """Risk R2 Benchmark: Full sparse CSR PPR vs 2-stage ego-graph (r=2, max 100 nodes) on LoCoMo long graphs."""
    w = (frozen["arm4_arm5"]["w1"], frozen["arm4_arm5"]["w2"], frozen["arm4_arm5"]["w3"])
    s0 = float(frozen["arm4_arm5"]["s0_hours"])
    beta = float(frozen["arm4_arm5"]["beta"])

    # Evaluate on the final 10 long-horizon queries of each LoCoMo test dialogue (80 queries on full graphs)
    sub_samples = []
    for s in locomo_samples:
        qs = sorted(s.queries, key=lambda q: (q.query_ts_hours, q.turn_index, q.query_id))[-10:]
        sub_samples.append(
            DialogueBenchmarkSample(
                dialogue_id=s.dialogue_id,
                dataset=s.dataset,
                split=s.split,
                language=s.language,
                turns=s.turns,
                queries=qs,
            )
        )

    mode_stats: dict[str, Any] = {}
    for mode in ("off", "always"):
        ppr_latencies: list[float] = []
        active_nodes: list[int] = []
        full_nodes: list[int] = []
        mrrs: list[float] = []
        recalls: list[float] = []

        for sample in sub_samples:
            cd = prepare_dialogue_cache(
                sample, vec_map, tokenizer, ppr_pruning_mode=mode  # type: ignore[arg-type]
            )
            rows = evaluate_cached_dialogue(
                cd, arm_id="arm5", seed=42, budget_total=1000, weights=w, s0_hours=s0, beta=beta
            )
            mrrs.append(sum(r["mrr"] for r in rows) / len(rows))
            recalls.append(sum(r["recall_at_5"] for r in rows) / len(rows))

            # Direct PPR timing on full dialogue graph across the sampled long-horizon queries
            graph = _CachedCausalGraph(min_cooccurrence=1)
            turns_sorted = sorted(sample.turns, key=lambda t: (t.ts_hours, t.turn_index, t.turn_id))
            last_q = sample.queries[-1]
            for t in turns_sorted:
                if t.ts_hours < last_q.query_ts_hours and t.turn_index < last_q.turn_index:
                    cls = classify_turn(t, use_nlp_models=False)
                    graph.ingest_turn(t, cls.entities, cls.concept_roots)
            q_ent, q_roots = extract_entities_and_roots(last_q.text, language=last_q.language, use_nlp_models=False)
            ppr_res = graph.compute_ppr(
                [*q_ent, *q_roots],
                alpha_ppr=0.85,
                tol=1e-6,
                max_iter=150,
                pruning_mode=mode,  # type: ignore[arg-type]
                query_ts_hours=last_q.query_ts_hours,
                strict_causal_assert=True,
            )
            ppr_latencies.append(ppr_res.latency_ms)
            active_nodes.append(ppr_res.active_node_count)
            full_nodes.append(ppr_res.full_node_count)

        mode_stats[mode] = {
            "pruning_mode": mode,
            "num_dialogues": len(sub_samples),
            "queries_per_dialogue": 10,
            "mean_full_nodes": float(np.mean(full_nodes)),
            "mean_active_nodes": float(np.mean(active_nodes)),
            "mean_ppr_latency_ms": float(np.mean(ppr_latencies)),
            "p95_ppr_latency_ms": float(np.percentile(ppr_latencies, 95)),
            "mean_dialogue_mrr": float(np.mean(mrrs)),
            "mean_dialogue_recall_at_5": float(np.mean(recalls)),
        }

    return {
        "benchmark": "R2_PPR_2Stage_EgoGraph_Pruning",
        "dataset": "locomo_test",
        "full_sparse_ppr": mode_stats["off"],
        "ego_graph_pruned_r2_max100": mode_stats["always"],
        "speedup_ratio": (
            mode_stats["off"]["mean_ppr_latency_ms"] / max(mode_stats["always"]["mean_ppr_latency_ms"], 1e-6)
        ),
        "mrr_delta_pruned_minus_full": (
            mode_stats["always"]["mean_dialogue_mrr"] - mode_stats["off"]["mean_dialogue_mrr"]
        ),
    }


def run_r3_generalization_benchmark(
    locomo_cached: list[CachedDialogue],
    frozen: dict[str, Any],
) -> dict[str, Any]:
    """Risk R3 Benchmark: MSC-only vs Joint vs CRITIC vs Entropy weights on LoCoMo hold-out test."""
    configs: list[tuple[str, tuple[float, float, float], float, float, Literal["fixed", "critic", "entropy"]]] = [
        (
            "msc_calibrated_transfer",
            (frozen["msc_only_r3"]["w1"], frozen["msc_only_r3"]["w2"], frozen["msc_only_r3"]["w3"]),
            float(frozen["msc_only_r3"]["s0_hours"]),
            float(frozen["msc_only_r3"]["beta"]),
            "fixed",
        ),
        (
            "joint_val_calibrated",
            (frozen["arm4_arm5"]["w1"], frozen["arm4_arm5"]["w2"], frozen["arm4_arm5"]["w3"]),
            float(frozen["arm4_arm5"]["s0_hours"]),
            float(frozen["arm4_arm5"]["beta"]),
            "fixed",
        ),
        (
            "critic_dynamic_bplan",
            (frozen["arm4_arm5"]["w1"], frozen["arm4_arm5"]["w2"], frozen["arm4_arm5"]["w3"]),
            float(frozen["arm4_arm5"]["s0_hours"]),
            float(frozen["arm4_arm5"]["beta"]),
            "critic",
        ),
        (
            "entropy_dynamic_bplan",
            (frozen["arm4_arm5"]["w1"], frozen["arm4_arm5"]["w2"], frozen["arm4_arm5"]["w3"]),
            float(frozen["arm4_arm5"]["s0_hours"]),
            float(frozen["arm4_arm5"]["beta"]),
            "entropy",
        ),
    ]

    results: dict[str, Any] = {}
    for name, w, s0, beta, wmode in configs:
        dlg_mrrs: list[float] = []
        dlg_recalls: list[float] = []
        dlg_tcrs: list[float] = []
        for cd in locomo_cached:
            rows = evaluate_cached_dialogue(
                cd, arm_id="arm5", seed=42, budget_total=1000, weights=w, s0_hours=s0, beta=beta, weight_mode=wmode
            )
            dlg_mrrs.append(sum(r["mrr"] for r in rows) / len(rows))
            dlg_recalls.append(sum(r["recall_at_5"] for r in rows) / len(rows))
            dlg_tcrs.append(sum(r["tcr"] for r in rows) / len(rows))
        results[name] = {
            "weight_mode": wmode,
            "weights": list(w),
            "s0_hours": s0,
            "beta": beta,
            "num_dialogues": len(locomo_cached),
            "mean_dialogue_mrr": float(np.mean(dlg_mrrs)),
            "mean_dialogue_recall_at_5": float(np.mean(dlg_recalls)),
            "mean_dialogue_tcr": float(np.mean(dlg_tcrs)),
        }

    return {
        "benchmark": "R3_CrossDataset_Generalization_MSC_to_LoCoMo",
        "target_dataset": "locomo_test",
        "methods": results,
    }


def main() -> None:
    RAW_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    test_samples = load_test_samples()
    vec_map = load_cached_vectors(test_samples)
    tokenizer = TiktokenCounter("cl100k_base")

    w_full = (frozen["arm4_arm5"]["w1"], frozen["arm4_arm5"]["w2"], frozen["arm4_arm5"]["w3"])
    s0_full = float(frozen["arm4_arm5"]["s0_hours"])
    beta_full = float(frozen["arm4_arm5"]["beta"])
    w_arm3 = (frozen["arm3_graph_only"]["w1"], 0.0, frozen["arm3_graph_only"]["w3"])

    # Step 1: Load or prepare causal (HNSW, PPR) cache ONCE for all 464 test dialogues
    t_prep = time.perf_counter()
    cache_pkl = CACHE_DIR / "test_retrieval_cache.pkl"
    if cache_pkl.exists():
        with cache_pkl.open("rb") as pfh:
            cached_dialogues: list[CachedDialogue] = pickle.load(pfh)
        print(
            f"[ablation] Loaded {len(cached_dialogues)} cached test dialogues from {cache_pkl} ({time.perf_counter() - t_prep:.1f}s)",
            flush=True,
        )
    else:
        cached_dialogues = []
        for idx, sample in enumerate(test_samples, start=1):
            cached_dialogues.append(prepare_dialogue_cache(sample, vec_map, tokenizer))
            if idx % 100 == 0 or idx == len(test_samples):
                print(
                    f"[ablation] Prepared {idx}/{len(test_samples)} test dialogues ({time.perf_counter() - t_prep:.1f}s)",
                    flush=True,
                )
        with cache_pkl.open("wb") as pfh:
            pickle.dump(cached_dialogues, pfh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[ablation] Saved retrieval cache to {cache_pkl} ({time.perf_counter() - t_prep:.1f}s)", flush=True)

    # Step 2: Score all 5 arms x 3 seeds from cache
    out_path = RAW_LOGS_DIR / "retrieval_ablation_test.jsonl"
    t0 = time.perf_counter()
    total_rows = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for seed in SEEDS:
            for arm_id in ARMS:
                arm_t0 = time.perf_counter()
                w = w_arm3 if arm_id == "arm3" else w_full
                arm_mrrs: list[float] = []
                arm_tcrs: list[float] = []
                for cd in cached_dialogues:
                    rows = evaluate_cached_dialogue(
                        cd,
                        arm_id=arm_id,
                        seed=seed,
                        budget_total=1000,
                        weights=w,
                        s0_hours=s0_full,
                        beta=beta_full,
                    )
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total_rows += len(rows)
                    if rows:
                        arm_mrrs.append(sum(r["mrr"] for r in rows) / len(rows))
                        arm_tcrs.append(sum(r["tcr"] for r in rows) / len(rows))
                print(
                    f"[ablation] seed={seed} arm={arm_id} "
                    f"dlg_MRR={np.mean(arm_mrrs):.4f} dlg_TCR={np.mean(arm_tcrs):.4f} "
                    f"({time.perf_counter() - arm_t0:.2f}s)",
                    flush=True,
                )

    print(
        f"[ablation] Wrote {total_rows} rows to {out_path} in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    # Step 3: Risk R2 & R3 benchmarks on LoCoMo hold-out test
    locomo_test = [s for s in test_samples if s.dataset == "locomo"]
    r2 = run_r2_ppr_benchmark(locomo_test, vec_map, tokenizer, frozen)
    (RAW_LOGS_DIR / "r2_ppr_benchmark.json").write_text(
        json.dumps(r2, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[R2] Saved r2_ppr_benchmark.json (speedup={r2['speedup_ratio']:.2f}x)", flush=True)

    locomo_cached = [cd for cd in cached_dialogues if cd.dataset == "locomo"]
    r3 = run_r3_generalization_benchmark(locomo_cached, frozen)
    (RAW_LOGS_DIR / "r3_generalization_benchmark.json").write_text(
        json.dumps(r3, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[R3] Saved r3_generalization_benchmark.json", flush=True)


if __name__ == "__main__":
    main()
