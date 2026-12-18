"""Phase 3A Step 1-2: Pre-encode all corpus texts with BAAI/bge-m3 (FP16 CUDA) and run Val-only Optuna TPE calibration."""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from exomind.cognitive.causal_graph import CausalConceptGraph
from exomind.cognitive.ebbinghaus import (
    compute_card_retention,
    maybe_consolidate_to_semantic,
    reinforce_card,
)
from exomind.cognitive.importance import classify_turn, extract_entities_and_roots
from exomind.contracts import CausalQuery, DialogueBenchmarkSample, MemoryCard, MemoryTier
from exomind.datasets.splitter import load_processed_samples
from exomind.embeddings.bge_m3 import BGEM3Encoder, EmbeddingCache, text_sha256
from exomind.eval.metrics import compute_mrr
from exomind.gating.budget import allocate_budgets, pack_dynamic_budget, resolve_active_rules
from exomind.gating.calibration import calibrate_mcdm_optuna
from exomind.gating.mcdm import score_candidates_mcdm
from exomind.storage.hnsw_index import CausalHNSWIndex
from exomind.tokenization import TiktokenCounter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DB_NAME = "bge_m3_embeddings.sqlite"
MODEL_NAME = "BAAI/bge-m3"
CALIBRATION_DIR = PROJECT_ROOT / "results" / "calibration"


def format_turn_text(speaker: str, text: str) -> str:
    return f"{speaker}: {text}".strip()


def load_all_splits() -> tuple[list[DialogueBenchmarkSample], list[DialogueBenchmarkSample]]:
    val_samples: list[DialogueBenchmarkSample] = []
    test_samples: list[DialogueBenchmarkSample] = []
    for ds in ("msc", "locomo", "tr_rules"):
        val_samples.extend(load_processed_samples(DATA_PROCESSED / f"{ds}_val.jsonl"))
        test_samples.extend(load_processed_samples(DATA_PROCESSED / f"{ds}_test.jsonl"))
    assert all(s.split == "val" for s in val_samples), "Non-val sample found in val split!"
    assert all(s.split == "test" for s in test_samples), "Non-test sample found in test split!"
    val_ids = {s.dialogue_id for s in val_samples}
    test_ids = {s.dialogue_id for s in test_samples}
    assert val_ids.isdisjoint(test_ids), "Val/Test dialogue_id leakage detected!"
    return val_samples, test_samples


def _ollama_has_model(model_name: str, base_url: str = "http://127.0.0.1:11434") -> bool:
    import requests

    try:
        r = requests.get(f"{base_url}/api/tags", timeout=5)
        r.raise_for_status()
        names = [str(m.get("name", "")) for m in r.json().get("models", [])]
        return any(n == model_name or n.startswith(f"{model_name}:") for n in names)
    except Exception:
        return False


def _encode_via_ollama_bge_m3(
    texts: list[str],
    *,
    batch_size: int = 128,
    base_url: str = "http://127.0.0.1:11434",
) -> np.ndarray:
    import requests
    from exomind.embeddings.bge_m3 import l2_normalize

    out_chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        # Truncate very long strings safely for bge-m3 context
        safe_batch = [t[:2000] if len(t) > 2000 else t for t in batch]
        resp = requests.post(
            f"{base_url}/api/embed",
            json={"model": "bge-m3", "input": safe_batch, "truncate": True},
            timeout=300,
        )
        resp.raise_for_status()
        embs = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        out_chunks.append(l2_normalize(embs))
    return np.vstack(out_chunks)


def preencode_corpus_bge_m3(
    samples: list[DialogueBenchmarkSample],
    *,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Pre-encode all unique turn and query texts using real BAAI/bge-m3 FP16 on CUDA into SQLite cache."""
    assert torch.cuda.is_available(), "CUDA GPU is required for BAAI/bge-m3 FP16 encoding!"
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

    print(f"[bge-m3] Unique texts across corpus: {len(unique_texts)}", flush=True)
    cache = EmbeddingCache(CACHE_DIR, db_filename=CACHE_DB_NAME)
    keys = [text_sha256(MODEL_NAME, t) for t in unique_texts]
    cached = cache.get_many(keys)
    missing_texts = [t for t, k in zip(unique_texts, keys) if k not in cached]
    missing_keys = [k for k in keys if k not in cached]
    print(f"[bge-m3] Cache hits: {len(cached)}, missing to encode on CUDA: {len(missing_texts)}", flush=True)

    if missing_texts:
        t0 = time.perf_counter()
        use_ollama = _ollama_has_model("bge-m3")
        if use_ollama:
            print("[bge-m3] Using local Ollama CUDA `bge-m3` (/api/embed) FP16 batch encoder.", flush=True)
            chunk_size = 2048
            for start in range(0, len(missing_texts), chunk_size):
                end = min(start + chunk_size, len(missing_texts))
                vecs = _encode_via_ollama_bge_m3(missing_texts[start:end], batch_size=128)
                to_put = {missing_keys[start + i]: vecs[i] for i in range(end - start)}
                cache.put_many(to_put)
                cached.update(to_put)
                elapsed = time.perf_counter() - t0
                print(f"[bge-m3] Encoded {end}/{len(missing_texts)} ({elapsed:.1f}s)", flush=True)
            # Release Ollama VRAM immediately
            import requests

            try:
                requests.post(
                    "http://127.0.0.1:11434/api/embed",
                    json={"model": "bge-m3", "input": "done", "keep_alive": 0},
                    timeout=30,
                )
            except Exception:
                pass
        else:
            local_model_dir = CACHE_DIR / "models" / "bge-m3"
            load_target = str(local_model_dir) if (local_model_dir / "pytorch_model.bin").exists() else MODEL_NAME
            encoder = BGEM3Encoder(
                model_name=load_target,
                device="cuda",
                use_fp16=True,
                batch_size=batch_size,
                max_length=512,
                cache_dir=None,
            )
            chunk_size = 2048
            for start in range(0, len(missing_texts), chunk_size):
                end = min(start + chunk_size, len(missing_texts))
                vecs = encoder.encode(missing_texts[start:end], batch_size=batch_size)
                to_put = {missing_keys[start + i]: vecs[i] for i in range(end - start)}
                cache.put_many(to_put)
                cached.update(to_put)
                elapsed = time.perf_counter() - t0
                print(f"[bge-m3] Encoded {end}/{len(missing_texts)} ({elapsed:.1f}s)", flush=True)
            del encoder
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[bge-m3] Encoding complete in {time.perf_counter() - t0:.1f}s; CUDA cache cleared.", flush=True)

    return {t: cached[k] for t, k in zip(unique_texts, keys)}


@dataclass
class PreparedQuery:
    query: CausalQuery
    candidate_ids: list[str]
    raw_sem: list[float]
    raw_graph: list[float]
    zero_seed: bool
    pinned_rule_ids: list[str]
    budget_rule_used: int
    budget_dyn_cap: int


@dataclass
class PreparedDialogue:
    dialogue_id: str
    dataset: str
    cards_by_id: dict[str, MemoryCard]
    queries: list[PreparedQuery]


def prepare_val_dialogues(
    val_samples: list[DialogueBenchmarkSample],
    vec_map: dict[str, np.ndarray],
    *,
    budget_total: int = 1000,
    max_rule_tokens: int = 250,
    top_k: int = 50,
) -> list[PreparedDialogue]:
    """Pre-compute causal cards, HNSW semantic scores, and PPR graph scores on Validation split."""
    tokenizer = TiktokenCounter("cl100k_base")
    dim = next(iter(vec_map.values())).shape[0]
    prepared: list[PreparedDialogue] = []

    for sample in val_samples:
        turns_sorted = sorted(sample.turns, key=lambda t: (t.ts_hours, t.turn_index, t.turn_id))
        queries_sorted = sorted(sample.queries, key=lambda q: (q.query_ts_hours, q.turn_index, q.query_id))

        hnsw = CausalHNSWIndex(dim=dim, m=32, ef_construction=100, ef_search=64)
        graph = CausalConceptGraph(min_cooccurrence=1)
        cards_by_id: dict[str, MemoryCard] = {}
        ingested_cards: list[MemoryCard] = []

        cursor = 0
        prep_queries: list[PreparedQuery] = []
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

            if not ingested_cards:
                continue

            # Rule tier resolution for Arm 5 calibration awareness
            rule_cards = [c for c in ingested_cards if c.tier == MemoryTier.RULE]
            pinned = resolve_active_rules(rule_cards, max_rule_tokens=min(max_rule_tokens, budget_total))
            b_rule_used, b_dyn_cap = allocate_budgets(
                total_budget=budget_total,
                pinned_rules=pinned,
                enable_rule_tier=True,
                max_rule_tokens=max_rule_tokens,
            )

            # All causal cards (for Arm 3/4) — we evaluate Arm 4 (B_rule=0) on all causal cards
            q_vec = vec_map[q.text]
            hits = hnsw.search_causal(
                query_vector=q_vec,
                dialogue_id=q.dialogue_id,
                query_ts_hours=q.query_ts_hours,
                query_turn_index=q.turn_index,
                top_k=min(top_k, len(ingested_cards)),
            )
            cand_ids = [cid for cid, _ in hits]
            raw_sem = [score for _, score in hits]
            cand_cards = [cards_by_id[cid] for cid in cand_ids]

            q_ent, q_roots = extract_entities_and_roots(q.text, language=q.language, use_nlp_models=False)
            ppr = graph.compute_ppr(
                [*q_ent, *q_roots],
                alpha_ppr=0.85,
                tol=1e-6,
                max_iter=150,
                pruning_mode="auto",
                query_ts_hours=q.query_ts_hours,
                strict_causal_assert=True,
            )
            g_map = graph.score_cards(cand_cards, ppr)
            raw_graph = [float(g_map.get(cid, 0.0)) for cid in cand_ids]

            prep_queries.append(
                PreparedQuery(
                    query=q,
                    candidate_ids=cand_ids,
                    raw_sem=raw_sem,
                    raw_graph=raw_graph,
                    zero_seed=ppr.zero_seed,
                    pinned_rule_ids=[c.card_id for c in pinned],
                    budget_rule_used=b_rule_used,
                    budget_dyn_cap=b_dyn_cap,
                )
            )

        prepared.append(
            PreparedDialogue(
                dialogue_id=sample.dialogue_id,
                dataset=sample.dataset,
                cards_by_id=cards_by_id,
                queries=prep_queries,
            )
        )
    return prepared


def evaluate_val_params(
    prepared_dialogues: list[PreparedDialogue],
    params: dict[str, float],
    *,
    arm_mode: str = "full",
    budget_total: int = 1000,
) -> float:
    """Evaluate conversation-level mean MRR on prepared Validation dialogues."""
    w = (float(params["w1"]), float(params["w2"]), float(params["w3"]))
    s0 = float(params["s0_hours"])
    beta = float(params["beta"])

    dialogue_mrrs: list[float] = []
    for pd in prepared_dialogues:
        if not pd.queries:
            continue
        # Fresh per-dialogue retrieval_count and last_access_ts_hours state
        state_access: dict[str, tuple[float, int]] = {
            cid: (c.created_ts_hours, 0) for cid, c in pd.cards_by_id.items()
        }
        q_mrrs: list[float] = []
        for pq in pd.queries:
            if not pq.candidate_ids:
                q_mrrs.append(0.0)
                continue
            if arm_mode == "full":
                temp_scores: list[float] = []
                for cid in pq.candidate_ids:
                    c = pd.cards_by_id[cid]
                    last_ts, n_ret = state_access[cid]
                    dt = max(0.0, pq.query.query_ts_hours - last_ts)
                    stab = s0 * (1.0 + beta * math.log1p(n_ret)) * c.omega
                    temp_scores.append(math.exp(-dt / stab))
            else:
                temp_scores = [0.0] * len(pq.candidate_ids)

            breakdowns = score_candidates_mcdm(
                card_ids=pq.candidate_ids,
                raw_sem_scores=pq.raw_sem,
                temp_scores=temp_scores,
                raw_graph_scores=pq.raw_graph,
                weights=w,
                zero_seed=pq.zero_seed,
            )
            ranked_cards = [pd.cards_by_id[b.card_id] for b in breakdowns]
            selected = pack_dynamic_budget(ranked_cards, budget_total, exclude_rule_tier=False)

            if arm_mode == "full":
                for sc in selected:
                    _, n_ret = state_access[sc.card_id]
                    state_access[sc.card_id] = (pq.query.query_ts_hours, n_ret + 1)

            ranked_turn_ids = [c.source_turn_ids for c in selected]
            q_mrrs.append(compute_mrr(ranked_turn_ids, pq.query.ground_truth_turn_ids))

        if q_mrrs:
            dialogue_mrrs.append(sum(q_mrrs) / len(q_mrrs))

    return float(sum(dialogue_mrrs) / len(dialogue_mrrs)) if dialogue_mrrs else 0.0


def main() -> None:
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    val_samples, test_samples = load_all_splits()
    print(f"[cal] Loaded {len(val_samples)} val dialogues and {len(test_samples)} test dialogues.", flush=True)

    # Step 1: Pre-encode all unique texts across corpus into bge_m3_embeddings.sqlite
    vec_map = preencode_corpus_bge_m3(val_samples + test_samples, batch_size=64)

    # Step 2: Prepare ONLY Validation split for Optuna (strictly zero test access!)
    t0 = time.perf_counter()
    val_prepared = prepare_val_dialogues(val_samples, vec_map)
    msc_val_prepared = [d for d in val_prepared if d.dataset == "msc"]
    print(
        f"[cal] Prepared {len(val_prepared)} val dialogues "
        f"({sum(len(d.queries) for d in val_prepared)} val queries) in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    # Full joint calibration (Arms 4 & 5)
    t_opt = time.perf_counter()
    res_full = calibrate_mcdm_optuna(
        lambda p: evaluate_val_params(val_prepared, p, arm_mode="full"),
        split="val",
        n_trials=50,
        seed=42,
        step=0.05,
        arm_mode="full",
    )
    print(
        f"[cal] Full (Arms 4/5) best val MRR={res_full['best_value']:.4f} "
        f"params={res_full['best_params']} ({time.perf_counter() - t_opt:.1f}s)",
        flush=True,
    )

    # Graph-only calibration (Arm 3: w2=0)
    t_opt3 = time.perf_counter()
    res_graph = calibrate_mcdm_optuna(
        lambda p: evaluate_val_params(val_prepared, p, arm_mode="graph_only"),
        split="val",
        n_trials=50,
        seed=42,
        step=0.05,
        arm_mode="graph_only",
    )
    print(
        f"[cal] Graph-only (Arm 3) best val MRR={res_graph['best_value']:.4f} "
        f"params={res_graph['best_params']} ({time.perf_counter() - t_opt3:.1f}s)",
        flush=True,
    )

    # MSC-only calibration (for Risk R3 Cross-Dataset Generalization on LoCoMo)
    res_msc_only = calibrate_mcdm_optuna(
        lambda p: evaluate_val_params(msc_val_prepared, p, arm_mode="full"),
        split="val",
        n_trials=50,
        seed=42,
        step=0.05,
        arm_mode="full",
    )
    print(
        f"[cal] MSC-only (Risk R3) best val MRR={res_msc_only['best_value']:.4f} "
        f"params={res_msc_only['best_params']}",
        flush=True,
    )

    frozen = {
        "split": "val",
        "seed": 42,
        "n_trials": 50,
        "step": 0.05,
        "embedding_model": MODEL_NAME,
        "val_dialogue_count": len(val_prepared),
        "val_query_count": sum(len(d.queries) for d in val_prepared),
        "arm4_arm5": {
            "best_val_mrr": res_full["best_value"],
            **res_full["best_params"],
        },
        "arm3_graph_only": {
            "best_val_mrr": res_graph["best_value"],
            **res_graph["best_params"],
        },
        "msc_only_r3": {
            "best_val_mrr": res_msc_only["best_value"],
            **res_msc_only["best_params"],
        },
    }
    (CALIBRATION_DIR / "frozen_params.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    trials_out = {
        "arm4_arm5": res_full["trials"],
        "arm3_graph_only": res_graph["trials"],
        "msc_only_r3": res_msc_only["trials"],
    }
    (CALIBRATION_DIR / "optuna_trials.json").write_text(
        json.dumps(trials_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[cal] Saved frozen_params.json and optuna_trials.json to {CALIBRATION_DIR}", flush=True)


if __name__ == "__main__":
    main()
