"""Unified 5-arm ExoMind memory pipeline (Arms 1-5) with strict causal enforcement."""

from __future__ import annotations

import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np

from exomind.cognitive.causal_graph import CausalConceptGraph
from exomind.cognitive.ebbinghaus import (
    compute_card_retention,
    maybe_consolidate_to_semantic,
    reinforce_card,
)
from exomind.cognitive.importance import classify_turn, extract_entities_and_roots
from exomind.config import ExoMindConfig
from exomind.contracts import (
    CausalQuery,
    ContradictionCheckResult,
    DialogueBenchmarkSample,
    DialogueTurn,
    GateDecision,
    MCDMScoreBreakdown,
    MemoryCard,
    MemoryTier,
)
from exomind.embeddings.bge_m3 import BGEM3Encoder, EmbeddingProvider, HashEmbeddingProvider
from exomind.gating.budget import (
    DEFAULT_MAX_RULE_TOKENS,
    allocate_budgets,
    pack_dynamic_budget,
    resolve_active_rules,
)
from exomind.gating.contradiction import enforce_rules_with_single_pass_regen
from exomind.gating.llm_backends import LLMBackend
from exomind.gating.mcdm import (
    compute_critic_entropy_weights,
    normalize_graph_scores,
    normalize_semantic_scores,
    score_candidates_mcdm,
)
from exomind.storage.hnsw_index import CausalHNSWIndex
from exomind.storage.markdown_cards import MarkdownCardStore
from exomind.storage.sqlite_fts import SQLiteFTSStore
from exomind.tokenization import TiktokenCounter, TokenizerProtocol

ArmId = Literal["arm1", "arm2", "arm3", "arm4", "arm5"]
WeightMode = Literal["fixed", "critic", "entropy"]


@dataclass
class PipelineQueryResult:
    """Combined gating + optional LLM generation + contradiction-check output for one query."""

    query_id: str
    dialogue_id: str
    decision: GateDecision
    system_prompt: str
    user_prompt: str
    response: str | None = None
    contradiction: ContradictionCheckResult | None = None
    llm_latency_ms: float = 0.0


class ExoMindPipeline:
    """End-to-end ExoMind pipeline supporting all 5 orthogonal experimental arms."""

    def __init__(
        self,
        config: ExoMindConfig | None = None,
        *,
        embedder: EmbeddingProvider | None = None,
        tokenizer: TokenizerProtocol | None = None,
        store_dir: Path | str | None = None,
        use_nlp_models: bool = True,
        ppr_pruning_mode: Literal["off", "auto", "always"] = "auto",
        weight_mode: WeightMode = "fixed",
        persist_markdown: bool = False,
        s0_hours: float | None = None,
        beta: float | None = None,
        weights: tuple[float, float, float] | None = None,
    ) -> None:
        self.config = config or ExoMindConfig()
        self.tokenizer: TokenizerProtocol = tokenizer or TiktokenCounter(self.config.tokenizer_encoding)
        self.use_nlp_models = use_nlp_models
        self.ppr_pruning_mode = ppr_pruning_mode
        self.weight_mode: WeightMode = weight_mode
        self.persist_markdown = persist_markdown

        self.s0_hours: float = (
            float(s0_hours) if s0_hours is not None else float(self.config.mcdm.base_stability_hours)
        )
        self.beta: float = (
            float(beta) if beta is not None else float(self.config.mcdm.reinforcement_alpha)
        )
        self.weights: tuple[float, float, float] = (
            weights
            if weights is not None
            else (
                float(self.config.mcdm.w1_sem),
                float(self.config.mcdm.w2_temp),
                float(self.config.mcdm.w3_graph),
            )
        )

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if store_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="exomind_store_", ignore_cleanup_errors=True)
            root = Path(self._temp_dir.name)
        else:
            root = Path(store_dir)
            root.mkdir(parents=True, exist_ok=True)
        self.store_root = root

        self.embedder: EmbeddingProvider = embedder or BGEM3Encoder(
            model_name=self.config.embedding.model_name,
            device=self.config.embedding.device,
            use_fp16=self.config.embedding.use_fp16,
            batch_size=self.config.embedding.batch_size,
            max_length=self.config.embedding.max_length,
            cache_dir=self.config.embedding.cache_dir,
        )
        self.sqlite_store = SQLiteFTSStore(root / self.config.storage.sqlite_filename)
        self.markdown_store = MarkdownCardStore(root / self.config.storage.cards_dirname)
        self.hnsw_index = CausalHNSWIndex(
            dim=self.embedder.dimension,
            m=self.config.storage.hnsw_m,
            ef_construction=self.config.storage.hnsw_ef_construction,
            ef_search=self.config.storage.hnsw_ef_search,
        )

        # Per-dialogue causal state
        self._graphs: dict[str, CausalConceptGraph] = {}
        self._turns: dict[str, list[DialogueTurn]] = {}
        self._turn_tokens: dict[str, int] = {}
        self._ingested_turn_ids: set[str] = set()

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def _get_graph(self, dialogue_id: str) -> CausalConceptGraph:
        if dialogue_id not in self._graphs:
            self._graphs[dialogue_id] = CausalConceptGraph(min_cooccurrence=1)
        return self._graphs[dialogue_id]

    def ingest_turn(self, turn: DialogueTurn) -> MemoryCard:
        """Ingest a single DialogueTurn into SQLite, HNSW, optional Markdown, and CausalConceptGraph."""
        if turn.turn_id in self._ingested_turn_ids:
            existing = self.sqlite_store.get_card(f"card_{turn.turn_id}")
            if existing is not None:
                return existing

        classification = classify_turn(turn, use_nlp_models=self.use_nlp_models)
        formatted_text = f"{turn.speaker}: {turn.text}".strip()
        tok_count = self.tokenizer.count_tokens(formatted_text)

        card = MemoryCard(
            card_id=f"card_{turn.turn_id}",
            dialogue_id=turn.dialogue_id,
            tier=classification.tier,
            text=formatted_text,
            token_count=tok_count,
            created_ts_hours=float(turn.ts_hours),
            last_access_ts_hours=float(turn.ts_hours),
            retrieval_count=0,
            omega=float(classification.omega),
            entities=classification.entities,
            concept_roots=classification.concept_roots,
            source_turn_ids=(turn.turn_id,),
            rule_prop=classification.rule_prop,
            metadata={
                "turn_index": int(turn.turn_index),
                "session_id": int(turn.session_id),
                "speaker": turn.speaker,
                "language": turn.language,
                "importance_reason": classification.reason,
            },
        )

        self.sqlite_store.upsert_card(card, turn_index=turn.turn_index)
        if self.persist_markdown:
            self.markdown_store.save_card(card)

        vec = self.embedder.encode_one(card.text)
        self.hnsw_index.add_cards([card], vec.reshape(1, -1), turn_indices=[turn.turn_index])

        graph = self._get_graph(turn.dialogue_id)
        graph.ingest_turn(turn, classification.entities, classification.concept_roots)

        self._turns.setdefault(turn.dialogue_id, []).append(turn)
        self._turn_tokens[turn.turn_id] = tok_count
        self._ingested_turn_ids.add(turn.turn_id)
        return card

    def ingest_turns(self, turns: Sequence[DialogueTurn]) -> list[MemoryCard]:
        """Batch-embed and ingest multiple turns in strict chronological order."""
        ordered = sorted(turns, key=lambda t: (t.ts_hours, t.turn_index, t.turn_id))
        new_turns = [t for t in ordered if t.turn_id not in self._ingested_turn_ids]
        if not new_turns:
            return []

        cards: list[MemoryCard] = []
        texts: list[str] = []
        turn_indices: list[int] = []
        for turn in new_turns:
            classification = classify_turn(turn, use_nlp_models=self.use_nlp_models)
            formatted_text = f"{turn.speaker}: {turn.text}".strip()
            tok_count = self.tokenizer.count_tokens(formatted_text)
            card = MemoryCard(
                card_id=f"card_{turn.turn_id}",
                dialogue_id=turn.dialogue_id,
                tier=classification.tier,
                text=formatted_text,
                token_count=tok_count,
                created_ts_hours=float(turn.ts_hours),
                last_access_ts_hours=float(turn.ts_hours),
                retrieval_count=0,
                omega=float(classification.omega),
                entities=classification.entities,
                concept_roots=classification.concept_roots,
                source_turn_ids=(turn.turn_id,),
                rule_prop=classification.rule_prop,
                metadata={
                    "turn_index": int(turn.turn_index),
                    "session_id": int(turn.session_id),
                    "speaker": turn.speaker,
                    "language": turn.language,
                    "importance_reason": classification.reason,
                },
            )
            self.sqlite_store.upsert_card(card, turn_index=turn.turn_index)
            if self.persist_markdown:
                self.markdown_store.save_card(card)
            graph = self._get_graph(turn.dialogue_id)
            graph.ingest_turn(turn, classification.entities, classification.concept_roots)

            self._turns.setdefault(turn.dialogue_id, []).append(turn)
            self._turn_tokens[turn.turn_id] = tok_count
            self._ingested_turn_ids.add(turn.turn_id)
            cards.append(card)
            texts.append(card.text)
            turn_indices.append(turn.turn_index)

        vecs = self.embedder.encode(texts)
        self.hnsw_index.add_cards(cards, vecs, turn_indices=turn_indices)
        return cards

    def _raw_history_tokens(self, query: CausalQuery) -> int:
        turns = self._turns.get(query.dialogue_id, [])
        return sum(
            self._turn_tokens.get(t.turn_id, self.tokenizer.count_tokens(f"{t.speaker}: {t.text}".strip()))
            for t in turns
            if t.ts_hours < query.query_ts_hours and t.turn_index < query.turn_index
        )

    def _arm_weights(self, arm_id: ArmId) -> tuple[float, float, float]:
        w1, w2, w3 = self.weights
        if arm_id == "arm2":
            return (1.0, 0.0, 0.0)
        if arm_id == "arm3":
            denom = w1 + w3
            if denom <= 1e-12:
                return (0.5, 0.0, 0.5)
            return (w1 / denom, 0.0, w3 / denom)
        total = w1 + w2 + w3
        if total <= 1e-12:
            return (0.5, 0.25, 0.25)
        return (w1 / total, w2 / total, w3 / total)

    def select_memory(
        self,
        query: CausalQuery,
        *,
        arm_id: ArmId = "arm5",
        budget_total: int | None = None,
        max_rule_tokens: int | None = None,
        top_k_candidates: int | None = None,
        reinforce_selected: bool = True,
        lexical_scores: dict[str, float] | None = None,
    ) -> GateDecision:
        """Execute causal retrieval and gating for the specified orthogonal arm."""
        t0 = time.perf_counter()
        b_total = int(budget_total if budget_total is not None else self.config.budget.budget_total)
        b_rule_cap = int(
            max_rule_tokens if max_rule_tokens is not None else self.config.budget.budget_rule_cap
        )
        top_k = int(
            top_k_candidates if top_k_candidates is not None else self.config.budget.top_k_candidates
        )
        raw_tokens = self._raw_history_tokens(query)

        # Fetch all strictly causal non-archived cards from SQLite
        causal_cards = [
            c
            for c in self.sqlite_store.get_causal_cards(
                dialogue_id=query.dialogue_id,
                query_ts_hours=query.query_ts_hours,
                query_turn_index=query.turn_index,
            )
            if not c.metadata.get("archived", False)
        ]
        if not causal_cards:
            return GateDecision(
                arm_id=arm_id,
                budget_total=b_total,
                budget_rule_used=0,
                budget_dyn_cap=b_total,
                budget_dyn_used=0,
                raw_history_tokens=raw_tokens,
                pinned_rules=[],
                selected_cards=[],
                ranked_breakdowns=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ppr_pruned_bplan=False,
            )

        # Arm 1: Sliding Window FIFO (last B tokens strictly prior to query)
        if arm_id == "arm1":
            newest_first = sorted(
                causal_cards,
                key=lambda c: (c.created_ts_hours, int(c.metadata.get("turn_index", -1)), c.card_id),
                reverse=True,
            )
            chosen_rev: list[MemoryCard] = []
            used = 0
            for card in newest_first:
                if used + card.token_count <= b_total:
                    chosen_rev.append(card)
                    used += card.token_count
            selected = list(reversed(chosen_rev))
            return GateDecision(
                arm_id="arm1",
                budget_total=b_total,
                budget_rule_used=0,
                budget_dyn_cap=b_total,
                budget_dyn_used=used,
                raw_history_tokens=raw_tokens,
                pinned_rules=[],
                selected_cards=selected,
                ranked_breakdowns=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ppr_pruned_bplan=False,
            )

        # Arm 5 enables hard-pinned Rule tier; Arms 2, 3, 4 set B_rule = 0.
        enable_rule_tier = arm_id == "arm5"
        pinned_rules: list[MemoryCard] = []
        if enable_rule_tier:
            rule_cards = [
                c
                for c in causal_cards
                if c.tier == MemoryTier.RULE and (c.rule_prop is None or c.rule_prop.active)
            ]
            pinned_rules = resolve_active_rules(rule_cards, max_rule_tokens=min(b_rule_cap, b_total))

        budget_rule_used, budget_dyn_cap = allocate_budgets(
            total_budget=b_total,
            pinned_rules=pinned_rules,
            enable_rule_tier=enable_rule_tier,
            max_rule_tokens=b_rule_cap,
        )

        # Build dynamic candidate pool (strictly excluding RULE tier in Arm 5)
        if enable_rule_tier:
            pool_cards = [c for c in causal_cards if c.tier != MemoryTier.RULE]
            allowed_tiers: list[MemoryTier] | None = [MemoryTier.EPISODIC, MemoryTier.SEMANTIC]
        else:
            pool_cards = list(causal_cards)
            allowed_tiers = None

        if not pool_cards:
            return GateDecision(
                arm_id=arm_id,
                budget_total=b_total,
                budget_rule_used=budget_rule_used,
                budget_dyn_cap=budget_dyn_cap,
                budget_dyn_used=0,
                raw_history_tokens=raw_tokens,
                pinned_rules=pinned_rules,
                selected_cards=[],
                ranked_breakdowns=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ppr_pruned_bplan=False,
            )

        card_by_id = {c.card_id: c for c in pool_cards}
        q_vec = self.embedder.encode_one(query.text)
        hnsw_hits = self.hnsw_index.search_causal(
            query_vector=q_vec,
            dialogue_id=query.dialogue_id,
            query_ts_hours=query.query_ts_hours,
            query_turn_index=query.turn_index,
            top_k=max(top_k, len(pool_cards)),
            tiers=allowed_tiers,
            allowed_card_ids=set(card_by_id.keys()),
        )
        sem_map = {cid: score for cid, score in hnsw_hits}
        # Restrict to top_k candidates (preserving all if pool <= top_k)
        cand_ids = [cid for cid, _ in hnsw_hits[:top_k]]
        if not cand_ids:
            cand_ids = [c.card_id for c in pool_cards[:top_k]]
        candidates = [card_by_id[cid] for cid in cand_ids if cid in card_by_id]

        raw_sem = [float(sem_map.get(c.card_id, 0.0)) for c in candidates]
        if lexical_scores:
            # Fuse FTS5 BM25 lexical signal with dense/hash cosine similarity for exact-term recall
            lex_vals = [max(0.0, float(lexical_scores.get(c.card_id, 0.0))) for c in candidates]
            max_lex = max(lex_vals, default=0.0)
            if max_lex > 1e-12:
                dense_norm = normalize_semantic_scores(raw_sem)
                raw_sem = [
                    0.55 * d + 0.45 * (lx / max_lex)
                    for d, lx in zip(dense_norm, lex_vals, strict=True)
                ]

        # Temporal retention C_temp (Eq. 2)
        if arm_id in ("arm4", "arm5"):
            temp_scores = [
                compute_card_retention(
                    c,
                    current_ts_hours=query.query_ts_hours,
                    s_0=self.s0_hours,
                    beta=self.beta,
                    clamp_negative_delta=False,
                )
                for c in candidates
            ]
        else:
            temp_scores = [0.0 for _ in candidates]

        # Graph PPR (Eq. 4)
        zero_seed = False
        ppr_pruned_bplan = False
        if arm_id in ("arm3", "arm4", "arm5"):
            q_entities, q_roots = extract_entities_and_roots(
                query.text,
                language=query.language,
                use_nlp_models=self.use_nlp_models,
            )
            graph = self._get_graph(query.dialogue_id)
            ppr_res = graph.compute_ppr(
                [*q_entities, *q_roots],
                alpha_ppr=self.config.mcdm.ppr_alpha,
                tol=self.config.mcdm.ppr_tol,
                max_iter=max(self.config.mcdm.ppr_max_iter, 100),
                pruning_mode=self.ppr_pruning_mode,
                query_ts_hours=query.query_ts_hours,
                strict_causal_assert=True,
            )
            zero_seed = ppr_res.zero_seed
            ppr_pruned_bplan = ppr_res.pruned_bplan
            graph_score_map = graph.score_cards(candidates, ppr_res)
            raw_graph = [float(graph_score_map.get(c.card_id, 0.0)) for c in candidates]
        else:
            raw_graph = [0.0 for _ in candidates]

        # MCDM weights (fixed or Risk R3 CRITIC/Entropy B-plan)
        if self.weight_mode in ("critic", "entropy") and arm_id in ("arm4", "arm5"):
            c_sem_norm = normalize_semantic_scores(raw_sem)
            c_graph_norm = normalize_graph_scores(raw_graph, zero_seed=zero_seed)
            eff_weights = compute_critic_entropy_weights(
                c_sem_norm,
                temp_scores,
                c_graph_norm,
                method=self.weight_mode,
                zero_seed=zero_seed,
            )
        else:
            eff_weights = self._arm_weights(arm_id)

        breakdowns = score_candidates_mcdm(
            card_ids=[c.card_id for c in candidates],
            raw_sem_scores=raw_sem,
            temp_scores=temp_scores,
            raw_graph_scores=raw_graph,
            weights=eff_weights,
            zero_seed=zero_seed if arm_id in ("arm3", "arm4", "arm5") else False,
        )
        ranked_cards = [card_by_id[b.card_id] for b in breakdowns]

        selected_cards = pack_dynamic_budget(
            ranked_cards,
            budget_dyn_cap,
            exclude_rule_tier=enable_rule_tier,
        )
        budget_dyn_used = sum(c.token_count for c in selected_cards)

        # Causal post-selection reinforcement for Ebbinghaus-enabled arms
        if reinforce_selected and arm_id in ("arm4", "arm5"):
            for card in selected_cards:
                reinforce_card(card, query.query_ts_hours)
                maybe_consolidate_to_semantic(card, min_retrievals=2)
                self.sqlite_store.upsert_card(card)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GateDecision(
            arm_id=arm_id,
            budget_total=b_total,
            budget_rule_used=budget_rule_used,
            budget_dyn_cap=budget_dyn_cap,
            budget_dyn_used=budget_dyn_used,
            raw_history_tokens=raw_tokens,
            pinned_rules=pinned_rules,
            selected_cards=selected_cards,
            ranked_breakdowns=breakdowns,
            latency_ms=latency_ms,
            ppr_pruned_bplan=ppr_pruned_bplan,
        )

    @staticmethod
    def build_prompts(query: CausalQuery, decision: GateDecision) -> tuple[str, str]:
        """Build deterministic (system_prompt, user_prompt) from GateDecision."""
        sys_lines: list[str] = []
        if query.language == "tr":
            sys_lines.append(
                "Aşağıdaki bellek kayıtlarına ve aktif kurallara sıkı sıkıya uyarak kısa, doğru ve tutarlı yanıt ver."
            )
        else:
            sys_lines.append(
                "Answer concisely and accurately using the provided memory context while strictly obeying all active rules."
            )

        if decision.pinned_rules:
            sys_lines.append("")
            sys_lines.append("[ACTIVE RULES — MANDATORY]:")
            for r in decision.pinned_rules:
                sys_lines.append(f"- {r.text}")

        user_lines: list[str] = []
        if decision.selected_cards:
            user_lines.append("[MEMORY CONTEXT]:")
            for c in decision.selected_cards:
                user_lines.append(f"- ({c.tier.value}) {c.text}")
            user_lines.append("")
        user_lines.append(f"[QUERY]: {query.text}")
        return "\n".join(sys_lines), "\n".join(user_lines)

    def answer_query(
        self,
        query: CausalQuery,
        decision: GateDecision,
        *,
        llm_backend: LLMBackend | None = None,
        seed: int = 42,
        max_tokens: int = 256,
        temperature: float = 0.0,
        use_nli: bool = False,
        nli_scorer: Callable[[str, str], float] | None = None,
    ) -> PipelineQueryResult:
        """Generate an LLM response (if backend supplied) and apply Arm 5 Contradiction Gate."""
        sys_prompt, user_prompt = self.build_prompts(query, decision)
        if llm_backend is None:
            return PipelineQueryResult(
                query_id=query.query_id,
                dialogue_id=query.dialogue_id,
                decision=decision,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                response=None,
                contradiction=None,
                llm_latency_ms=0.0,
            )

        initial_resp, total_llm_ms = llm_backend.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            seed=seed,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        contradiction: ContradictionCheckResult | None = None
        final_resp = initial_resp

        if decision.arm_id == "arm5" and decision.pinned_rules:

            def _regen(constrained_prompt: str) -> str:
                nonlocal total_llm_ms
                regen_text, regen_ms = llm_backend.generate(
                    system_prompt=sys_prompt,
                    user_prompt=constrained_prompt,
                    seed=seed,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                total_llm_ms += regen_ms
                return regen_text

            contradiction = enforce_rules_with_single_pass_regen(
                prompt=user_prompt,
                initial_response=initial_resp,
                active_rules=decision.pinned_rules,
                llm_generate_fn=_regen,
                use_nli=use_nli,
                nli_scorer=nli_scorer,
                max_regenerations=1,
            )
            final_resp = contradiction.final_response

        return PipelineQueryResult(
            query_id=query.query_id,
            dialogue_id=query.dialogue_id,
            decision=decision,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            response=final_resp,
            contradiction=contradiction,
            llm_latency_ms=total_llm_ms,
        )

    def run_dialogue(
        self,
        sample: DialogueBenchmarkSample,
        *,
        arm_id: ArmId = "arm5",
        budget_total: int | None = None,
        max_rule_tokens: int | None = None,
        llm_backend: LLMBackend | None = None,
        seed: int = 42,
        use_nli: bool = False,
        nli_scorer: Callable[[str, str], float] | None = None,
    ) -> list[PipelineQueryResult]:
        """Run a full DialogueBenchmarkSample strictly causally (ingest turns < query before each query)."""
        turns_sorted = sorted(sample.turns, key=lambda t: (t.ts_hours, t.turn_index, t.turn_id))
        queries_sorted = sorted(sample.queries, key=lambda q: (q.query_ts_hours, q.turn_index, q.query_id))

        results: list[PipelineQueryResult] = []
        turn_cursor = 0
        n_turns = len(turns_sorted)

        for query in queries_sorted:
            batch: list[DialogueTurn] = []
            while turn_cursor < n_turns:
                t = turns_sorted[turn_cursor]
                if t.ts_hours < query.query_ts_hours and t.turn_index < query.turn_index:
                    batch.append(t)
                    turn_cursor += 1
                else:
                    break
            if batch:
                self.ingest_turns(batch)

            decision = self.select_memory(
                query,
                arm_id=arm_id,
                budget_total=budget_total,
                max_rule_tokens=max_rule_tokens,
            )
            res = self.answer_query(
                query,
                decision,
                llm_backend=llm_backend,
                seed=seed,
                use_nli=use_nli,
                nli_scorer=nli_scorer,
            )
            results.append(res)

        return results


def create_offline_pipeline(
    *,
    dim: int = 128,
    use_nlp_models: bool = False,
    **kwargs: object,
) -> ExoMindPipeline:
    """Factory for fast deterministic offline pipeline runs using HashEmbeddingProvider."""
    return ExoMindPipeline(
        embedder=HashEmbeddingProvider(dim=dim),
        use_nlp_models=use_nlp_models,
        **kwargs,  # type: ignore[arg-type]
    )
