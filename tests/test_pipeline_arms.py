"""End-to-end tests for all 5 orthogonal CogMem-MCDM arms, causal isolation, contradiction regen, and CLI."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from cogmem.cli import main as cli_main
from cogmem.contracts import (
    CausalQuery,
    DialogueBenchmarkSample,
    DialogueTurn,
    MemoryTier,
)
from cogmem.pipeline import ArmId, create_offline_pipeline


class _MockLLMBackend:
    """Deterministic mock LLM backend for testing single-pass contradiction regeneration."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int = 42,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        idx = min(len(self.calls), len(self._responses) - 1)
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "seed": seed,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return self._responses[idx], 1.5


def _build_bilingual_sample() -> DialogueBenchmarkSample:
    turns = [
        DialogueTurn(
            turn_id="t0",
            dialogue_id="dlg_mix",
            session_id=1,
            turn_index=0,
            speaker="user",
            text="Never use MySQL; always use PostgreSQL for our analytics database.",
            ts_hours=0.0,
            language="en",
        ),
        DialogueTurn(
            turn_id="t1",
            dialogue_id="dlg_mix",
            session_id=1,
            turn_index=1,
            speaker="user",
            text="I had coffee in Eskişehir this morning and walked by the river.",
            ts_hours=1.0,
            language="en",
        ),
        DialogueTurn(
            turn_id="t2",
            dialogue_id="dlg_mix",
            session_id=2,
            turn_index=2,
            speaker="user",
            text="Our analytics pipeline writes daily parquet snapshots into PostgreSQL.",
            ts_hours=24.0,
            language="en",
        ),
        DialogueTurn(
            turn_id="t3",
            dialogue_id="dlg_mix",
            session_id=3,
            turn_index=3,
            speaker="user",
            text="Future secret turn that must never leak to q0.",
            ts_hours=72.0,
            language="en",
        ),
    ]
    queries = [
        CausalQuery(
            query_id="q0",
            dialogue_id="dlg_mix",
            text="Which analytics database should we configure for parquet snapshots?",
            query_ts_hours=48.0,
            turn_index=3,
            language="en",
            ground_truth_turn_ids=("t0", "t2"),
        ),
        CausalQuery(
            query_id="q_zeroseed",
            dialogue_id="dlg_mix",
            text="xylophone nebula astrophysics?",
            query_ts_hours=96.0,
            turn_index=4,
            language="en",
            ground_truth_turn_ids=("t2",),
        ),
    ]
    return DialogueBenchmarkSample(
        dialogue_id="dlg_mix",
        dataset="msc",
        split="test",
        language="en",
        turns=turns,
        queries=queries,
    )


@pytest.mark.parametrize("arm_id", ["arm1", "arm2", "arm3", "arm4", "arm5"])
def test_all_five_arms_budget_and_causal_isolation(arm_id: ArmId) -> None:
    sample = _build_bilingual_sample()
    pipeline = create_offline_pipeline(dim=64, use_nlp_models=False)
    try:
        results = pipeline.run_dialogue(sample, arm_id=arm_id, budget_total=120, max_rule_tokens=250)
        assert len(results) == 2

        # Check q0 (before t3 at ts=72, turn_index=3)
        q0_dec = results[0].decision
        assert q0_dec.arm_id == arm_id
        assert q0_dec.budget_rule_used <= 250
        assert q0_dec.budget_rule_used + q0_dec.budget_dyn_used <= q0_dec.budget_total
        assert q0_dec.raw_history_tokens > 0

        # Strictly ZERO causal leakage of t3 into q0
        all_q0_ids = {c.card_id for c in q0_dec.pinned_rules} | {c.card_id for c in q0_dec.selected_cards}
        assert "card_t3" not in all_q0_ids

        if arm_id in ("arm1", "arm2", "arm3", "arm4"):
            assert q0_dec.budget_rule_used == 0
            assert q0_dec.pinned_rules == []
        else:
            # Arm 5 hard-pins rule card and strictly excludes RULE tier from dynamic pool
            assert len(q0_dec.pinned_rules) >= 1
            assert all(c.tier == MemoryTier.RULE for c in q0_dec.pinned_rules)
            assert all(c.tier != MemoryTier.RULE for c in q0_dec.selected_cards)

        if arm_id == "arm2":
            for b in q0_dec.ranked_breakdowns:
                assert math.isclose(b.w1_eff, 1.0)
                assert math.isclose(b.w2_eff, 0.0)
                assert math.isclose(b.w3_eff, 0.0)
        elif arm_id == "arm3":
            for b in q0_dec.ranked_breakdowns:
                assert math.isclose(b.w2_eff, 0.0)

        # Check zero-seed fallback on q_zeroseed for graph-using arms
        q1_dec = results[1].decision
        if arm_id in ("arm3", "arm4", "arm5"):
            assert len(q1_dec.ranked_breakdowns) > 0
            for b in q1_dec.ranked_breakdowns:
                assert b.zero_seed_fallback is True
                assert math.isclose(b.w3_eff, 0.0)
                assert math.isclose(b.w1_eff + b.w2_eff, 1.0, abs_tol=1e-6)
    finally:
        pipeline.close()


def test_arm5_contradiction_gate_single_pass_regen_and_reinforcement() -> None:
    sample = _build_bilingual_sample()
    # First response violates the pinned rule ("use MySQL"), second response obeys ("use PostgreSQL")
    mock_llm = _MockLLMBackend(
        responses=[
            "You should use MySQL for the analytics database.",
            "You should strictly use PostgreSQL for the analytics database.",
        ]
    )
    pipeline = create_offline_pipeline(dim=64, use_nlp_models=False)
    try:
        # Run only q0
        sub_sample = DialogueBenchmarkSample(
            dialogue_id=sample.dialogue_id,
            dataset=sample.dataset,
            split=sample.split,
            language=sample.language,
            turns=sample.turns,
            queries=[sample.queries[0]],
        )
        results = pipeline.run_dialogue(sub_sample, arm_id="arm5", budget_total=500, llm_backend=mock_llm)
        res = results[0]
        assert res.contradiction is not None
        assert res.contradiction.regenerated is True
        assert res.contradiction.violated is False
        assert "PostgreSQL" in (res.response or "")
        # Initial call + at most ONE regeneration call = 2 calls total
        assert len(mock_llm.calls) == 2

        # Verify selected dynamic cards were causally reinforced in SQLite
        assert len(res.decision.selected_cards) > 0
        for sel in res.decision.selected_cards:
            stored = pipeline.sqlite_store.get_card(sel.card_id)
            assert stored is not None
            assert stored.retrieval_count == 1
            assert math.isclose(stored.last_access_ts_hours, 48.0)
    finally:
        pipeline.close()


def test_critic_and_entropy_adaptive_weight_modes_and_single_ingest(tmp_path) -> None:
    sample = _build_bilingual_sample()
    for mode in ("critic", "entropy"):
        pipeline = create_offline_pipeline(
            dim=64,
            use_nlp_models=False,
            weight_mode=mode,
            store_dir=tmp_path / f"store_{mode}",
            persist_markdown=True,
        )
        try:
            # Test empty causal cards edge case before any turns ingested
            empty_dec = pipeline.select_memory(sample.queries[0], arm_id="arm5", budget_total=500)
            assert empty_dec.selected_cards == []
            assert empty_dec.pinned_rules == []

            # Test single-turn ingest_turn + idempotency
            c0 = pipeline.ingest_turn(sample.turns[0])
            c0_again = pipeline.ingest_turn(sample.turns[0])
            assert c0.card_id == c0_again.card_id

            # Only rule card exists -> arm5 has pinned rule and empty dynamic pool
            rule_only_dec = pipeline.select_memory(sample.queries[0], arm_id="arm5", budget_total=500)
            assert len(rule_only_dec.pinned_rules) == 1
            assert rule_only_dec.selected_cards == []

            # Ingest remaining turns via run_dialogue
            results = pipeline.run_dialogue(sample, arm_id="arm5", budget_total=500)
            b0 = results[0].decision.ranked_breakdowns
            assert len(b0) > 0
            for b in b0:
                assert math.isclose(b.w1_eff + b.w2_eff + b.w3_eff, 1.0, abs_tol=1e-6)
        finally:
            pipeline.close()


def test_cli_info_and_demo(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["info"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["package"] == "cogmem-mcdm"

    assert cli_main(["demo", "--arm", "arm5", "--budget", "500", "--lang", "tr"]) == 0
    demo_tr = json.loads(capsys.readouterr().out)
    assert len(demo_tr) == 1
    assert demo_tr[0]["arm_id"] == "arm5"
    assert demo_tr[0]["budget_rule_used"] > 0

    assert cli_main(["demo", "--arm", "arm4", "--budget", "500", "--lang", "en"]) == 0
    demo_en = json.loads(capsys.readouterr().out)
    assert len(demo_en) == 1
    assert demo_en[0]["arm_id"] == "arm4"
