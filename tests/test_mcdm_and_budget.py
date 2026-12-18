"""Unit tests for Eq. (1) budget partitioning and Eq. (5) explainable MCDM."""

from __future__ import annotations

import math

import pytest

from exomind.contracts import MemoryCard, MemoryTier, RuleProposition
from exomind.gating.budget import (
    DEFAULT_MAX_RULE_TOKENS,
    allocate_budgets,
    pack_dynamic_budget,
    resolve_active_rules,
)
from exomind.gating.mcdm import (
    compute_critic_entropy_weights,
    compute_effective_weights,
    normalize_graph_scores,
    normalize_semantic_scores,
    score_candidates_mcdm,
)


def _make_rule_card(
    card_id: str,
    entity_key: str,
    token_count: int,
    *,
    omega: float = 5.0,
    created_ts: float = 1.0,
    triggered_ts: float = 1.0,
    with_prop: bool = True,
) -> MemoryCard:
    prop = (
        RuleProposition(
            rule_id=f"rule_{card_id}",
            entity_key=entity_key,
            condition="always",
            consequence=f"rule for {entity_key}",
            mandatory_terms=(),
            forbidden_terms=(),
            polarity="positive",
            raw_text=f"Rule {card_id} for {entity_key}",
            omega=omega,
            created_ts_hours=created_ts,
            last_triggered_ts_hours=triggered_ts,
            active=True,
            superseded_by=None,
            source_turn_id="T1",
        )
        if with_prop
        else None
    )
    return MemoryCard(
        card_id=card_id,
        dialogue_id="dlg_1",
        tier=MemoryTier.RULE,
        text=f"Rule {card_id} for {entity_key}",
        token_count=token_count,
        created_ts_hours=created_ts,
        last_access_ts_hours=triggered_ts,
        omega=omega,
        entities=(entity_key,) if entity_key else (),
        rule_prop=prop,
    )


def _make_card(
    card_id: str,
    token_count: int,
    tier: MemoryTier = MemoryTier.EPISODIC,
) -> MemoryCard:
    return MemoryCard(
        card_id=card_id,
        dialogue_id="dlg_1",
        tier=tier,
        text=f"Card {card_id}",
        token_count=token_count,
        created_ts_hours=1.0,
        last_access_ts_hours=1.0,
    )


class TestBudgetAndRuleResolution:
    def test_last_write_wins_same_entity(self) -> None:
        old_rule = _make_rule_card("c1", "Database", 40, created_ts=10.0, triggered_ts=10.0)
        mid_rule = _make_rule_card("c2", "database", 40, created_ts=20.0, triggered_ts=20.0)
        new_rule = _make_rule_card("c3", " DATABASE ", 40, created_ts=35.0, triggered_ts=35.0)

        active = resolve_active_rules([old_rule, new_rule, mid_rule])
        assert [c.card_id for c in active] == ["c3"]
        assert new_rule.rule_prop is not None and new_rule.rule_prop.active is True
        assert new_rule.rule_prop.superseded_by is None
        assert old_rule.rule_prop is not None and old_rule.rule_prop.active is False
        assert old_rule.rule_prop.superseded_by == "rule_c3"
        assert mid_rule.rule_prop is not None and mid_rule.rule_prop.active is False
        assert mid_rule.rule_prop.superseded_by == "rule_c3"

    def test_overflow_above_250_tokens_priority_order(self) -> None:
        # Total = 90 + 90 + 80 + 70 = 330 > 250
        # Explicit corrections (omega=5.0) must win over omega=3.0; among omega=5.0,
        # most-recently-triggered wins.
        r_old_corr = _make_rule_card("r1", "e1", 90, omega=5.0, created_ts=1.0, triggered_ts=10.0)
        r_recent_corr = _make_rule_card("r2", "e2", 90, omega=5.0, created_ts=2.0, triggered_ts=50.0)
        r_mid_corr = _make_rule_card("r3", "e3", 80, omega=5.0, created_ts=3.0, triggered_ts=30.0)
        r_non_corr_recent = _make_rule_card(
            "r4", "e4", 70, omega=3.0, created_ts=4.0, triggered_ts=999.0
        )

        selected = resolve_active_rules(
            [r_old_corr, r_recent_corr, r_mid_corr, r_non_corr_recent],
            max_rule_tokens=DEFAULT_MAX_RULE_TOKENS,
        )
        # r2 (90) + r3 (80) = 170; r1 (90) -> 260 > 250 skipped; r4 (70) -> 240 <= 250 packed!
        assert [c.card_id for c in selected] == ["r2", "r3", "r4"]
        assert sum(c.token_count for c in selected) == 240
        assert sum(c.token_count for c in selected) <= 250

    def test_ignores_non_rule_cards_and_handles_missing_rule_prop(self) -> None:
        ep = _make_card("ep1", 50, MemoryTier.EPISODIC)
        r_no_prop = _make_rule_card("r_np", "lang", 60, omega=5.0, created_ts=5.0, with_prop=False)
        r_no_ent = _make_rule_card("r_ne", "", 40, omega=3.0, created_ts=6.0, with_prop=False)
        assert resolve_active_rules([ep]) == []
        selected = resolve_active_rules([ep, r_no_prop, r_no_ent])
        assert [c.card_id for c in selected] == ["r_np", "r_ne"]

    def test_resolve_active_rules_validation(self) -> None:
        with pytest.raises(ValueError, match="max_rule_tokens"):
            resolve_active_rules([], max_rule_tokens=-1)
        bad = _make_rule_card("bad", "x", -5)
        with pytest.raises(ValueError, match="negative token_count"):
            resolve_active_rules([bad])

    def test_allocate_budgets_arm5_vs_ablation_arms(self) -> None:
        rules = [_make_rule_card("r1", "e1", 100), _make_rule_card("r2", "e2", 80)]
        # Arm 5 (enable_rule_tier=True)
        b_rule, b_dyn = allocate_budgets(1000, rules, enable_rule_tier=True)
        assert b_rule == 180
        assert b_dyn == 820
        assert b_rule + b_dyn == 1000

        # Arms 2, 3, 4 (enable_rule_tier=False)
        b_rule_off, b_dyn_off = allocate_budgets(1000, rules, enable_rule_tier=False)
        assert b_rule_off == 0
        assert b_dyn_off == 1000

        # Total budget smaller than pinned rules clamps b_dyn to 0
        b_rule_small, b_dyn_small = allocate_budgets(120, rules, enable_rule_tier=True)
        assert b_rule_small == 180
        assert b_dyn_small == 0

    def test_allocate_budgets_errors(self) -> None:
        oversized = [_make_rule_card("r1", "e1", 260)]
        with pytest.raises(ValueError, match="exceeds max_rule_tokens"):
            allocate_budgets(1000, oversized, enable_rule_tier=True, max_rule_tokens=250)
        with pytest.raises(ValueError, match="total_budget"):
            allocate_budgets(-10, [], enable_rule_tier=True)
        with pytest.raises(ValueError, match="max_rule_tokens"):
            allocate_budgets(100, [], enable_rule_tier=True, max_rule_tokens=-1)

    def test_pack_dynamic_budget_strict_invariant_and_rule_exclusion(self) -> None:
        c1 = _make_card("c1", 60, MemoryTier.EPISODIC)
        c_rule = _make_card("r1", 20, MemoryTier.RULE)
        c_big = _make_card("c2", 70, MemoryTier.SEMANTIC)
        c_fit = _make_card("c3", 35, MemoryTier.EPISODIC)

        packed_arm5 = pack_dynamic_budget(
            [c1, c1, c_rule, c_big, c_fit],
            budget_dyn_cap=100,
            exclude_rule_tier=True,
        )
        assert [c.card_id for c in packed_arm5] == ["c1", "c3"]
        assert sum(c.token_count for c in packed_arm5) == 95 <= 100
        assert all(c.tier != MemoryTier.RULE for c in packed_arm5)

        packed_arm4 = pack_dynamic_budget(
            [c1, c_rule, c_big, c_fit],
            budget_dyn_cap=100,
            exclude_rule_tier=False,
        )
        assert [c.card_id for c in packed_arm4] == ["c1", "r1"]
        assert sum(c.token_count for c in packed_arm4) == 80 <= 100

        with pytest.raises(ValueError, match="budget_dyn_cap"):
            pack_dynamic_budget([c1], -1)
        with pytest.raises(ValueError, match="negative token_count"):
            pack_dynamic_budget([_make_card("neg", -3)], 100)


class TestMCDMAndCriticEntropy:
    def test_semantic_and_graph_normalization_edge_cases(self) -> None:
        assert normalize_semantic_scores([]) == []
        assert normalize_semantic_scores([0.2, 0.8]) == [0.0, 1.0]
        # Constant pool fallback: clip((cos + 1) / 2, 0, 1)
        assert normalize_semantic_scores([0.5, 0.5]) == pytest.approx([0.75, 0.75])
        assert normalize_semantic_scores([-1.5]) == [0.0]

        assert normalize_graph_scores([]) == []
        assert normalize_graph_scores([0.1, 0.5], zero_seed=True) == [0.0, 0.0]
        assert normalize_graph_scores([0.0, 0.0], zero_seed=False) == [0.0, 0.0]
        assert normalize_graph_scores([0.4, 0.4], zero_seed=False) == [1.0, 1.0]
        assert normalize_graph_scores([0.2, 0.6], zero_seed=False) == pytest.approx([0.0, 1.0])

    def test_effective_weights_and_zero_seed_redistribution(self) -> None:
        # Normal weights
        assert compute_effective_weights(0.5, 0.3, 0.2) == pytest.approx((0.5, 0.3, 0.2))
        # Zero-seed proportional redistribution: w1/(w1+w2), w2/(w1+w2), 0
        w1, w2, w3 = compute_effective_weights(0.5, 0.3, 0.2, zero_seed=True)
        assert (w1, w2, w3) == pytest.approx((0.625, 0.375, 0.0))
        assert math.isclose(w1 + w2 + w3, 1.0)

        # Arm 3 (w2 = 0) with zero_seed -> (1.0, 0.0, 0.0)
        assert compute_effective_weights(0.6, 0.0, 0.4, zero_seed=True) == pytest.approx(
            (1.0, 0.0, 0.0)
        )
        # Degenerate pure-graph with zero_seed -> fallback to semantic
        assert compute_effective_weights(0.0, 0.0, 1.0, zero_seed=True) == pytest.approx(
            (1.0, 0.0, 0.0)
        )

        with pytest.raises(ValueError, match="non-negative"):
            compute_effective_weights(-0.1, 0.6, 0.5)
        with pytest.raises(ValueError, match="sum to 1.0"):
            compute_effective_weights(0.5, 0.5, 0.5)

    def test_score_candidates_mcdm_eq5_and_eta_sum_one(self) -> None:
        breakdowns = score_candidates_mcdm(
            card_ids=["m1", "m2", "m3"],
            raw_sem_scores=[0.2, 0.6, 1.0],
            temp_scores=[0.9, 0.5, 0.1],
            raw_graph_scores=[0.0, 0.5, 1.0],
            weights=(0.5, 0.3, 0.2),
            zero_seed=False,
        )
        assert len(breakdowns) == 3
        # m3 has c_sem=1.0, c_temp=0.1, c_graph=1.0 -> 0.5 + 0.03 + 0.2 = 0.73
        # m2 has c_sem=0.5, c_temp=0.5, c_graph=0.5 -> 0.25 + 0.15 + 0.10 = 0.50
        # m1 has c_sem=0.0, c_temp=0.9, c_graph=0.0 -> 0.0 + 0.27 + 0.0 = 0.27
        assert [b.card_id for b in breakdowns] == ["m3", "m2", "m1"]
        assert breakdowns[0].score == pytest.approx(0.73)
        assert breakdowns[1].score == pytest.approx(0.50)
        assert breakdowns[2].score == pytest.approx(0.27)

        for b in breakdowns:
            assert math.isclose(b.w1_eff + b.w2_eff + b.w3_eff, 1.0, abs_tol=1e-9)
            assert math.isclose(b.eta_sem + b.eta_temp + b.eta_graph, 1.0, abs_tol=1e-9)
            assert b.zero_seed_fallback is False

    def test_score_candidates_mcdm_zero_score_and_zero_seed(self) -> None:
        # All criteria zero -> score=0 and all etas=0
        zero_b = score_candidates_mcdm(
            card_ids=["z1"],
            raw_sem_scores=[-1.0],
            temp_scores=[0.0],
            raw_graph_scores=[0.0],
            weights=(0.5, 0.3, 0.2),
            zero_seed=True,
        )
        assert len(zero_b) == 1
        assert zero_b[0].score == 0.0
        assert (zero_b[0].eta_sem, zero_b[0].eta_temp, zero_b[0].eta_graph) == (0.0, 0.0, 0.0)
        assert zero_b[0].zero_seed_fallback is True
        assert zero_b[0].w3_eff == 0.0
        assert zero_b[0].c_graph == 0.0

        assert score_candidates_mcdm([], [], [], [], weights=(0.5, 0.3, 0.2)) == []
        with pytest.raises(ValueError, match="identical lengths"):
            score_candidates_mcdm(["a"], [0.1, 0.2], [0.5], [0.0])

    def test_critic_and_entropy_adaptive_weights(self) -> None:
        c_sem = [0.1, 0.9, 0.4, 0.8]
        c_temp = [0.8, 0.2, 0.7, 0.3]
        c_graph = [0.5, 0.5, 0.5, 0.5]  # zero variance -> low/zero weight

        w_critic = compute_critic_entropy_weights(c_sem, c_temp, c_graph, method="critic")
        assert math.isclose(sum(w_critic), 1.0, abs_tol=1e-9)
        assert all(w >= 0.0 for w in w_critic)
        assert w_critic[2] == pytest.approx(0.0)

        w_ent = compute_critic_entropy_weights(c_sem, c_temp, c_graph, method="entropy")
        assert math.isclose(sum(w_ent), 1.0, abs_tol=1e-9)
        assert all(w >= 0.0 for w in w_ent)
        assert w_ent[2] == pytest.approx(0.0)

        # Zero-seed pins w3=0.0
        w_zs = compute_critic_entropy_weights(
            c_sem, c_temp, [0.1, 0.9, 0.2, 0.8], method="critic", zero_seed=True
        )
        assert w_zs[2] == 0.0
        assert math.isclose(w_zs[0] + w_zs[1], 1.0, abs_tol=1e-9)

        # Uniform fallbacks for n < 2 or all-constant arrays
        assert compute_critic_entropy_weights([0.5], [0.5], [0.5], method="critic") == pytest.approx(
            (1 / 3, 1 / 3, 1 / 3)
        )
        assert compute_critic_entropy_weights(
            [0.5], [0.5], [0.5], method="entropy", zero_seed=True
        ) == pytest.approx((0.5, 0.5, 0.0))
        assert compute_critic_entropy_weights(
            [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], method="critic"
        ) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
        assert compute_critic_entropy_weights(
            [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], method="entropy"
        ) == pytest.approx((1 / 3, 1 / 3, 1 / 3))

        with pytest.raises(ValueError, match="Unsupported method"):
            compute_critic_entropy_weights(c_sem, c_temp, c_graph, method="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="equal length"):
            compute_critic_entropy_weights([0.1], [0.1, 0.2], [0.1])
