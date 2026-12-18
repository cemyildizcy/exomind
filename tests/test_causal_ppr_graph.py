"""Unit tests for Eq. (4) Causal Concept Graph, Sparse CSR PPR, and Risk R2 B-Plan."""

from __future__ import annotations

import pytest

from exomind.cognitive.causal_graph import CausalConceptGraph
from exomind.contracts import DialogueTurn, MemoryCard, MemoryTier


def _turn(turn_id: str, idx: int, ts_hours: float, text: str = "x") -> DialogueTurn:
    return DialogueTurn(
        turn_id=turn_id,
        dialogue_id="dlg_ppr",
        session_id=1,
        turn_index=idx,
        speaker="user",
        text=text,
        ts_hours=ts_hours,
        language="en",
    )


def _card(card_id: str, entities: tuple[str, ...], roots: tuple[str, ...]) -> MemoryCard:
    return MemoryCard(
        card_id=card_id,
        dialogue_id="dlg_ppr",
        tier=MemoryTier.SEMANTIC,
        text=f"card {card_id}",
        token_count=5,
        created_ts_hours=1.0,
        last_access_ts_hours=1.0,
        entities=entities,
        concept_roots=roots,
    )


class TestCausalPrefixAndGraphConstruction:
    def test_strict_causal_prefix_enforced(self) -> None:
        g = CausalConceptGraph(min_cooccurrence=1)
        g.ingest_turn(_turn("T1", 0, 1.0), ["python"], ["backend"])
        g.ingest_turn(_turn("T2", 1, 5.0), ["postgresql"], ["database"])

        # Backwards timestamp rejected
        with pytest.raises(ValueError, match="Causal violation"):
            g.ingest_turn(_turn("T3", 2, 4.0), ["redis"], ["cache"])

        # Non-monotonic turn_index rejected
        with pytest.raises(ValueError, match="Non-monotonic turn_index"):
            g.ingest_turn(_turn("T4", 1, 6.0), ["redis"], ["cache"])

        # Querying with query_ts_hours <= last_ingested_ts raises when strict_causal_assert=True
        with pytest.raises(ValueError, match="Causal prefix violation"):
            g.compute_ppr(["python"], query_ts_hours=5.0, strict_causal_assert=True)

        # Querying strictly after last ingested turn succeeds
        res = g.compute_ppr(["python"], query_ts_hours=5.1, strict_causal_assert=True)
        assert res.zero_seed is False
        assert g.turn_count == 2
        assert g.last_ingested_ts_hours == 5.0
        assert g.last_ingested_turn_index == 1

    def test_from_turns_before_excludes_future_turns(self) -> None:
        turns_with_concepts = [
            (_turn("T1", 0, 1.0), ["alpha"], ["beta"]),
            (_turn("T2", 1, 10.0), ["beta"], ["gamma"]),
            (_turn("T3", 2, 20.0), ["gamma"], ["future_secret"]),
        ]
        # Build G_{<15.0}: T3 at ts=20.0 MUST be invisible!
        g = CausalConceptGraph.from_turns_before(turns_with_concepts, query_ts_hours=15.0)
        assert "alpha" in g.nodes
        assert "gamma" in g.nodes
        assert "future_secret" not in g.nodes

        # Querying exclusively for future_secret yields zero_seed=True
        res = g.compute_ppr(["future_secret"], query_ts_hours=15.0)
        assert res.zero_seed is True
        assert res.scores == {}

    def test_min_cooccurrence_and_ppmi_weights(self) -> None:
        g1 = CausalConceptGraph(min_cooccurrence=1)
        g2 = CausalConceptGraph(min_cooccurrence=2)

        for g in (g1, g2):
            g.ingest_turn(_turn("T1", 0, 1.0), ["postgres", "docker"], ["deploy"])
            g.ingest_turn(_turn("T2", 1, 2.0), ["postgres", "docker"], ["backup"])

        # (postgres, docker) co-occurred twice intra-turn + consecutive-turn -> passes min_cooccurrence=2
        assert g2.edge_weight("postgres", "docker") > 0.0
        assert g2.compute_ppmi("postgres", "docker") >= 0.0
        assert g2.compute_idf("postgres") >= 1.0

        # (deploy, backup) only appeared once as consecutive-turn edge -> filtered out when min_cooccurrence=2
        assert g1.edge_weight("deploy", "backup") > 0.0
        assert g2.edge_weight("deploy", "backup") == 0.0

        nx_g2 = g2.to_networkx()
        assert nx_g2.has_edge("postgres", "docker")
        assert not nx_g2.has_edge("deploy", "backup")


class TestSparsePPRAndDanglingConservation:
    def test_dangling_node_l1_conservation_and_convergence(self) -> None:
        # Construct a graph with explicit dangling sink nodes (out-degree = 0):
        # T1 has ["seed_a"] (single node, no intra-turn edges), T2 has ["sink_b"] ->
        # consecutive-turn edge seed_a -> sink_b, while sink_b has out-degree 0 (dangling!).
        g = CausalConceptGraph(min_cooccurrence=1)
        g.ingest_turn(_turn("T1", 0, 1.0), ["seed_a"], [])
        g.ingest_turn(_turn("T2", 1, 2.0), ["sink_b"], [])

        nx_g = g.to_networkx()
        assert nx_g.out_degree("seed_a") == 1
        assert nx_g.out_degree("sink_b") == 0  # confirmed dangling node

        res = g.compute_ppr(["seed_a"], alpha_ppr=0.85, tol=1e-6, pruning_mode="off")
        assert res.zero_seed is False
        assert res.l1_delta < 1e-6
        assert res.l1_norm == pytest.approx(1.0, abs=1e-12)
        assert sum(res.scores.values()) == pytest.approx(1.0, abs=1e-12)
        # Closed-form check for 2-node chain seed_a -> sink_b (dangling teleports to seed_a):
        # pi(sink_b) = alpha * pi(seed_a), pi(seed_a) + pi(sink_b) = 1
        # => pi(seed_a) = 1 / (1 + alpha), pi(sink_b) = alpha / (1 + alpha)
        expected_seed = 1.0 / (1.0 + 0.85)
        expected_sink = 0.85 / (1.0 + 0.85)
        assert res.scores["seed_a"] == pytest.approx(expected_seed, abs=1e-5)
        assert res.scores["sink_b"] == pytest.approx(expected_sink, abs=1e-5)

    def test_multihop_ranking_and_zero_seed_card_scoring(self) -> None:
        g = CausalConceptGraph(min_cooccurrence=1)
        g.ingest_turn(_turn("T1", 0, 1.0), ["alice"], ["project_x"])
        g.ingest_turn(_turn("T2", 1, 2.0), ["project_x"], ["postgresql"])
        g.ingest_turn(_turn("T3", 2, 3.0), ["postgresql"], ["encryption"])
        # Unrelated topic in a separate session (session_id=2 -> no spurious cross-session edge)
        t4 = DialogueTurn(
            turn_id="T4",
            dialogue_id="dlg_ppr",
            session_id=2,
            turn_index=3,
            speaker="user",
            text="gardening",
            ts_hours=24.0,
            language="en",
        )
        g.ingest_turn(t4, ["gardening"], ["tomato"])

        res = g.compute_ppr(["alice"], alpha_ppr=0.85, tol=1e-6, pruning_mode="off")
        assert res.zero_seed is False
        assert res.l1_norm == pytest.approx(1.0, abs=1e-12)

        cards = [
            _card("c_near", ("project_x",), ("postgresql",)),
            _card("c_far", ("gardening",), ("tomato",)),
        ]
        card_scores = CausalConceptGraph.score_cards(cards, res)
        assert card_scores["c_near"] > card_scores["c_far"]
        assert card_scores["c_far"] == pytest.approx(0.0)

        # Zero-seed case: all GraphRank scores must be exactly 0.0
        zero_res = g.compute_ppr(["nonexistent_concept"], pruning_mode="off")
        assert zero_res.zero_seed is True
        zero_scores = CausalConceptGraph.score_cards(cards, zero_res)
        assert zero_scores == {"c_near": 0.0, "c_far": 0.0}


class TestRiskR2EgoGraphPruning:
    def test_two_stage_ego_pruning_caps_at_100_nodes(self) -> None:
        g = CausalConceptGraph(min_cooccurrence=1)
        # Build a dense multi-hop graph with > 420 nodes so auto-mode (>400) triggers R2 B-Plan!
        # Hub seed connected to 150 level-1 neighbors, each linked to level-2 nodes -> >420 nodes.
        ts = 1.0
        idx = 0
        # Create hub + 220 direct neighbors in batches
        for batch in range(22):
            batch_nodes = [f"lvl1_{batch}_{k}" for k in range(10)]
            g.ingest_turn(_turn(f"T_{idx}", idx, ts), ["hub_seed"], batch_nodes)
            idx += 1
            ts += 1.0
        # Add 220 more nodes in level 2
        for batch in range(22):
            batch_nodes = [f"lvl2_{batch}_{k}" for k in range(10)]
            g.ingest_turn(_turn(f"T_{idx}", idx, ts), [f"lvl1_{batch}_0"], batch_nodes)
            idx += 1
            ts += 1.0

        assert g.node_count > 400

        # In "auto" mode (>400 nodes), Risk R2 B-Plan MUST activate and cap subgraph <= 100 nodes!
        res_auto = g.compute_ppr(
            ["hub_seed"],
            alpha_ppr=0.85,
            tol=1e-6,
            pruning_mode="auto",
            ego_radius=2,
            max_ego_nodes=100,
            auto_node_threshold=400,
        )
        assert res_auto.zero_seed is False
        assert res_auto.pruned_bplan is True
        assert res_auto.full_node_count == g.node_count
        assert res_auto.active_node_count <= 100
        assert "hub_seed" in res_auto.scores
        assert res_auto.l1_norm == pytest.approx(1.0, abs=1e-12)
        assert res_auto.l1_delta < 1e-6

        # In "off" mode, full graph is used without pruning
        res_off = g.compute_ppr(
            ["hub_seed"],
            alpha_ppr=0.85,
            tol=1e-6,
            pruning_mode="off",
        )
        assert res_off.pruned_bplan is False
        assert res_off.active_node_count == g.node_count
        assert res_off.l1_norm == pytest.approx(1.0, abs=1e-12)

        # In "always" mode on a small cap (e.g. max_ego_nodes=25)
        res_always = g.compute_ppr(
            ["hub_seed"],
            pruning_mode="always",
            ego_radius=2,
            max_ego_nodes=25,
        )
        assert res_always.pruned_bplan is True
        assert res_always.active_node_count <= 25
        assert res_always.l1_norm == pytest.approx(1.0, abs=1e-12)

    def test_parameter_validation(self) -> None:
        with pytest.raises(ValueError):
            CausalConceptGraph(min_cooccurrence=0)
        with pytest.raises(ValueError):
            CausalConceptGraph(min_cooccurrence=True)

        g = CausalConceptGraph()
        g.ingest_turn(_turn("T1", 0, 1.0), ["a"], ["b"])

        with pytest.raises(ValueError):
            g.compute_ppr(["a"], alpha_ppr=1.0)
        with pytest.raises(ValueError):
            g.compute_ppr(["a"], tol=0.0)
        with pytest.raises(ValueError):
            g.compute_ppr(["a"], max_iter=0)
        with pytest.raises(ValueError):
            g.compute_ppr(["a"], pruning_mode="invalid")  # type: ignore[arg-type]

        nx_g = g.to_networkx()
        with pytest.raises(ValueError):
            g.extract_ego_subgraph(nx_g, ["a"], radius=0)
        with pytest.raises(ValueError):
            g.extract_ego_subgraph(nx_g, ["a"], max_nodes=0)
        assert g.extract_ego_subgraph(nx_g, ["missing"]).number_of_nodes() == 0
