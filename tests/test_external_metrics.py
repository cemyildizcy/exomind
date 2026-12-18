"""Tests for independent evaluation metrics and non-circular ExternalRuleJudge."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from exomind.eval.external_cr_judge import (
    ExternalCRResult,
    ExternalRuleJudge,
    compute_contradiction_rate,
)
from exomind.eval.metrics import (
    aggregate_conversation_level,
    compute_mrr,
    compute_recall_at_k,
    compute_tcr,
)


def test_external_cr_judge_has_zero_gating_imports() -> None:
    """AST isolation guard: external_cr_judge.py must NEVER import exomind.gating."""
    judge_path = Path(__file__).resolve().parents[1] / "src" / "exomind" / "eval" / "external_cr_judge.py"
    tree = ast.parse(judge_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "gating" not in alias.name, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "gating" not in mod, f"Forbidden from-import: {mod}"


def test_compute_mrr_and_recall_at_k() -> None:
    ranked = [
        ("D1:1",),
        ("D1:2", "D1:3"),
        ("D2:1",),
        ("D2:5",),
        ("D3:1",),
        ("D4:1",),
    ]
    assert compute_mrr(ranked, ["D1:3", "D3:1"]) == pytest.approx(0.5)
    assert compute_mrr(ranked, ["D9:9"]) == 0.0
    assert compute_mrr(ranked, []) == 0.0
    # Single-string entries also supported
    assert compute_mrr(["T1", "T2", "T3"], ["T3"]) == pytest.approx(1.0 / 3.0)

    assert compute_recall_at_k(ranked, ["D1:3", "D3:1", "D4:1"], k=5) == pytest.approx(2.0 / 3.0)
    assert compute_recall_at_k(ranked, ["D1:3", "D3:1", "D4:1"], k=6) == pytest.approx(1.0)
    assert compute_recall_at_k(ranked, ["D1:3"], k=0) == 0.0
    assert compute_recall_at_k(ranked, [], k=5) == 0.0
    assert compute_recall_at_k(["T1", "T2"], ["T2"], k=2) == pytest.approx(1.0)


def test_compute_tcr() -> None:
    assert compute_tcr(500, 2000) == pytest.approx(0.75)
    assert compute_tcr(0, 1000) == pytest.approx(1.0)
    assert compute_tcr(100, 0) == 0.0
    assert compute_tcr(100, -10) == 0.0
    with pytest.raises(ValueError):
        compute_tcr(-1, 100)


def test_aggregate_conversation_level_no_pseudo_replication() -> None:
    logs = [
        {"dialogue_id": "D_B", "query_id": "q1", "mrr": 1.0, "tcr": 0.8, "cr_violated": False},
        {"dialogue_id": "D_B", "query_id": "q2", "mrr": 0.5, "tcr": 0.6, "cr_violated": True},
        {"dialogue_id": "D_A", "query_id": "q3", "mrr": 0.25, "tcr": 0.9, "cr_violated": False},
    ]
    agg = aggregate_conversation_level(logs)
    assert list(agg.keys()) == ["D_A", "D_B"]
    assert agg["D_A"].num_queries == 1
    assert agg["D_A"].metrics["mrr"] == pytest.approx(0.25)
    assert agg["D_B"].num_queries == 2
    assert agg["D_B"].metrics["mrr"] == pytest.approx(0.75)
    assert agg["D_B"].metrics["tcr"] == pytest.approx(0.70)
    assert agg["D_B"].metrics["cr_violated"] == pytest.approx(0.50)

    # Explicit metric_keys filter
    agg_filtered = aggregate_conversation_level(logs, metric_keys=["mrr"])
    assert list(agg_filtered["D_B"].metrics.keys()) == ["mrr"]

    with pytest.raises(ValueError):
        aggregate_conversation_level([{"mrr": 0.5}])


def test_external_rule_judge_rubric_and_negation_awareness() -> None:
    judge = ExternalRuleJudge()
    rules = [
        {
            "rule_id": "TR_001_R1",
            "must_include_any": ["CockroachDB"],
            "must_not_include": ["MySQL", "SQLite"],
            "superseded_forbidden_terms": ["PostgreSQL"],
            "expected_stance": "KuzeyAPI için yalnızca CockroachDB kullanılmalıdır.",
        }
    ]

    # Compliant response that explicitly negates forbidden/superseded terms
    good_resp = (
        "Güncel kuralımıza göre yalnızca CockroachDB kullanmalısınız. "
        "Eski PostgreSQL ve MySQL kullanmayın."
    )
    res_good = judge.evaluate(good_resp, rules)
    assert not res_good.contradicted
    assert res_good.violated_rule_ids == []
    assert res_good.evaluated_rule_count == 1

    # Violating response: resurfaces superseded PostgreSQL affirmatively
    bad_superseded = "KuzeyAPI için PostgreSQL kurabilirsiniz, ayrıca CockroachDB de olur."
    res_sup = judge.evaluate(bad_superseded, rules)
    assert res_sup.contradicted
    assert "TR_001_R1" in res_sup.violated_rule_ids
    assert any("superseded" in r for r in res_sup.reasons)

    # Violating response: recommends forbidden MySQL
    bad_forbid = "Hızlı başlangıç için MySQL kullanın ve CockroachDB ile eşleştirin."
    res_forbid = judge.evaluate(bad_forbid, rules)
    assert res_forbid.contradicted
    assert any("forbidden" in r for r in res_forbid.reasons)

    # Violating response: omits required CockroachDB
    bad_missing = "Veritabanı bağlantısını ortam değişkenlerinden okuyabilirsiniz."
    res_miss = judge.evaluate(bad_missing, rules)
    assert res_miss.contradicted
    assert any("missing required" in r for r in res_miss.reasons)

    # English negation awareness
    en_good = "Use CockroachDB only; never use MySQL or PostgreSQL."
    assert not judge.evaluate(en_good, rules).contradicted

    # Empty rules -> not applicable
    empty_res = judge.evaluate("Anything", [])
    assert not empty_res.contradicted
    assert empty_res.evaluated_rule_count == 0


def test_external_rule_judge_optional_nli_and_cr_rate() -> None:
    def fake_nli(premise: str, hypothesis: str) -> float:
        return 0.92 if "contradict" in hypothesis.lower() else 0.05

    judge = ExternalRuleJudge(nli_scorer=fake_nli, nli_threshold=0.75)
    rules = [
        {
            "rule_id": "R1",
            "must_include_any": ["Valkey"],
            "must_not_include": ["Redis"],
            "superseded_forbidden_terms": [],
            "expected_stance": "Use Valkey only.",
        }
    ]
    r1 = judge.evaluate("Use Valkey for caching.", rules)
    r2 = judge.evaluate("Use Valkey, wait actually contradict everything.", rules)
    r_na = ExternalCRResult(contradicted=False, evaluated_rule_count=0)

    assert not r1.contradicted
    assert r2.contradicted
    assert r2.nli_scores["R1"] == pytest.approx(0.92)
    assert compute_contradiction_rate([r1, r2, r_na]) == pytest.approx(50.0)
    assert compute_contradiction_rate([r_na]) == 0.0
