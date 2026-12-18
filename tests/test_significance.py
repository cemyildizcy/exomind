"""Unit tests for exomind.stats.significance (>95% coverage target)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from exomind.stats import (
    aggregate_by_dialogue,
    apply_holm_bonferroni,
    bootstrap_ci,
    evaluate_h1a,
    evaluate_h1b,
    load_jsonl,
    paired_bootstrap_diff_ci,
    paired_wilcoxon_test,
    run_paired_comparisons,
    summarize_arm_metrics,
)
from exomind.stats.significance import align_dialogue_pairs


def test_load_jsonl_valid_and_malformed(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(
        '\n{"dialogue_id": "d1", "mrr": 0.5}\n\n{"dialogue_id": "d2", "mrr": 1.0}\n',
        encoding="utf-8",
    )
    rows = load_jsonl(good)
    assert len(rows) == 2
    assert rows[0]["dialogue_id"] == "d1"

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not_json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_jsonl(bad_json)

    not_obj = tmp_path / "list.jsonl"
    not_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        load_jsonl(not_obj)


def test_aggregate_by_dialogue_prevents_pseudoreplication() -> None:
    rows = [
        {"dialogue_id": "d2", "arm_id": "arm4", "mrr": 0.8, "violated": True},
        {"dialogue_id": "d2", "arm_id": "arm4", "mrr": 0.4, "violated": False},
        {"dialogue_id": "d1", "arm_id": "arm4", "mrr": 1.0, "violated": False},
        {"dialogue_id": "d1", "arm_id": "arm2", "mrr": 0.2, "violated": True},
        {"dialogue_id": "d3", "arm_id": "arm4", "mrr": float("nan"), "violated": None},
        {"dialogue_id": "d4", "arm_id": "arm4", "mrr": "not-a-number"},
    ]
    agg_mrr = aggregate_by_dialogue(rows, "mrr", lambda r: r["arm_id"] == "arm4")
    assert list(agg_mrr.keys()) == ["d1", "d2"]
    assert math.isclose(agg_mrr["d1"], 1.0)
    assert math.isclose(agg_mrr["d2"], 0.6)

    agg_bool = aggregate_by_dialogue(rows, "violated", lambda r: r["arm_id"] == "arm4")
    assert math.isclose(agg_bool["d2"], 0.5)
    assert math.isclose(agg_bool["d1"], 0.0)

    with pytest.raises(ValueError, match="non-empty 'dialogue_id'"):
        aggregate_by_dialogue([{"dialogue_id": "   ", "mrr": 0.5}], "mrr")


def test_bootstrap_ci_determinism_and_validation() -> None:
    vals = [0.2, 0.4, 0.6, 0.8, 1.0]
    b1 = bootstrap_ci(vals, n_boot=1000, ci=0.95, seed=42)
    b2 = bootstrap_ci(vals, n_boot=1000, ci=0.95, seed=42)
    assert b1 == b2
    assert math.isclose(b1.mean, 0.6)
    assert b1.ci_low < b1.mean < b1.ci_high
    assert b1.to_dict()["seed"] == 42

    single = bootstrap_ci([0.75], n_boot=200, ci=0.95, seed=42)
    assert single.ci_low == single.mean == single.ci_high == 0.75
    assert single.std_err == 0.0

    with pytest.raises(ValueError, match="non-empty 1-D"):
        bootstrap_ci([])
    with pytest.raises(ValueError, match="n_boot must be positive"):
        bootstrap_ci([1.0], n_boot=0)
    with pytest.raises(ValueError, match="ci must be in"):
        bootstrap_ci([1.0], ci=1.0)


def test_paired_bootstrap_diff_ci() -> None:
    x = [0.8, 0.9, 0.7, 0.85, 0.95]
    y = [0.5, 0.6, 0.4, 0.55, 0.65]
    res = paired_bootstrap_diff_ci(x, y, n_boot=500, seed=42)
    assert math.isclose(res.mean, 0.3, rel_tol=1e-9)
    assert math.isclose(res.ci_low, 0.3, rel_tol=1e-9)
    assert math.isclose(res.ci_high, 0.3, rel_tol=1e-9)

    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_diff_ci([1.0, 2.0], [1.0])


def test_paired_wilcoxon_all_zero_and_directional_effects() -> None:
    # All-zero differences must not crash
    zeros = paired_wilcoxon_test([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5])
    assert zeros.all_zero_diff is True
    assert zeros.p_value == 1.0
    assert zeros.statistic == 0.0
    assert zeros.rank_biserial == 0.0
    assert zeros.to_dict()["n_nonzero"] == 0

    # Strictly positive differences -> rank-biserial = +1.0, small p
    x = np.linspace(0.6, 0.95, 20)
    y = x - 0.15
    pos = paired_wilcoxon_test(x, y)
    assert pos.all_zero_diff is False
    assert pos.p_value < 0.001
    assert math.isclose(pos.rank_biserial, 1.0)

    # Strictly negative differences -> rank-biserial = -1.0
    neg = paired_wilcoxon_test(y, x)
    assert math.isclose(neg.rank_biserial, -1.0)

    # Mixed differences with ties
    mixed = paired_wilcoxon_test([0.6, 0.5, 0.7, 0.4, 0.8], [0.5, 0.5, 0.6, 0.5, 0.5])
    assert -1.0 <= mixed.rank_biserial <= 1.0
    assert mixed.n_nonzero == 4

    with pytest.raises(ValueError, match="equal length"):
        paired_wilcoxon_test([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="Unsupported alternative"):
        paired_wilcoxon_test([1.0, 2.0], [0.5, 1.5], alternative="invalid")


def test_apply_holm_bonferroni() -> None:
    p_adj, rej = apply_holm_bonferroni([0.001, 0.02, 0.04, 0.50], alpha=0.05)
    assert len(p_adj) == 4
    assert rej == [True, False, False, False] or rej == [True, True, False, False]
    # Exact Holm-Bonferroni check:
    # sorted: 0.001*4=0.004, 0.02*3=0.06, 0.04*2=0.08, 0.50*1=0.50
    assert math.isclose(p_adj[0], 0.004, rel_tol=1e-9)
    assert math.isclose(p_adj[1], 0.06, rel_tol=1e-9)
    assert rej == [True, False, False, False]

    assert apply_holm_bonferroni([]) == ([], [])
    with pytest.raises(ValueError, match="alpha must be in"):
        apply_holm_bonferroni([0.01], alpha=1.2)


def test_align_dialogue_pairs_and_run_paired_comparisons() -> None:
    assert run_paired_comparisons([]) == []
    with pytest.raises(ValueError, match="No overlapping dialogue_ids"):
        align_dialogue_pairs({"d1": 0.5}, {"d2": 0.5})

    map_a = {f"d{i:02d}": 0.8 + 0.005 * i for i in range(15)}
    map_b = {f"d{i:02d}": 0.5 + 0.005 * i for i in range(15)}
    map_c = {f"d{i:02d}": 0.8 + 0.005 * i for i in range(15)}
    results = run_paired_comparisons(
        [
            {
                "comparison_id": "a_vs_b",
                "metric": "mrr",
                "arm_a": "arm4",
                "arm_b": "arm2",
                "scope": "overall",
                "map_a": map_a,
                "map_b": map_b,
            },
            {
                "comparison_id": "a_vs_c_equal",
                "metric": "mrr",
                "arm_a": "arm4",
                "arm_b": "arm3",
                "scope": "overall",
                "map_a": map_a,
                "map_b": map_c,
            },
        ],
        alpha=0.05,
        n_boot=200,
        seed=42,
    )
    assert len(results) == 2
    assert results[0].reject_h0 is True
    assert results[0].p_holm >= results[0].p_raw
    assert results[1].all_zero_diff is True
    assert results[1].reject_h0 is False
    assert results[0].to_dict()["n_dialogues"] == 15


def test_summarize_arm_metrics() -> None:
    rows = []
    for i in range(10):
        rows.append({"dialogue_id": f"d{i}", "arm_id": "arm4", "dataset": "msc", "mrr": 0.7 + 0.01 * i})
        rows.append({"dialogue_id": f"d{i}", "arm_id": "arm2", "dataset": "msc", "mrr": 0.5 + 0.01 * i})
    summaries = summarize_arm_metrics(
        rows,
        group_keys=("arm_id", "dataset"),
        metric_keys=("mrr", "missing_metric"),
        n_boot=200,
        seed=42,
    )
    assert len(summaries) == 2
    d0 = summaries[0].to_dict()
    assert d0["group"] == {"arm_id": "arm2", "dataset": "msc"}
    assert d0["n_dialogues"] == 10
    assert d0["ci_low"] < d0["mean"] < d0["ci_high"]


def test_evaluate_h1a_supported_and_unsupported() -> None:
    rows_pass = []
    for i in range(25):
        did = f"dlg_{i:03d}"
        rows_pass.append({"dialogue_id": did, "arm_id": "arm2", "budget_total": 1000, "mrr": 0.45 + 0.005 * i, "tcr": 0.55})
        rows_pass.append({"dialogue_id": did, "arm_id": "arm3", "budget_total": 1000, "mrr": 0.55 + 0.005 * i, "tcr": 0.55})
        rows_pass.append({"dialogue_id": did, "arm_id": "arm4", "budget_total": 1000, "mrr": 0.75 + 0.005 * i, "tcr": 0.62})

    ev_pass = evaluate_h1a(rows_pass, tcr_threshold=0.35, alpha=0.05, n_boot=300, seed=42, budget_total=1000)
    assert ev_pass.supported is True
    assert ev_pass.decision == "REJECT_H0a_SUPPORT_H1a"
    assert all(ev_pass.criteria_checks.values())
    assert json.loads(json.dumps(ev_pass.to_dict()))["supported"] is True

    # Low TCR fails H1a even with strong MRR gain
    rows_low_tcr = [
        {**r, "tcr": 0.20 if r["arm_id"] == "arm4" else r["tcr"]}
        for r in rows_pass
    ]
    ev_fail = evaluate_h1a(rows_low_tcr, tcr_threshold=0.35, alpha=0.05, n_boot=300, seed=42)
    assert ev_fail.supported is False
    assert ev_fail.decision == "FAIL_TO_REJECT_H0a"
    assert ev_fail.criteria_checks["arm4_tcr_meets_threshold"] is False


def test_evaluate_h1b_supported_and_unsupported() -> None:
    rows = []
    for i in range(25):
        did = f"tr_{i:03d}"
        for model in ("llama3:8b", "qwen2.5:7b"):
            rows.append(
                {
                    "dialogue_id": did,
                    "dataset": "tr_rules",
                    "arm_id": "arm4",
                    "model_name": model,
                    "external_cr_violated": True if i % 2 == 0 else (i % 3 == 0),
                }
            )
            rows.append(
                {
                    "dialogue_id": did,
                    "dataset": "tr_rules",
                    "arm_id": "arm5",
                    "model_name": model,
                    "external_cr_violated": False,
                }
            )

    ev_pass = evaluate_h1b(rows, alpha=0.05, n_boot=300, seed=42, dataset="tr_rules")
    assert ev_pass.supported is True
    assert ev_pass.decision == "REJECT_H0b_SUPPORT_H1b"
    assert len(ev_pass.comparisons) == 3  # overall + 2 models
    assert ev_pass.extra["arm5_cr_pct_mean"] == 0.0
    assert ev_pass.extra["arm4_cr_pct_mean"] > 50.0

    # Equal CR -> H0b not rejected
    rows_equal = [{**r, "external_cr_violated": False} for r in rows]
    ev_fail = evaluate_h1b(rows_equal, alpha=0.05, n_boot=300, seed=42, dataset="tr_rules")
    assert ev_fail.supported is False
    assert ev_fail.decision == "FAIL_TO_REJECT_H0b"
