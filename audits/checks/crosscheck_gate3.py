"""Exact numerical cross-check of independently recomputed Gate 3 stats vs
results/tables/statistical_summary.json, README.md, BENCHMARK_REPORT.md,
paper/main.tex, and paper/manuscript_tr.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statsmodels.stats.multitest import multipletests

ROOT = Path(r"C:\Users\Cem\Projects\cogmem-mcdm")


def main() -> int:
    g3 = json.loads((ROOT / "audits/checks/gate3_results.json").read_text(encoding="utf-8"))["recomputed_stats"]
    ss = json.loads((ROOT / "results/tables/statistical_summary.json").read_text(encoding="utf-8"))

    mismatches: list[str] = []
    checked_cells = 0

    # 1. Retrieval overall_summaries (5 arms x 4 metrics x {mean, ci_low, ci_high})
    ss_map = {(r["group"]["arm_id"], r["metric"]): r for r in ss["retrieval_ablation"]["overall_summaries"]}
    for arm, ad in g3["retrieval_arms"].items():
        for metric in ("mrr", "recall_at_5", "tcr", "latency_ms"):
            mine = ad[metric]
            theirs = ss_map[(arm, metric)]
            for fld in ("mean", "ci_low", "ci_high"):
                checked_cells += 1
                if not math.isclose(mine[fld], theirs[fld], rel_tol=1e-6, abs_tol=1e-6):
                    mismatches.append(f"RET {arm}/{metric}/{fld}: mine={mine[fld]:.8f} vs theirs={theirs[fld]:.8f}")

    # 2. H1a Wilcoxon p_raw, p_holm, mean_diff (2-test family: arm4 vs arm2, arm4 vs arm3)
    h1a_tests = ss["retrieval_ablation"]["h1a"]["comparisons"]
    my_ret = {r["comparison"]: r for r in g3["retrieval_wilcoxon"]}
    h1a_pvals = [my_ret["arm4_vs_arm2"]["p_raw"], my_ret["arm4_vs_arm3"]["p_raw"]]
    _, h1a_pholm, _, _ = multipletests(h1a_pvals, alpha=0.05, method="holm")
    h1a_exp = {
        "arm4_vs_arm2": (my_ret["arm4_vs_arm2"]["p_raw"], float(h1a_pholm[0]), my_ret["arm4_vs_arm2"]["mean_diff"]),
        "arm4_vs_arm3": (my_ret["arm4_vs_arm3"]["p_raw"], float(h1a_pholm[1]), my_ret["arm4_vs_arm3"]["mean_diff"]),
    }
    for t in h1a_tests:
        if t.get("metric") == "mrr":
            comp = f"{t['arm_a']}_vs_{t['arm_b']}"
            if comp in h1a_exp:
                pr, ph, md = h1a_exp[comp]
                checked_cells += 3
                p_theirs = t.get("p_value", t.get("p_raw"))
                ph_theirs = t.get("p_adjusted", t.get("p_holm"))
                if not math.isclose(pr, p_theirs, rel_tol=1e-6, abs_tol=1e-12):
                    mismatches.append(f"H1a {comp} p_raw: mine={pr} vs theirs={p_theirs}")
                if not math.isclose(ph, ph_theirs, rel_tol=1e-6, abs_tol=1e-12):
                    mismatches.append(f"H1a {comp} p_holm: mine={ph} vs theirs={ph_theirs}")
                if not math.isclose(md, t["mean_diff"], rel_tol=1e-6, abs_tol=1e-6):
                    mismatches.append(f"H1a {comp} mean_diff: mine={md} vs theirs={t['mean_diff']}")

    # 3. H1b LLM CR% per-model means, CIs, and Wilcoxon p_raw & mean_diff
    llm_map = {}
    for r in ss["llm_generation"]["summaries"]:
        g = r.get("group", {})
        if r.get("metric") in ("cr_pct", "external_cr_pct") and g.get("dataset", "tr_rules") == "tr_rules" and "model_name" in g and "arm_id" in g:
            llm_map[(g["model_name"], g["arm_id"])] = r
    for m, arms_d in g3["llm_cr_tr_rules"].items():
        for arm, ad in arms_d.items():
            if (m, arm) not in llm_map:
                mismatches.append(f"CR {m}/{arm} missing from llm_generation.summaries")
                continue
            theirs = llm_map[(m, arm)]
            checked_cells += 3
            if not math.isclose(ad["cr_pct_mean"], theirs["mean"], rel_tol=1e-6, abs_tol=1e-6):
                mismatches.append(f"CR {m}/{arm} mean: mine={ad['cr_pct_mean']} vs theirs={theirs['mean']}")
            if not math.isclose(ad["ci_low"], theirs["ci_low"], rel_tol=1e-6, abs_tol=1e-6):
                mismatches.append(f"CR {m}/{arm} ci_low: mine={ad['ci_low']} vs theirs={theirs['ci_low']}")
            if not math.isclose(ad["ci_high"], theirs["ci_high"], rel_tol=1e-6, abs_tol=1e-6):
                mismatches.append(f"CR {m}/{arm} ci_high: mine={ad['ci_high']} vs theirs={theirs['ci_high']}")

    my_cr = {r["model"]: r for r in g3["llm_cr_wilcoxon"]}
    for t in ss["llm_generation"]["h1b"]["comparisons"]:
        m = t.get("model_name") or t.get("label") or t.get("scope") or ""
        matched_m = next((k for k in my_cr if k in str(m)), None)
        if matched_m is not None:
            mine = my_cr[matched_m]
            checked_cells += 2
            p_theirs = t.get("p_value", t.get("p_raw"))
            if not math.isclose(mine["p_raw"], p_theirs, rel_tol=1e-6, abs_tol=1e-12):
                mismatches.append(f"H1b {matched_m} p_raw: mine={mine['p_raw']} vs theirs={p_theirs}")
            if not math.isclose(mine["mean_diff"], t["mean_diff"], rel_tol=1e-6, abs_tol=1e-6):
                mismatches.append(f"H1b {matched_m} mean_diff: mine={mine['mean_diff']} vs theirs={t['mean_diff']}")

    # 4. Headline numbers in docs & paper
    key_tokens = ["0.8584", "0.6708", "62.64", "71.25", "94.77"]
    doc_misses: list[str] = []
    for rel in ("README.md", "BENCHMARK_REPORT.md", "paper/main.tex", "paper/manuscript_tr.md"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for tok in key_tokens:
            checked_cells += 1
            if tok not in txt:
                doc_misses.append(f"{rel} missing {tok}")

    print(f"CHECKED_CELLS={checked_cells}")
    print(f"STAT_MISMATCHES={len(mismatches)}")
    for x in mismatches:
        print("  MISMATCH:", x)
    print(f"DOC_MISSES={len(doc_misses)}")
    for x in doc_misses:
        print("  DOC_MISS:", x)
    return 0 if (not mismatches and not doc_misses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
