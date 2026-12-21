# Benchmarks: scope of each number

Evaluated on an 80% `dialogue_id`-disjoint hold-out split (`N = 464` dialogues, `3,257` queries, 3 seeds, `B = 1000`). Full 5-arm ablation tables, Wilcoxon signed-rank tests, Holm-Bonferroni corrections, Bootstrap 95% CIs, and hardware logs live in [BENCHMARK_REPORT.md](https://github.com/cemyildizcy/exomind/blob/master/BENCHMARK_REPORT.md) and [paper/main.pdf](https://github.com/cemyildizcy/exomind/blob/master/paper/main.pdf).

| Metric | Verified Result | Exact Scope |
| --- | --- | --- |
| **FTS5 + Causal PPR Latency** | **`19.8 ms`** mean (`19.83 ms`) | Overall 80% hold-out ablation (`N = 464`, `3,257` queries, cached embeddings, `B = 1000`) |
| **Retrieval Gain vs. Semantic-Only** | **`+0.1876` MRR** (`0.8584` vs. `0.6708`) | Full Cognitive MCDM (Arm 4) vs. Semantic-Only (Arm 2), Wilcoxon `p_holm = 3.08e-55`, `r_rb = +0.896` |
| **Long-Horizon Token Compression** | **`94.77%` TCR** | LoCoMo long-horizon dialogues at `B = 1000` (`46.28%` pooled overall TCR at `B = 500` with `0.8567` MRR) |
| **Deterministic Rule-Lane Protection** | **`CR = 0.000`** (`ω = 5.0`) | Hard-pinned `RULE` lane (`B_rule <= 250` benchmark/paper invariant), write-time supersession, `0` budget/leakage violations across `116,553` logged rows. The product hook lane is separate and configurable (`rule_lane_tokens`, default unlimited). |
| **Honest Limit — Frozen 7B–8B Local LLMs** | `62.64%` (`llama3:8b`) / `71.25%` (`qwen2.5:7b`) external CR | End-to-end `tr_rules` (`N = 40`, `-5.90 pp` pooled vs. Arm 4, `p_holm = 0.7055`): memory retrieval fixes context, not weak base model instruction-following |

**Publication Figures (`figures/`):**
- [fig1_ablation_mrr_recall.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig1_ablation_mrr_recall.png) — 5-Arm retrieval ablation (MRR & Recall@5)
- [fig2_rule_contradiction_cr.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig2_rule_contradiction_cr.png) — External Rule Contradiction Rate across Arms 1–5
- [fig3_pareto_budget_sensitivity.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig3_pareto_budget_sensitivity.png) — Token Budget Sensitivity & MRR–TCR Pareto frontier
- [fig4_explainable_mcdm_eta.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig4_explainable_mcdm_eta.png) — Explainable MCDM criterion attribution (`η_sem`, `η_temp`, `η_graph`)
- [fig5_ebbinghaus_consolidation_ppr.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig5_ebbinghaus_consolidation_ppr.png) — Ebbinghaus retention curves & sparse CSR PPR scaling
