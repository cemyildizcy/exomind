# ExoMind

**ExoMind**: Cognitive-Inspired Multi-Criteria Decision Making (MCDM) Memory Architecture for Budgeted Long-Term LLM Conversations (TÜBİTAK 2209-A).

`ExoMind` replaces flat top-$k$ semantic retrieval with a strictly causal, token-budgeted memory gate that jointly scores candidate memory cards along three orthogonal axes—dense semantic relevance ($C_{\text{sem}}$), Ebbinghaus/ACT-R temporal retention ($C_{\text{temp}}$), and causal concept-graph Personalized PageRank ($C_{\text{graph}}$)—paired with a dedicated rule-pinning budget and a deterministic single-pass contradiction gate.

- **Website & Docs:** [https://exomind.tr](https://exomind.tr) ([Documentation](https://exomind.tr/docs))
- **Full Paper (PDF):** [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex) | [Turkish manuscript](paper/manuscript_tr.md))
- **Benchmark & Hardware Audit:** [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- **Repository:** `https://github.com/cemyildizcy/exomind`

---

## Installation

Requires Python 3.11+ (Windows PowerShell 5.1 or Linux/macOS).

```bash
# From PyPI
pip install exomind

# Or directly from GitHub
pip install git+https://github.com/cemyildizcy/exomind.git
```

For local development and running the full test suite:

```bash
git clone https://github.com/cemyildizcy/exomind.git
cd exomind
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/
```

---

## Quick Start (`exomind` CLI)

Initialize a project-scoped `.exomind/` cognitive memory workspace (interactive in Turkish or English, storing initial invariant rules at `MemoryTier.RULE`, $\omega = 5.0$):

```bash
exomind init
```

Everyday commands:

```bash
# Inspect workspace profile, active rules, and card counts
exomind status

# Store a new memory turn or user constraint
exomind remember "Always use PostgreSQL for production storage, never SQLite."

# Retrieve ranked memory cards with explainable MCDM attribution (eta_sem, eta_temp, eta_graph)
exomind recall "Which database should we use in production?"

# Run the built-in end-to-end cognitive memory demonstration
exomind demo

# Print architecture & version details
exomind info
```

*(Backward-compatible `cogmem` CLI alias is also retained.)*

---

## Core Architecture & Formulation

Every conversation turn is stored in a three-tier cognitive store (`EPISODIC`, `SEMANTIC`, `RULE`) backed by Markdown cards, SQLite FTS5, a causal HNSW dense index (`BAAI/bge-m3`), and a directed causal concept graph. At query time $t_q$, only strictly past memory cards ($t_i < t_q$ and $\text{turn}_i < \text{turn}_q$) are eligible:

$$
S(c_i, q) = w_1^{\text{eff}} C_{\text{sem}}(c_i, q) + w_2^{\text{eff}} C_{\text{temp}}(c_i, t_q) + w_3^{\text{eff}} C_{\text{graph}}(c_i, q), \qquad \sum_{j=1}^{3} w_j^{\text{eff}} = 1
$$

- **Semantic Relevance ($C_{\text{sem}}$):** Min-max normalized cosine similarity over `BAAI/bge-m3` 1024-d L2-normalized embeddings.
- **Temporal Retention ($C_{\text{temp}}$):** Ebbinghaus/ACT-R decay $R(t) = \exp(-\Delta t / S_{\text{eff}})$ with discrete importance weighting $\omega \in \{1.0, 2.0, 3.0, 5.0\}$ and reinforcement stability $S_{\text{eff}} = S_0 \cdot \omega \cdot (1 + \beta \ln(1 + n))$.
- **Causal Concept Graph ($C_{\text{graph}}$):** Sparse Personalized PageRank (PPR) seeded from query entities over strictly causal concept edges; falls back cleanly to re-normalized $(w_1^{\text{eff}}, w_2^{\text{eff}})$ when no seed entities exist.
- **Explainable Attribution ($\eta$):** Each selected card exposes normalized criterion contributions $\eta_{\text{sem}} + \eta_{\text{temp}} + \eta_{\text{graph}} = 1$.
- **Strict Token Budget & Rule Pinning:** Active user constraints (`RULE`, $\omega = 5.0$) receive up to $B_{\text{rule}} \le 250$ tokens; remaining dynamic budget $B_{\text{dyn}} = B - B_{\text{rule}}$ is packed greedily by $S(c_i, q)$ with $L_{\text{used}} \le B$ enforced on 100% of queries.
- **Contradiction Gate (Arm 5):** Deterministic single-pass check against active user rules before returning the final response, evaluated by an independent, non-circular `ExternalRuleJudge`.

---

## Verified Hold-Out Test Results

All metrics below are computed programmatically from `results/raw_logs/` by `scripts/run_statistical_tests.py` using conversation-level aggregation (independent `dialogue_id` means, zero pseudo-replication), paired Wilcoxon signed-rank tests ($\alpha = 0.05$), Holm-Bonferroni adjustment, and 1,000-iteration Bootstrap 95% confidence intervals (`seed=42`). Hyperparameters were calibrated exclusively on the 20% validation split (`results/calibration/frozen_params.json`: Arm 4/5 $w = (0.50, 0.05, 0.45)$, $S_0 = 450.49\text{ h}$, $\beta = 0.6928$; Arm 3 $w = (0.55, 0.00, 0.45)$).

### 1. 5-Arm Retrieval Ablation (80% Hold-Out Test, $N=464$ Dialogues, 3,257 Queries, 3 Seeds, $B=1000$)

| Arm | Overall MRR [95% CI] | Overall Recall@5 [95% CI] | LoCoMo MRR | LoCoMo TCR% | Mean Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Arm 1 (Sliding Window) | 0.0650 [0.0614, 0.0689] | 0.0297 [0.0205, 0.0392] | 0.0045 | 94.75% | 0.01 |
| Arm 2 (Semantic-Only) | 0.6708 [0.6519, 0.6873] | 0.8463 [0.8288, 0.8634] | 0.3263 | 94.77% | 1.25 |
| Arm 3 (Semantic+Graph) | 0.8575 [0.8431, 0.8724] | 0.9532 [0.9408, 0.9651] | 0.4078 | 94.76% | 19.80 |
| **Arm 4 (Full Cognitive MCDM)** | **0.8584 [0.8442, 0.8729]** | **0.9527 [0.9403, 0.9642]** | **0.4073** | **94.77%** | **19.83** |
| Arm 5 (MCDM + Contradiction Gate) | 0.8291 [0.8121, 0.8457] | 0.9159 [0.8999, 0.9312] | 0.3460 | 94.76% | 19.80 |

- **Arm 4 vs. Arm 2 (MRR):** $\Delta\text{MRR} = +0.1876\;[+0.1698, +0.2033]$, Wilcoxon $p_{\text{holm}} = 3.08 \times 10^{-55}$, rank-biserial $r_{\text{rb}} = +0.896$ (statistically significant).
- **Arm 4 vs. Arm 3 (MRR):** $\Delta\text{MRR} = +0.0009\;[-0.0018, +0.0034]$, $p_{\text{holm}} = 0.2788$, $r_{\text{rb}} = +0.162$ (non-significant; causal graph accounts for the majority of the gain over Semantic-Only).
- **Token Compression (TCR):** At $B=1000$, long-horizon LoCoMo achieves **94.77%** compression (pooled overall TCR = 10.54% because short MSC/TR-Rules histories fit within 1,000 tokens). At $B=500$, pooled overall TCR reaches **46.28%** while Arm 4 retains **0.8567** MRR.
- **Explainable MCDM Shares (Arm 4 Overall):** $\eta_{\text{sem}} = 57.89\%$, $\eta_{\text{temp}} = 16.18\%$, $\eta_{\text{graph}} = 25.92\%$.

### 2. End-to-End Frozen Local GPU LLM External Contradiction Rate (`tr_rules`, $N=40$ Test Dialogues, $B=1000$)

| Frozen LLM | Arm 4 CR% [95% CI] | Arm 5 CR% [95% CI] | $\Delta\text{CR}$ (pp) | $p_{\text{raw}}$ | $p_{\text{holm}}$ | $r_{\text{rb}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| `llama3:8b` | 68.75 [60.83, 76.67]% | **62.64 [52.78, 71.94]%** | -6.11 | 0.2868 | 0.7055 | -0.201 |
| `qwen2.5:7b` | 76.94 [68.47, 84.59]% | **71.25 [62.50, 79.86]%** | -5.69 | 0.3200 | 0.7055 | -0.204 |
| **Pooled** | **72.85 [66.32, 80.00]%** | **66.94 [59.86, 74.31]%** | **-5.90** | **0.2352** | **0.7055** | **-0.218** |

Arm 5 reduces external rule contradictions consistently across both frozen 7B–8B models (~6 pp reduction; lowest CR% of all 5 arms on `llama3:8b`), though the paired test over $N=40$ independent dialogues does not cross $\alpha = 0.05$ (`FAIL_TO_REJECT_H0b`).

### Publication Figures (`figures/`)

- [fig1_ablation_mrr_recall.png](figures/fig1_ablation_mrr_recall.png) — 5-Arm orthogonal retrieval ablation (MRR & Recall@5 with 95% Bootstrap CIs)
- [fig2_rule_contradiction_cr.png](figures/fig2_rule_contradiction_cr.png) — External non-circular Rule Contradiction Rate (CR%) across Arms 1–5
- [fig3_pareto_budget_sensitivity.png](figures/fig3_pareto_budget_sensitivity.png) — RQ3 Token Budget Sensitivity & MRR–TCR Pareto frontier
- [fig4_explainable_mcdm_eta.png](figures/fig4_explainable_mcdm_eta.png) — Explainable MCDM criterion attribution ($\eta_{\text{sem}}, \eta_{\text{temp}}, \eta_{\text{graph}}$)
- [fig5_ebbinghaus_consolidation_ppr.png](figures/fig5_ebbinghaus_consolidation_ppr.png) — Calibrated Ebbinghaus retention curves & Risk R2 sparse CSR PPR benchmark

---

## Reproducibility

- **Windows (PowerShell 5.1):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1
  ```
- **Linux / macOS:**
  ```bash
  bash scripts/reproduce_all.sh
  ```
- **Cloud GPU Full Matrix (Risk R1 — 75K-generation scale & $L_{\text{raw}} \ge 16\text{K}$ stress test):**
  ```bash
  bash scripts/run_full_cloud_matrix.sh
  ```

---

## Repository Structure

```text
src/exomind/         ExoMind CLI & interactive TR/EN onboarding wizard
src/cogmem/          Core cognitive memory engine (backward-compatible `cogmem` import alias)
scripts/             Calibration, ablation, budget sensitivity, GPU LLM generation, stats, figures, repro
tests/               Unit, leakage, contradiction, onboarding, and statistical test suites
results/             Frozen validation params, B-plan benchmarks, and generated statistical tables
figures/             5 publication-ready figures (300 DPI PNG + vector PDF)
paper/               Compiled IEEE PDF (main.pdf), LaTeX source (main.tex, references.bib), Turkish manuscript
audits/              Independent Gate 1, Gate 2, and Gate 3 verification reports
```

---

## Licensing

- **Source Code:** MIT License ([LICENSE](LICENSE)).
- **Datasets & External Benchmarks:** Governed by their respective upstream licenses (including CC BY-NC 4.0 for LoCoMo and MIT/research terms for MSC); see [DATA_LICENSE.md](DATA_LICENSE.md).
