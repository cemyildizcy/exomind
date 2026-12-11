# ExoMind (CogMem-MCDM) Benchmark & Statistical Audit Report

This report documents the empirical evaluation of **ExoMind** (built on the **CogMem-MCDM** core, TÜBİTAK 2209-A) on the 80% hold-out test split, including hardware specifications, local vs. cloud execution boundaries, conversation-level statistical significance tests, RQ3 budget sensitivity, and Risk R1–R4 contingency (B-plan) outcomes. Every numerical value in this document is generated directly from `results/raw_logs/` and `results/tables/statistical_summary.json`.

---

## 1. Hardware Audit & Local vs. Cloud Execution Boundary

| Component | Local Benchmark Environment | Cloud Scale-Out Target (`scripts/run_full_cloud_matrix.sh`) |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 5060 (8 GB VRAM, CUDA) | A100 / H100 / RTX 4090 (24–80 GB VRAM) |
| Embedding Model | `BAAI/bge-m3` FP16 via Ollama CUDA (43,083 cached 1024-d L2-normalized vectors) | `BAAI/bge-m3` FP16 |
| Frozen Local LLMs | `llama3:8b` (4-bit GGUF) & `qwen2.5:7b` (4-bit GGUF), `temperature=0.1`, `max_tokens=96` | Full 75K-generation matrix via vLLM / `llama.cpp` |
| Dataset Split | Strict `dialogue_id`-disjoint 20% Val (116 dialogues, 941 queries) / 80% Test (464 dialogues, 3,257 queries) | Identical split + $L_{\text{raw}} \ge 16\text{K}$ stress cohort |
| Logged Rows | **116,553 total rows** (48,855 retrieval ablation + 65,140 budget sensitivity + 2,558 real GPU LLM generations) | Full 5-arm × 3-seed × 2-LLM cross-product |
| Integrity Checks | **0** validation leaks, **0** $L_{\text{used}} > B$ violations, **0** rule-budget violations, **0 / 1,998** external CR judge mismatches | Same automated assertions |

**Risk R1 Local Scope Transparency:** On the 8 GB RTX 5060, full-scale retrieval ablation (`48,855` rows across all 464 test dialogues × 5 arms × 3 seeds) and RQ3 budget sensitivity (`65,140` rows across $B \in \{500, 1000, 1500, 2000\}$) executed at 100% scale. For end-to-end GPU LLM generation (`~1.6–2.3 s/gen`), we executed **2,558 real frozen-LLM generations** (`1,279` per model): all 40 `tr_rules` test dialogues (111 queries) across **Arms 4 & 5 × 3 seeds (`42, 100, 2026`)** for full $H_{1b}$ statistical power plus **Arms 1–3 × seed `42`**, alongside a stratified English hold-out cohort (20 MSC + 8 LoCoMo dialogues, 56 queries × Arms 1–5 × both models). Scaling to the full 75K-generation matrix and $L_{\text{raw}} \ge 16\text{K}$ long-context stress test is packaged as a single command in `scripts/run_full_cloud_matrix.sh`.

---

## 2. Validation-Only Optuna Calibration (`results/calibration/frozen_params.json`)

Optuna TPE (`50 trials`, `seed=42`, `split == "val"`, 116 dialogues / 941 queries, 0.05-step interior simplex with Dirichlet regularization $\alpha = 1.5$ and `min_steps = 1`):

| Configuration | $(w_1, w_2, w_3)$ | $S_0$ (hours) | $\beta$ | Best Val MRR |
| --- | --- | --- | --- | --- |
| `arm4_arm5` (Full Cognitive MCDM) | `(0.50, 0.05, 0.45)` | `450.49` | `0.6928` | `0.8626` |
| `arm3_graph_only` (Semantic + Graph) | `(0.55, 0.00, 0.45)` | `24.00` | `0.0000` | `0.8640` |
| `msc_only_r3` (Risk R3 Transfer) | `(0.50, 0.10, 0.40)` | `586.14` | `0.1361` | `0.8819` |

---

## 3. Hold-Out Retrieval Ablation (`B = 1000`, 3 Seeds, Conversation-Level)

All metrics are aggregated first to independent `dialogue_id` means to prevent pseudo-replication. 95% confidence intervals are computed via 1,000-iteration conversation-level Bootstrap (`seed=42`).

| Scope | Arm | $N$ | MRR [95% CI] | Recall@5 [95% CI] | TCR% [95% CI] | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | Arm 1 (Sliding Window) | 464 | 0.0650 [0.0614, 0.0689] | 0.0297 [0.0205, 0.0392] | 10.40 [9.19, 11.67]% | 0.01 |
| Overall | Arm 2 (Semantic-Only) | 464 | 0.6708 [0.6519, 0.6873] | 0.8463 [0.8288, 0.8634] | 10.67 [9.38, 11.97]% | 1.25 |
| Overall | Arm 3 (Semantic+Graph) | 464 | 0.8575 [0.8431, 0.8724] | 0.9532 [0.9408, 0.9651] | 10.55 [9.26, 11.93]% | 19.80 |
| Overall | Arm 4 (Full Cognitive MCDM) | 464 | **0.8584 [0.8442, 0.8729]** | 0.9527 [0.9403, 0.9642] | 10.54 [9.40, 11.84]% | 19.83 |
| Overall | Arm 5 (MCDM + Gate) | 464 | 0.8291 [0.8121, 0.8457] | 0.9159 [0.8999, 0.9312] | 12.28 [11.02, 13.69]% | 19.80 |
| MSC (EN) | Arm 2 (Semantic-Only) | 416 | 0.6760 [0.6575, 0.6931] | 0.8678 [0.8503, 0.8840] | 10.08 [9.22, 10.93]% | 1.27 |
| MSC (EN) | Arm 3 (Semantic+Graph) | 416 | 0.8854 [0.8733, 0.8975] | 0.9844 [0.9778, 0.9904] | 9.94 [9.13, 10.76]% | 12.41 |
| MSC (EN) | Arm 4 (Full Cognitive MCDM) | 416 | **0.8866 [0.8748, 0.8976]** | **0.9844 [0.9784, 0.9904]** | 9.94 [9.07, 10.76]% | 12.46 |
| LoCoMo (EN) | Arm 2 (Semantic-Only) | 8 | 0.3263 [0.3063, 0.3504] | 0.4254 [0.3959, 0.4519] | 94.77 [93.85, 95.49]% | 2.73 |
| LoCoMo (EN) | Arm 3 (Semantic+Graph) | 8 | **0.4078 [0.3894, 0.4301]** | **0.5080 [0.4844, 0.5334]** | 94.76 [93.81, 95.49]% | 445.52 |
| LoCoMo (EN) | Arm 4 (Full Cognitive MCDM) | 8 | 0.4073 [0.3888, 0.4292] | 0.4999 [0.4735, 0.5287] | **94.77 [93.82, 95.49]%** | 445.63 |
| TR-Rules (TR) | Arm 2 (Semantic-Only) | 40 | **0.6862 [0.6188, 0.7507]** | 0.7069 [0.6458, 0.7681] | 0.00% | 0.76 |
| TR-Rules (TR) | Arm 4 (Full Cognitive MCDM) | 40 | 0.6554 [0.5842, 0.7276] | 0.7139 [0.6542, 0.7709] | 0.00% | 11.38 |
| TR-Rules (TR) | Arm 5 (MCDM + Gate) | 40 | 0.6273 [0.5525, 0.7058] | 0.6757 [0.6118, 0.7458] | 10.03 [5.91, 14.22]% | 11.26 |

**Explainable MCDM Criterion Attribution (Overall Hold-Out Test):**
- Arm 2: $\eta_{\text{sem}} = 0.9799$, $\eta_{\text{temp}} = 0.0000$, $\eta_{\text{graph}} = 0.0000$
- Arm 3: $\eta_{\text{sem}} = 0.7029$, $\eta_{\text{temp}} = 0.0000$, $\eta_{\text{graph}} = 0.2955$
- Arm 4: $\eta_{\text{sem}} = 0.5789\;[0.5734, 0.5841]$, $\eta_{\text{temp}} = 0.1618\;[0.1590, 0.1646]$, $\eta_{\text{graph}} = 0.2592\;[0.2546, 0.2642]$
- Arm 5: $\eta_{\text{sem}} = 0.5756$, $\eta_{\text{temp}} = 0.1636$, $\eta_{\text{graph}} = 0.2608$

---

## 4. Formal Hypothesis Tests ($H_{0a}/H_{1a}$ and $H_{0b}/H_{1b}$)

Paired Wilcoxon signed-rank tests (`alpha = 0.05`) with Holm-Bonferroni adjustment and matched-pairs rank-biserial effect size ($r_{\text{rb}}$):

| Hypothesis / Comparison | Scope | Metric | $N$ | Mean A | Mean B | $\Delta$ [95% CI] | $p_{\text{raw}}$ | $p_{\text{holm}}$ | $r_{\text{rb}}$ | Reject $H_0$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `H1a_arm4_vs_arm2_mrr` | Overall | MRR | 464 | 0.8584 | 0.6708 | +0.1876 [+0.1698, +0.2033] | 1.54e-55 | **3.08e-55** | +0.896 | **YES** |
| `H1a_arm4_vs_arm3_mrr` | Overall | MRR | 464 | 0.8584 | 0.8575 | +0.0009 [-0.0018, +0.0034] | 0.2788 | 0.2788 | +0.162 | NO |
| `overall_arm4_vs_arm1_mrr` | Overall | MRR | 464 | 0.8584 | 0.0650 | +0.7934 [+0.7771, +0.8089] | 9.57e-78 | **2.11e-76** | +1.000 | **YES** |
| `overall_arm4_vs_arm2_r5` | Overall | Recall@5 | 464 | 0.9527 | 0.8463 | +0.1064 [+0.0902, +0.1205] | 1.29e-28 | **2.19e-27** | +0.884 | **YES** |
| `H1b_arm5_vs_arm4_cr_overall` | TR-Rules | External CR | 40 | 0.6694 | 0.7285 | -0.0590 [-0.1514, +0.0403] | 0.2352 | 0.7055 | -0.218 | NO |
| `H1b_arm5_vs_arm4_cr_llama3:8b` | TR-Rules | External CR | 40 | 0.6264 | 0.6875 | -0.0611 [-0.1792, +0.0695] | 0.2868 | 0.7055 | -0.201 | NO |
| `H1b_arm5_vs_arm4_cr_qwen2.5:7b` | TR-Rules | External CR | 40 | 0.7125 | 0.7694 | -0.0569 [-0.1722, +0.0486] | 0.3200 | 0.7055 | -0.204 | NO |

**Honest Empirical Interpretation:**
- **$H_{1a}$ Verdict (`FAIL_TO_REJECT_H0a` — Partial Support):** Arm 4 achieves a large, highly significant retrieval gain over Semantic-Only Arm 2 ($\Delta\text{MRR} = +0.1876$, $p_{\text{holm}} = 3.08 \times 10^{-55}$, $r_{\text{rb}} = +0.896$) and Sliding Window Arm 1 ($\Delta\text{MRR} = +0.7934$). On long-horizon LoCoMo, Arm 4 achieves **94.77% TCR** (well above 35%), and at $B=500$, pooled overall TCR reaches **46.28%** with virtually zero MRR loss (`0.8567` vs. `0.8584`). However, the incremental difference between Arm 4 and Arm 3 (Causal Graph without Ebbinghaus decay) is small and non-significant ($\Delta\text{MRR} = +0.0009$, $p_{\text{holm}} = 0.2788$), demonstrating that the causal concept graph ($C_{\text{graph}}$) drives the dominant share of multi-session retrieval gains on these benchmarks.
- **$H_{1b}$ Verdict (`FAIL_TO_REJECT_H0b` — Consistent Directional Reduction):** Arm 5 reduces external rule contradictions across both independent frozen LLMs (`llama3:8b`: `68.75% -> 62.64%`, `-6.11 pp`; `qwen2.5:7b`: `76.94% -> 71.25%`, `-5.69 pp`; pooled `-5.90 pp`), while cutting regeneration rate from 96.7% (pre-fix) to 47.4%–59.7%. With $N=40$ independent TR-Rules test dialogues, the paired difference does not achieve $p_{\text{holm}} < 0.05$ ($p_{\text{raw}} = 0.2352$), highlighting both sample-size power constraints and Turkish instruction-following limits of 4-bit 7B–8B models.

---

## 5. RQ3 Token Budget Sensitivity (`B in {500, 1000, 1500, 2000}`, $N=464$ Dialogues)

| Budget $B$ | Arm 1 MRR | Arm 2 MRR | Arm 3 MRR | Arm 4 MRR | Arm 4 TCR% | Arm 4 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.0313 | 0.6702 | 0.8573 | **0.8567** | **46.28%** | 20.22 |
| 1000 | 0.0650 | 0.6708 | 0.8575 | **0.8584** | 10.54% | 19.84 |
| 1500 | 0.0658 | 0.6709 | 0.8575 | **0.8584** | 2.48% | 19.86 |
| 2000 | 0.0658 | 0.6709 | 0.8575 | **0.8584** | 1.95% | 19.94 |

Arm 4 exhibits a flat accuracy plateau from $B=2000$ down to $B=500$ ($\Delta\text{MRR} = -0.0017$ while compression jumps from `1.95%` to `46.28%`), whereas Arm 1 (Sliding Window) loses over half its MRR (`0.0658 -> 0.0313`) at $B=500$.

---

## 6. Risk R2, R3, and R4 B-Plan Empirical Benchmarks

### Risk R2: Sparse CSR PPR vs. 2-Stage Ego-Graph Pruning (`results/raw_logs/r2_ppr_benchmark.json`)
Evaluated on 8 LoCoMo test dialogues (mean 1,424.4 graph nodes):
- **Full Sparse CSR PPR:** Mean latency `1073.26 ms` (p95 `1542.10 ms`), `MRR = 0.3965`, `Recall@5 = 0.5125`.
- **NetworkX 2-Hop Ego-Graph Pruning (`r=2, max 100 nodes`):** Mean latency `1572.55 ms` (p95 `2122.93 ms`), `MRR = 0.3498`, `Recall@5 = 0.4625` (`speedup = 0.68x`, `ΔMRR = -0.0467`).
- **Finding:** Python-level NetworkX subgraph extraction overhead exceeds SciPy CSR power iteration on ~1,400-node graphs and degrades MRR; full sparse CSR PPR is strictly superior unless ego-pruning is implemented natively in CSR/C++.

### Risk R3: Cross-Dataset Generalization MSC → LoCoMo (`results/raw_logs/r3_generalization_benchmark.json`)
Evaluated zero-shot on 8 LoCoMo test dialogues (`TCR = 94.76%`):
- **MSC-Calibrated Transfer `(0.50, 0.10, 0.40)`:** `MRR = 0.3514`, `Recall@5 = 0.4372` (**best**).
- **Joint-Val Calibrated `(0.50, 0.05, 0.45)`:** `MRR = 0.3460`, `Recall@5 = 0.4288`.
- **Entropy Dynamic B-Plan:** `MRR = 0.3171`, `Recall@5 = 0.3908`.
- **CRITIC Dynamic B-Plan:** `MRR = 0.2672`, `Recall@5 = 0.3148`.
- **Finding:** Simplex-regularized Optuna weights transfer cleanly across datasets without retraining, outperforming both unsupervised dynamic weighting schemes.

### Risk R4: NLI Secondary Contradiction Filter (`results/raw_logs/r4_nli_ablation.json`)
Evaluated on 666 `tr_rules` Arm 5 responses using `cross-encoder/nli-deberta-v3-small` ($P(\text{contradiction}) > 0.85$, mean NLI latency `210.44 ms`):
- **Deterministic Gate Only:** `TP=270, FP=76, TN=91, FN=229` (`Precision=0.7803`, `Recall=0.5411`, `FPR=0.4551`).
- **Deterministic + NLI Filter:** `TP=43, FP=10, TN=157, FN=456` (`Precision=0.8113`, `Recall=0.0862`, `FPR=0.0599`).
- **Finding:** The NLI filter cuts false positives by **86.84%** (`FP: 76 -> 10`), but English-centric DeBERTa-v3 suffers severe cross-lingual recall collapse on Turkish constraints (`0.5411 -> 0.0862`), motivating multilingual NLI (`mDeBERTa-v3-xnli`) in future work.
