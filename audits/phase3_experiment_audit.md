# Gate 2 Audit Report (IP3 Real GPU Experiments) — ExoMind

- **Auditor:** `ethan-verifier` (Independent Zero-Code Auditor)
- **Project Root:** `<repo-root>`
- **Verification Harness:** `audits/checks/verify_gate2.py` (output JSON: `audits/checks/gate2_results.json`)
- **Verdict:** **PASS**

---

## 1. Optuna Val-Only Isolation & Simplex Verification

- **Files Audited:** `results/calibration/frozen_params.json`, `results/calibration/optuna_trials.json`, `scripts/run_calibration.py`
- **Split Isolation:** `split == "val"` strictly enforced (`116` Val dialogues, `941` Val queries); static check of `scripts/run_calibration.py` confirmed zero access to `split == "test"`.
- **0.05-Step Simplex & Parameter Bounds (`n_trials = 50`, `seed = 42`):**
  - `arm4_arm5`: `(w1=0.50, w2=0.05, w3=0.45)`, `S_0 = 450.494 h`, `beta = 0.6928` (`best_val_mrr = 0.8626`).
  - `arm3_graph_only`: `(w1=0.55, w2=0.00, w3=0.45)` (`best_val_mrr = 0.8640`).
  - `msc_only_r3`: `(w1=0.50, w2=0.10, w3=0.40)`, `S_0 = 586.137 h`, `beta = 0.1361` (`best_val_mrr = 0.8819`).
- **Status:** **PASS**

---

## 2. Real `BAAI/bge-m3` Embedding Cache Audit

- **File Audited:** `data/cache/bge_m3_embeddings.sqlite`
- **Findings:** Table `embedding_cache` contains **43,083** real `BAAI/bge-m3` 1024-dimensional float vectors, L2-normalized (`||v||_2 = 1.0000` across sampled rows, zero constant/mocked embeddings).
- **Status:** **PASS**

---

## 3. Retrieval Ablation (5-Arm x 3-Seed) & RQ3 Budget Sensitivity Logs

- **`results/raw_logs/retrieval_ablation_test.jsonl`:**
  - **Row Count:** **48,855** rows (`9,771` per arm across `arm1..arm5`; `16,285` per seed across `{42, 100, 2026}`; `B = 1000`).
  - **Dataset Breakdown:** `msc = 24,960`, `locomo = 22,230`, `tr_rules = 1,665` (all strictly Hold-Out Test `dialogue_id`s).
  - **Invariants:** Val `dialogue_id` leaks = **0**; `l_used > budget_total` violations = **0**; `budget_rule_used` violations (`> 250` or non-zero in `arm1..arm4`) = **0**; NaN/Inf values = **0**.
- **`results/raw_logs/budget_sensitivity_test.jsonl`:**
  - **Row Count:** **65,140** rows (`13,028` per arm across `arm1..arm5`; `16,285` per budget across `B in {500, 1000, 1500, 2000}`; `seed = 42`).
  - **Invariants:** Val `dialogue_id` leaks = **0**; `l_used > budget_total` violations = **0**; `budget_rule_used` violations = **0**; NaN/Inf values = **0**.
- **Status:** **PASS**

---

## 4. Real Frozen GPU LLM Generation & Non-Circular External CR% Audit

- **`results/raw_logs/llm_generation_test.jsonl`:**
  - **Row Count:** **2,558** real LLM generations (`1,279` `llama3:8b` + `1,279` `qwen2.5:7b` on RTX 5060 CUDA).
  - **Arm & Dataset Breakdown:** `arm5 = 778`, `arm4 = 778`, `arm3 = 334`, `arm2 = 334`, `arm1 = 334`; `tr_rules = 1,998`, `msc = 400`, `locomo = 160`.
  - **Authenticity & Non-Mocking:** **2,026** unique natural-language responses (`79.2%` unique across 2,558 rows; post-#56 refreshed Arm 5 rows after excluding non-user Assistant turns from `M_rule`), median GPU generation latency `1,593.1 ms`, zero empty responses.
  - **Independent External CR Re-Verification:** Re-evaluated all **1,998** `tr_rules` responses directly using isolated `exomind.eval.external_cr_judge.ExternalRuleJudge` against gold `ground_truth_rules` from `data/processed/`. **Mismatches vs logged `external_cr_violated`: `0 / 1,998`**.
  - **Invariants:** Val `dialogue_id` leaks = **0**; `l_used > budget_total` violations = **0**.
- **Status:** **PASS**

---

## 5. Auxiliary Risk B-Plan Benchmarks (R2, R3, R4)

- `results/raw_logs/r2_ppr_benchmark.json`: Verified real LoCoMo full sparse CSR PPR vs 2-hop ego-graph (`max_nodes = 100`) latency and MRR comparison. **PASS**
- `results/raw_logs/r3_generalization_benchmark.json`: Verified real LoCoMo cross-dataset transfer (`msc_calibrated_transfer`, `joint_val_calibrated`, `entropy_dynamic_bplan`, `critic_dynamic_bplan`). **PASS**
- `results/raw_logs/r4_nli_ablation.json`: Verified real `cross-encoder/nli-deberta-v3-small` (`P > 0.85`) evaluation across all 666 `tr_rules` Arm 5 responses (`86.84%` FP reduction, deterministic FPR reduced from `0.9548` to `0.4551`, NLI FPR `0.0599`, mean NLI latency `210.44 ms`, transparent reporting of Turkish cross-lingual recall drop). **PASS**

---

**GATE 2 FINAL VERDICT: PASS** — All raw experimental logs are authentic, leak-free, budget-compliant (`L_used <= B` on 100% of 116,553 total logged rows), and ready for IP4 statistical analysis, figures, and paper generation.
