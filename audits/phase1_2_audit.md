# Gate 1 Audit Report (IP1 + IP2) — ExoMind

- **Auditor:** `ethan-verifier` (Independent Zero-Code Auditor)
- **Project Root:** `<repo-root>`
- **Verification Harness:** `audits/checks/verify_gate1.py` (output JSON: `audits/checks/gate1_results.json`)
- **Verdict:** **PASS**

---

## 1. Line-by-Line Mathematical Audit (PDF Equations 1–5)

| Equation / Requirement | Audited Source Files | Independent Verification Result | Status |
| --- | --- | --- | --- |
| **Eq. (1): Budget & Rule Tier** (`B = B_rule + B_dyn`, `B_rule <= 250`, last-write-wins same-entity revision, `>250` token overflow priority `omega=5.0` then `most-recently-triggered`, Arm 5 rule-tier exclusion from dynamic Top-K) | `src/exomind/gating/budget.py` (L50-196), `src/exomind/pipeline.py` (L348-368, L469-474) | Verified same-entity LWW (`r2` supersedes `r1`), overflow priority (`selected=['r4', 'r2']`, `200 <= 250`), Arm 5 `alloc_on=(200, 800)` vs Arms 2–4 `alloc_off=(0, 1000)`, and strict `MemoryTier.RULE` exclusion in `pool_cards`, `allowed_tiers`, and `pack_dynamic_budget`. | **PASS** |
| **Eq. (2): Ebbinghaus Temporal Retention** (`C_temp = exp(-(t - t_last)/S(m_i))`, `S(m_i) = S_0 * (1 + beta * ln(1 + n_i)) * omega(m_i)`, `t_{1/2} = S_0 * ln(2)`) | `src/exomind/cognitive/ebbinghaus.py` (L28-156) | Verified `compute_stability`, `compute_retention`, `half_life_hours`, causal timestamp guard (`t < t_last` raises `ValueError`), `reinforce_card`, and `maybe_consolidate_to_semantic`. Numerical `max_abs_err = 0.00e+00`. | **PASS** |
| **Eq. (3): Discrete Importance Weighting** (`omega in {1.0, 2.0, 3.0, 5.0}`, deterministic O(1) classifier + Stanza/Zemberek EN/TR roots) | `src/exomind/cognitive/importance.py` (L26-32, L202-394, L613-691) | Verified all 4 discrete `omega` values `{1.0, 2.0, 3.0, 5.0}` across EN & TR test cases, pure-Python `zemberek-python` initialization (zero JVM), local Stanza + offline fallback, and `omega=5.0` routing to `MemoryTier.RULE` with atomic `RuleProposition`. | **PASS** |
| **Eq. (4): Strict Causal Prefix & Sparse CSR PPR** (`tau < t`, `scipy.sparse.csr_matrix`, `alpha_ppr = 0.85`, dangling-node `L1=1` conservation, `< 1e-6` convergence, `V_q = empty` zero-seed flag, Risk R2 `ego_graph(r=2, max 100 nodes)`) | `src/exomind/cognitive/causal_graph.py` (L100-437) | AST confirmed `scipy.sparse.csr_matrix` with zero dense matrix ops. Verified future turn exclusion (`tau >= t`), `l1_norm = 1.00000000`, `l1_delta = 9.32e-07 < 1e-6`, `zero_seed=True` on empty `V_q`, and Risk R2 auto-pruning (`100 / 451` nodes `<= 100`). | **PASS** |
| **Eq. (5): Explainable MCDM, Calibration & Single-Pass Regen** (`[0,1]` norm, `w1+w2+w3=1`, `V_q=empty` proportional `w3 -> w1, w2`, `eta_sem + eta_temp + eta_graph == 1.0`, Risk R3 0.05-step simplex & CRITIC/Entropy B-plan, `max_regenerations <= 1`) | `src/exomind/gating/mcdm.py` (L14-246), `src/exomind/gating/calibration.py` (L12-154), `src/exomind/gating/contradiction.py` (L340-505), `src/exomind/pipeline.py` (L563-586) | Verified `eta` sum `== 1.0`, zero-seed proportional transfer (`(0.5,0.3,0.2) -> (0.625,0.375,0.0)` and Arm 3 `(0.6,0.0,0.4) -> (1.0,0.0,0.0)`), CRITIC & Shannon Entropy simplex weights, Optuna `split=="val"` guard + 0.05-step simplex, and `enforce_rules_with_single_pass_regen` hard-capped at `1` regeneration call. | **PASS** |

---

## 2. AST / Import Isolation Audit (Zero Circular Evaluation)

- `src/exomind/eval/external_cr_judge.py`: Scanned 9 imports via Python `ast` — **0 imports** from `exomind.gating` (or any internal gating module). **PASS**
- `src/exomind/gating/contradiction.py`: Scanned 13 imports via Python `ast` — **0 imports** from `exomind.eval`. **PASS**
- `src/exomind/cognitive/causal_graph.py`: Verified `scipy.sparse.csr_matrix` usage and absence of dense `to_numpy_array` / `todense`. **PASS**

---

## 3. Dataset Provenance & Zero Temporal/Split Leakage Audit

- **Raw Provenance Files Present:**
  - `data/locomo/locomo10.json` — **OK**
  - `data/msc/` (HuggingFace `nayohan/multi_session_chat` Parquet) — **OK**
  - `data/turkish_rules_50.jsonl` (50 multi-session Turkish rule-following chains) — **OK**
- **Volume & Split Disjointness (`data/processed/`):**
  - `locomo`: 2 Val (20.0%) / 8 Test (80.0%) — 10 dialogues
  - `msc`: 104 Val (20.0%) / 416 Test (80.0%) — 520 dialogues
  - `tr_rules`: 10 Val (20.0%) / 40 Test (80.0%) — 50 dialogues
  - **Grand Totals:** **580 dialogues** (`>= 550`) and **3,675 causal queries** (`>= 2,200`).
  - **Val/Test `dialogue_id` overlap:** **0** (strictly disjoint).
- **Zero Temporal & Index Leakage:**
  - Audited all **3,675 queries** across all **580 dialogues**.
  - Every `ground_truth_turn_id` exists in its dialogue and strictly satisfies `turn.ts_hours < query.query_ts_hours` AND `turn.turn_index < query.turn_index`.
  - **Leakage violations:** `0` | **Missing GT turns:** `0`. **PASS**

---

## 4. Full Pytest & Coverage Verification (`.venv`)

- Command: `.venv\Scripts\python.exe -m pytest --cov=exomind --cov-report=term-missing -q`
- Result: **78 passed, 0 failed** in 57.45s
- Total Coverage: **95%** (2,803 statements, 141 missed; threshold `>= 90%`) — **PASS**

---

## 5. Non-Blocking Observation (Informational Only)

- In `src/exomind/cognitive/causal_graph.py` (`_clean_concepts`, L49), normalization uses `raw.strip().lower()` rather than `tr_lower(raw.strip())`. Because `importance.py` already normalizes Turkish entities/roots via `tr_lower`, all pipeline inputs are unaffected; keeping this noted for awareness if raw uppercase Turkish strings are ever passed directly to `compute_ppr`.

---

**GATE 1 FINAL VERDICT: PASS** — Ready to proceed to IP3 Real GPU Experiments.
