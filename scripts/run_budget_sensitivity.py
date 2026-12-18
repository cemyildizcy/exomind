"""Phase 3A Step 4 (Refactored 10x Fast): RQ3 Budget Sensitivity sweep across B in {500, 1000, 1500, 2000}."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_ablation_matrix import (  # noqa: E402
    ARMS,
    CACHE_DIR,
    CALIBRATION_PATH,
    RAW_LOGS_DIR,
    CachedDialogue,
    CachedQueryRetrieval,
    evaluate_cached_dialogue,
    load_cached_vectors,
    load_test_samples,
    prepare_dialogue_cache,
)
from exomind.tokenization import TiktokenCounter  # noqa: E402

BUDGETS: tuple[int, ...] = (500, 1000, 1500, 2000)


def main() -> None:
    RAW_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    w_full = (frozen["arm4_arm5"]["w1"], frozen["arm4_arm5"]["w2"], frozen["arm4_arm5"]["w3"])
    s0_full = float(frozen["arm4_arm5"]["s0_hours"])
    beta_full = float(frozen["arm4_arm5"]["beta"])
    w_arm3 = (frozen["arm3_graph_only"]["w1"], 0.0, frozen["arm3_graph_only"]["w3"])

    # Reuse cached (HNSW, PPR) dialogues from run_ablation_matrix.py if available
    t_prep = time.perf_counter()
    cache_pkl = CACHE_DIR / "test_retrieval_cache.pkl"
    if cache_pkl.exists():
        with cache_pkl.open("rb") as pfh:
            cached_dialogues = pickle.load(pfh)
        print(f"[budget] Loaded {len(cached_dialogues)} cached test dialogues from {cache_pkl} in {time.perf_counter() - t_prep:.1f}s.", flush=True)
    else:
        test_samples = load_test_samples()
        vec_map = load_cached_vectors(test_samples)
        tokenizer = TiktokenCounter("cl100k_base")
        cached_dialogues = [prepare_dialogue_cache(s, vec_map, tokenizer) for s in test_samples]
        print(f"[budget] Prepared {len(cached_dialogues)} test dialogues in {time.perf_counter() - t_prep:.1f}s.", flush=True)

    out_path = RAW_LOGS_DIR / "budget_sensitivity_test.jsonl"
    t0 = time.perf_counter()
    total_rows = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for budget in BUDGETS:
            for arm_id in ARMS:
                b_t0 = time.perf_counter()
                w = w_arm3 if arm_id == "arm3" else w_full
                dlg_mrrs: list[float] = []
                dlg_tcrs: list[float] = []
                for cd in cached_dialogues:
                    rows = evaluate_cached_dialogue(
                        cd,
                        arm_id=arm_id,
                        seed=42,
                        budget_total=budget,
                        weights=w,
                        s0_hours=s0_full,
                        beta=beta_full,
                    )
                    for r in rows:
                        assert r["l_used"] <= budget
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total_rows += len(rows)
                    if rows:
                        dlg_mrrs.append(sum(r["mrr"] for r in rows) / len(rows))
                        dlg_tcrs.append(sum(r["tcr"] for r in rows) / len(rows))
                print(
                    f"[budget] B={budget} arm={arm_id} "
                    f"dlg_MRR={np.mean(dlg_mrrs):.4f} dlg_TCR={np.mean(dlg_tcrs):.4f} "
                    f"({time.perf_counter() - b_t0:.2f}s)",
                    flush=True,
                )

    print(
        f"[budget] Wrote {total_rows} rows to {out_path} in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
