"""Phase 3B: Real Frozen GPU LLM Generation, Contradiction Gate & Non-Circular External CR%.

Executes real 4-bit Ollama (llama.cpp) frozen LLM generation for both
``llama3:8b`` and ``qwen2.5:7b`` over:
  (a) ALL 40 Hold-Out Test dialogues of ``tr_rules`` (111 queries)
  (b) Stratified English Hold-Out Test cohort (20 MSC + 8 LoCoMo = 56 queries)
  (c) Risk R4 B-Plan NLI secondary filter ablation (``cross-encoder/nli-deberta-v3-small``)

Writes incrementally checkpointed UTF-8 JSONL to:
  - ``results/raw_logs/llm_generation_test.jsonl``
  - ``results/raw_logs/r4_nli_ablation.json``
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from exomind.config import ExoMindConfig
from exomind.contracts import DialogueBenchmarkSample, MemoryCard
from exomind.datasets.splitter import load_processed_samples
from exomind.embeddings.bge_m3 import BGEM3Encoder, EmbeddingCache, text_sha256
from exomind.eval.external_cr_judge import ExternalRuleJudge
from exomind.gating.contradiction import (
    DEFAULT_NLI_CONTRADICTION_THRESHOLD,
    LazyNLIScorer,
    check_rule_contradictions,
)
from exomind.gating.llm_backends import OllamaLlamaCppBackend
from exomind.pipeline import ArmId, ExoMindPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CALIBRATION_PATH = PROJECT_ROOT / "results" / "calibration" / "frozen_params.json"
OUT_JSONL = PROJECT_ROOT / "results" / "raw_logs" / "llm_generation_test.jsonl"
OUT_R4_JSON = PROJECT_ROOT / "results" / "raw_logs" / "r4_nli_ablation.json"

ALL_ARMS: tuple[ArmId, ...] = ("arm1", "arm2", "arm3", "arm4", "arm5")
DEFAULT_MODELS: tuple[str, ...] = ("llama3:8b", "qwen2.5:7b")
DEFAULT_SEEDS: tuple[int, ...] = (42, 100, 2026)


class CacheFirstBGEM3Provider:
    """Reads pre-computed BGE-M3 embeddings from SQLite without loading the model onto GPU.

    Falls back to CPU ``BGEM3Encoder`` only if an uncached text is encountered,
    ensuring RTX 5060 VRAM remains 100% free for Ollama 4-bit LLM generation.
    """

    def __init__(self, cache_dir: Path, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = model_name
        self._dim = 1024
        db_name = "bge_m3_embeddings.sqlite"
        if not (cache_dir / db_name).exists() and (cache_dir / "embeddings_cache.db").exists():
            db_name = "embeddings_cache.db"
        self._cache = EmbeddingCache(cache_dir, db_filename=db_name)
        self._fallback: BGEM3Encoder | None = None
        self._mem_cache: dict[str, np.ndarray] = {}

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, texts: list[str] | tuple[str, ...], batch_size: int | None = None) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        keys = [text_sha256(self.model_name, t) for t in texts]
        missing_keys = [k for k in keys if k not in self._mem_cache]
        if missing_keys:
            found = self._cache.get_many(missing_keys)
            self._mem_cache.update(found)

        still_missing_texts: list[str] = []
        still_missing_keys: list[str] = []
        for t, k in zip(texts, keys, strict=True):
            if k not in self._mem_cache:
                still_missing_texts.append(t)
                still_missing_keys.append(k)

        if still_missing_texts:
            if self._fallback is None:
                self._fallback = BGEM3Encoder(
                    model_name=self.model_name,
                    device="cpu",
                    use_fp16=False,
                    cache_dir=None,
                )
            vecs = self._fallback.encode(still_missing_texts, batch_size=batch_size)
            new_items = {k: vecs[i] for i, k in enumerate(still_missing_keys)}
            self._cache.put_many(new_items)
            self._mem_cache.update(new_items)

        out = np.vstack([self._mem_cache[k] for k in keys]).astype(np.float32, copy=False)
        self._dim = int(out.shape[1])
        return out

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


def load_frozen_params(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load frozen Val-calibrated params for full (Arms 4/5) and graph_only (Arm 3)."""
    default_full = {"w1": 0.50, "w2": 0.30, "w3": 0.20, "s0_hours": 48.0, "beta": 1.0}
    default_arm3 = {"w1": 0.70, "w2": 0.00, "w3": 0.30, "s0_hours": 24.0, "beta": 0.0}
    if not path.exists():
        print(f"[WARN] {path} not found; using default params.", flush=True)
        return default_full, default_arm3

    raw = json.loads(path.read_text(encoding="utf-8"))
    # Flexible schema handling for frozen_params.json
    full_block = (
        raw.get("full")
        or raw.get("arm5")
        or raw.get("arm4_arm5")
        or raw.get("best_params")
        or raw
    )
    if isinstance(full_block, dict) and "best_params" in full_block:
        full_block = full_block["best_params"]

    arm3_block = (
        raw.get("arm3_graph_only")
        or raw.get("graph_only")
        or raw.get("arm3")
        or default_arm3
    )
    if isinstance(arm3_block, dict) and "best_params" in arm3_block:
        arm3_block = arm3_block["best_params"]

    full_params = {
        "w1": float(full_block.get("w1", default_full["w1"])),
        "w2": float(full_block.get("w2", default_full["w2"])),
        "w3": float(full_block.get("w3", default_full["w3"])),
        "s0_hours": float(full_block.get("s0_hours", default_full["s0_hours"])),
        "beta": float(full_block.get("beta", default_full["beta"])),
    }
    arm3_params = {
        "w1": float(arm3_block.get("w1", default_arm3["w1"])),
        "w2": 0.0,
        "w3": float(arm3_block.get("w3", default_arm3["w3"])),
        "s0_hours": float(arm3_block.get("s0_hours", default_arm3["s0_hours"])),
        "beta": float(arm3_block.get("beta", default_arm3["beta"])),
    }
    return full_params, arm3_params


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str, str, str, int]]:
    """Return already-checkpointed ``(dialogue_id, query_id, arm_id, model_name, seed)`` keys."""
    done: set[tuple[str, str, str, str, int]] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add(
                    (
                        str(row["dialogue_id"]),
                        str(row["query_id"]),
                        str(row["arm_id"]),
                        str(row["model_name"]),
                        int(row["seed"]),
                    )
                )
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return done


def build_english_cohort() -> list[DialogueBenchmarkSample]:
    """Select stratified English Hold-Out Test cohort: 20 MSC + 8 LoCoMo (2 queries each = 56)."""
    msc_all = sorted(
        load_processed_samples(PROCESSED_DIR / "msc_test.jsonl"),
        key=lambda s: s.dialogue_id,
    )
    locomo_all = sorted(
        load_processed_samples(PROCESSED_DIR / "locomo_test.jsonl"),
        key=lambda s: s.dialogue_id,
    )

    cohort: list[DialogueBenchmarkSample] = []
    # Deterministic evenly spaced 20 MSC dialogues
    if len(msc_all) > 20:
        indices = np.linspace(0, len(msc_all) - 1, num=20, dtype=int).tolist()
        msc_selected = [msc_all[i] for i in indices]
    else:
        msc_selected = msc_all

    for sample in msc_selected + locomo_all:
        qs_sorted = sorted(sample.queries, key=lambda q: (q.query_ts_hours, q.turn_index, q.query_id))
        cohort.append(
            DialogueBenchmarkSample(
                dialogue_id=sample.dialogue_id,
                dataset=sample.dataset,
                split=sample.split,
                language=sample.language,
                turns=sample.turns,
                queries=qs_sorted[:2],
            )
        )
    return cohort


def precompute_dialogue_decisions(
    samples: list[DialogueBenchmarkSample],
    embedder: CacheFirstBGEM3Provider,
    full_params: dict[str, float],
    arm3_params: dict[str, float],
    budget_total: int = 1000,
    arms: tuple[ArmId, ...] = ALL_ARMS,
) -> dict[tuple[str, str, ArmId], dict[str, Any]]:
    """Pre-run deterministic causal retrieval for every (dialogue, query, arm) once.

    Retrieval is deterministic across LLM models and LLM seeds, so precomputing
    ``GateDecision`` + prompts avoids redundant SQLite/HNSW/PPR work and lets us
    dedicate 100% of wall-clock time to real GPU LLM inference.
    """
    cache: dict[tuple[str, str, ArmId], dict[str, Any]] = {}
    config = ExoMindConfig()

    for arm_id in arms:
        params = arm3_params if arm_id == "arm3" else full_params
        weights = (params["w1"], params["w2"], params["w3"])
        for sample in samples:
            pipe = ExoMindPipeline(
                config=config,
                embedder=embedder,
                use_nlp_models=False,
                s0_hours=params["s0_hours"],
                beta=params["beta"],
                weights=weights,
            )
            try:
                turns_sorted = sorted(
                    sample.turns, key=lambda t: (t.ts_hours, t.turn_index, t.turn_id)
                )
                queries_sorted = sorted(
                    sample.queries, key=lambda q: (q.query_ts_hours, q.turn_index, q.query_id)
                )
                cursor = 0
                n_turns = len(turns_sorted)
                for query in queries_sorted:
                    batch = []
                    while cursor < n_turns:
                        t = turns_sorted[cursor]
                        if t.ts_hours < query.query_ts_hours and t.turn_index < query.turn_index:
                            batch.append(t)
                            cursor += 1
                        else:
                            break
                    if batch:
                        pipe.ingest_turns(batch)

                    decision = pipe.select_memory(
                        query,
                        arm_id=arm_id,
                        budget_total=budget_total,
                    )
                    l_used = decision.budget_rule_used + decision.budget_dyn_used
                    assert l_used <= decision.budget_total, (
                        f"Budget violation on {sample.dialogue_id}/{query.query_id}/{arm_id}: "
                        f"l_used={l_used} > budget_total={decision.budget_total}"
                    )
                    sys_prompt, user_prompt = pipe.build_prompts(query, decision)
                    cache[(sample.dialogue_id, query.query_id, arm_id)] = {
                        "query": query,
                        "dataset": sample.dataset,
                        "decision": decision,
                        "system_prompt": sys_prompt,
                        "user_prompt": user_prompt,
                        "pinned_rules": list(decision.pinned_rules),
                    }
            finally:
                pipe.close()

    return cache


def run_r4_nli_ablation(
    jsonl_path: Path,
    decisions_cache: dict[tuple[str, str, ArmId], dict[str, Any]],
    out_path: Path,
) -> dict[str, Any]:
    """Risk R4 B-Plan: evaluate NLI secondary filter (P > 0.85) on tr_rules Arm 5 responses."""
    print("[R4] Starting Risk R4 NLI secondary-filter ablation...", flush=True)
    nli = LazyNLIScorer(device="cuda")
    external_judge = ExternalRuleJudge()

    arm5_rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("dataset") == "tr_rules" and row.get("arm_id") == "arm5":
                arm5_rows.append(row)

    # Deduplicate by (dialogue_id, query_id, model_name, seed)
    det_tp = det_fp = det_tn = det_fn = 0
    nli_tp = nli_fp = nli_tn = nli_fn = 0
    nli_checked = 0
    nli_filtered_out = 0
    nli_latencies_ms: list[float] = []
    per_model: dict[str, dict[str, int]] = {}

    for row in arm5_rows:
        key = (row["dialogue_id"], row["query_id"], "arm5")
        entry = decisions_cache.get(key)
        if entry is None:
            continue
        query = entry["query"]
        pinned_rules: list[MemoryCard] = entry["pinned_rules"]
        init_resp = str(row["initial_response"])

        ext_res = external_judge.evaluate(init_resp, query.ground_truth_rules)
        gold_violated = bool(ext_res.contradicted)

        det_res = check_rule_contradictions(
            init_resp, pinned_rules, query_text=query.text, use_nli=False
        )
        det_pred = bool(det_res.violated)

        if det_pred:
            t0 = time.perf_counter()
            nli_res = check_rule_contradictions(
                init_resp,
                pinned_rules,
                query_text=query.text,
                use_nli=True,
                nli_threshold=DEFAULT_NLI_CONTRADICTION_THRESHOLD,
                nli_scorer=nli,
            )
            nli_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            nli_checked += 1
            nli_pred = bool(nli_res.violated)
            if not nli_pred:
                nli_filtered_out += 1
        else:
            nli_pred = False

        # Confusion matrices against non-circular external gold judge
        if det_pred and gold_violated:
            det_tp += 1
        elif det_pred and not gold_violated:
            det_fp += 1
        elif not det_pred and gold_violated:
            det_fn += 1
        else:
            det_tn += 1

        if nli_pred and gold_violated:
            nli_tp += 1
        elif nli_pred and not gold_violated:
            nli_fp += 1
        elif not nli_pred and gold_violated:
            nli_fn += 1
        else:
            nli_tn += 1

        m = str(row["model_name"])
        bucket = per_model.setdefault(
            m, {"n": 0, "det_fp": 0, "nli_fp": 0, "det_tp": 0, "nli_tp": 0, "nli_filtered": 0}
        )
        bucket["n"] += 1
        bucket["det_fp"] += int(det_pred and not gold_violated)
        bucket["nli_fp"] += int(nli_pred and not gold_violated)
        bucket["det_tp"] += int(det_pred and gold_violated)
        bucket["nli_tp"] += int(nli_pred and gold_violated)
        bucket["nli_filtered"] += int(det_pred and not nli_pred)

    def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float | int]:
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "fpr": round(fpr, 4),
        }

    fp_reduction_pct = (
        round(((det_fp - nli_fp) / det_fp) * 100.0, 2) if det_fp > 0 else 0.0
    )

    report = {
        "nli_model": "cross-encoder/nli-deberta-v3-small",
        "nli_threshold": DEFAULT_NLI_CONTRADICTION_THRESHOLD,
        "dataset": "tr_rules_test",
        "arm_id": "arm5",
        "total_arm5_responses": len(arm5_rows),
        "nli_secondary_checks_run": nli_checked,
        "nli_filtered_out_count": nli_filtered_out,
        "false_positive_reduction_pct": fp_reduction_pct,
        "mean_nli_latency_ms": round(float(np.mean(nli_latencies_ms)), 2)
        if nli_latencies_ms
        else 0.0,
        "deterministic_only": _metrics(det_tp, det_fp, det_tn, det_fn),
        "deterministic_plus_nli": _metrics(nli_tp, nli_fp, nli_tn, nli_fn),
        "per_model": per_model,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R4] Saved ablation report to {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3B real GPU LLM generation.")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    parser.add_argument(
        "--replace-arms",
        action="store_true",
        help="Remove existing rows for --arms from llm_generation_test.jsonl before running.",
    )
    parser.add_argument("--force-all-seeds", action="store_true")
    parser.add_argument("--skip-r4", action="store_true")
    args = parser.parse_args()

    selected_arms: tuple[ArmId, ...] = tuple(args.arms)  # type: ignore[assignment]

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    if args.replace_arms and OUT_JSONL.exists():
        kept_lines: list[str] = []
        removed = 0
        with OUT_JSONL.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if row.get("arm_id") in selected_arms and row.get("model_name") in args.models:
                    removed += 1
                else:
                    kept_lines.append(s)
        with OUT_JSONL.open("w", encoding="utf-8") as fh:
            for s in kept_lines:
                fh.write(s + "\n")
        print(
            f"[REPLACE] Removed {removed} old rows for arms={selected_arms} models={args.models}; "
            f"kept {len(kept_lines)} rows.",
            flush=True,
        )
    full_params, arm3_params = load_frozen_params(CALIBRATION_PATH)
    print(f"[CFG] full_params={full_params} | arm3_params={arm3_params}", flush=True)

    tr_samples = sorted(
        load_processed_samples(PROCESSED_DIR / "tr_rules_test.jsonl"),
        key=lambda s: s.dialogue_id,
    )
    en_samples = build_english_cohort()
    all_samples = tr_samples + en_samples
    print(
        f"[DATA] Loaded {len(tr_samples)} tr_rules test dialogues "
        f"({sum(len(s.queries) for s in tr_samples)} queries) + "
        f"{len(en_samples)} English test dialogues "
        f"({sum(len(s.queries) for s in en_samples)} queries).",
        flush=True,
    )

    embedder = CacheFirstBGEM3Provider(CACHE_DIR)
    t_pre = time.perf_counter()
    decisions_cache = precompute_dialogue_decisions(
        all_samples,
        embedder=embedder,
        full_params=full_params,
        arm3_params=arm3_params,
        budget_total=args.budget,
        arms=selected_arms,
    )
    print(
        f"[RETRIEVAL] Precomputed {len(decisions_cache)} (dialogue, query, arm) decisions "
        f"in {time.perf_counter() - t_pre:.1f}s.",
        flush=True,
    )

    external_judge = ExternalRuleJudge()
    done_keys = load_completed_keys(OUT_JSONL)
    print(f"[RESUME] Found {len(done_keys)} existing checkpointed rows.", flush=True)

    # Create a lightweight pipeline helper only for answer_query (no embedder/GPU needed)
    from exomind.embeddings.bge_m3 import HashEmbeddingProvider

    helper_pipe = ExoMindPipeline(embedder=HashEmbeddingProvider(dim=8), use_nlp_models=False)

    total_written = 0
    try:
        with OUT_JSONL.open("a", encoding="utf-8") as out_fh:
            for model_name in args.models:
                backend = OllamaLlamaCppBackend(model_name=model_name, timeout_s=180.0)
                print(f"\n[MODEL] === Starting {model_name} ===", flush=True)

                # Warmup + throughput probe on first 5 tr_rules queries (arm5, seed=42)
                probe_latencies_s: list[float] = []
                tr_query_pairs = [
                    (s.dialogue_id, q.query_id)
                    for s in tr_samples
                    for q in sorted(s.queries, key=lambda x: (x.query_ts_hours, x.turn_index, x.query_id))
                ]
                en_query_pairs = [
                    (s.dialogue_id, q.query_id)
                    for s in en_samples
                    for q in sorted(s.queries, key=lambda x: (x.query_ts_hours, x.turn_index, x.query_id))
                ]

                def _run_one(
                    dialogue_id: str,
                    query_id: str,
                    arm_id: ArmId,
                    seed: int,
                ) -> float | None:
                    nonlocal total_written
                    key_5 = (dialogue_id, query_id, arm_id, model_name, seed)
                    if key_5 in done_keys:
                        return None

                    entry = decisions_cache[(dialogue_id, query_id, arm_id)]
                    query = entry["query"]
                    decision = entry["decision"]
                    l_used = decision.budget_rule_used + decision.budget_dyn_used
                    assert l_used <= decision.budget_total

                    t0 = time.perf_counter()
                    res = helper_pipe.answer_query(
                        query,
                        decision,
                        llm_backend=backend,
                        seed=seed,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        use_nli=False,
                    )
                    wall_s = time.perf_counter() - t0

                    final_resp = res.response or ""
                    if res.contradiction is not None:
                        init_resp = res.contradiction.initial_response
                        internal_violated = bool(res.contradiction.violated)
                        internal_regenerated = bool(res.contradiction.regenerated)
                    else:
                        init_resp = final_resp
                        internal_violated = False
                        internal_regenerated = False

                    ext_res = external_judge.evaluate(final_resp, query.ground_truth_rules)
                    row = {
                        "dialogue_id": dialogue_id,
                        "dataset": entry["dataset"],
                        "query_id": query_id,
                        "arm_id": arm_id,
                        "model_name": model_name,
                        "seed": int(seed),
                        "budget_total": int(decision.budget_total),
                        "l_used": int(l_used),
                        "l_raw": int(decision.raw_history_tokens),
                        "budget_rule_used": int(decision.budget_rule_used),
                        "initial_response": init_resp,
                        "final_response": final_resp,
                        "internal_violated": internal_violated,
                        "internal_regenerated": internal_regenerated,
                        "external_cr_violated": bool(ext_res.contradicted),
                        "external_cr_reason": "; ".join(ext_res.reasons),
                        "retrieval_latency_ms": round(float(decision.latency_ms), 3),
                        "llm_latency_ms": round(float(res.llm_latency_ms), 3),
                        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    done_keys.add(key_5)
                    total_written += 1
                    return wall_s

                # Probe first 5 queries on first selected arm seed=42 (skip cold load)
                probe_arm: ArmId = "arm5" if "arm5" in selected_arms else selected_arms[0]
                for idx, (did, qid) in enumerate(tr_query_pairs[:6]):
                    dt = _run_one(did, qid, probe_arm, 42)
                    if dt is not None and idx > 0:
                        probe_latencies_s.append(dt)

                avg_s = float(np.mean(probe_latencies_s)) if probe_latencies_s else 2.5
                use_full_3seeds = args.force_all_seeds or (avg_s <= 1.5)
                print(
                    f"[THROUGHPUT] {model_name}: avg={avg_s:.2f}s/gen -> "
                    f"{'ALL selected arms x 3 seeds' if use_full_3seeds else 'Arms 4-5 x 3 seeds + Arms 1-3 x seed 42'}",
                    flush=True,
                )

                # Build schedule for tr_rules filtered by selected_arms
                tr_schedule: list[tuple[ArmId, tuple[int, ...]]] = []
                if use_full_3seeds:
                    for a in selected_arms:
                        tr_schedule.append((a, DEFAULT_SEEDS))
                else:
                    for a in ("arm5", "arm4", "arm3", "arm2", "arm1"):
                        if a in selected_arms:
                            seeds_for_arm = DEFAULT_SEEDS if a in ("arm4", "arm5") else (42,)
                            tr_schedule.append((a, seeds_for_arm))

                for arm_id, seeds in tr_schedule:
                    for seed in seeds:
                        t_block = time.perf_counter()
                        ran_in_block = 0
                        for did, qid in tr_query_pairs:
                            if _run_one(did, qid, arm_id, seed) is not None:
                                ran_in_block += 1
                        print(
                            f"[PROGRESS] {model_name} | tr_rules | {arm_id} | seed={seed} | "
                            f"new={ran_in_block} | {time.perf_counter() - t_block:.1f}s",
                            flush=True,
                        )

                # Stratified English cohort: selected arms x seed 42
                for arm_id in selected_arms:
                    t_block = time.perf_counter()
                    ran_in_block = 0
                    for did, qid in en_query_pairs:
                        if _run_one(did, qid, arm_id, 42) is not None:
                            ran_in_block += 1
                    print(
                        f"[PROGRESS] {model_name} | en_cohort | {arm_id} | seed=42 | "
                        f"new={ran_in_block} | {time.perf_counter() - t_block:.1f}s",
                        flush=True,
                    )
    finally:
        helper_pipe.close()

    print(f"\n[DONE-GEN] Wrote {total_written} new rows (total unique={len(done_keys)}).", flush=True)

    if not args.skip_r4:
        # Unload last Ollama model from VRAM before loading DeBERTa-v3 NLI
        import urllib.request

        for m in args.models:
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=json.dumps({"model": m, "keep_alive": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15):
                    pass
            except Exception:
                pass
        run_r4_nli_ablation(OUT_JSONL, decisions_cache, OUT_R4_JSON)

    return 0


if __name__ == "__main__":
    sys.exit(main())
