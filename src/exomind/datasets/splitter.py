"""Strict dialogue-level causal train/val/test splitting and leakage guards."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Sequence

from exomind.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn


def validate_sample_causality(sample: DialogueBenchmarkSample) -> None:
    """Assert strict causal ordering and valid ground-truth turn references.

    Raises
    ------
    AssertionError
        If duplicate turn IDs exist, turn timestamps regress, a query has no
        ground-truth turn IDs, or any ground-truth turn violates
        ``turn.ts_hours < query.query_ts_hours`` or
        ``turn.turn_index < query.turn_index``.
    """
    assert sample.dialogue_id, "dialogue_id must be non-empty"
    assert len(sample.turns) > 0, f"{sample.dialogue_id}: sample has no turns"
    assert len(sample.queries) > 0, f"{sample.dialogue_id}: sample has no queries"

    turn_map: dict[str, DialogueTurn] = {}
    prev_ts = -1.0
    prev_idx = -1

    for turn in sample.turns:
        assert turn.turn_id not in turn_map, (
            f"{sample.dialogue_id}: duplicate turn_id {turn.turn_id}"
        )
        assert turn.turn_index > prev_idx, (
            f"{sample.dialogue_id}: turn_index not strictly increasing at {turn.turn_id}"
        )
        assert turn.ts_hours >= prev_ts, (
            f"{sample.dialogue_id}: ts_hours regressed at {turn.turn_id} "
            f"({turn.ts_hours} < {prev_ts})"
        )
        turn_map[turn.turn_id] = turn
        prev_ts = turn.ts_hours
        prev_idx = turn.turn_index

    seen_qids: set[str] = set()
    for query in sample.queries:
        assert query.query_id not in seen_qids, (
            f"{sample.dialogue_id}: duplicate query_id {query.query_id}"
        )
        seen_qids.add(query.query_id)
        assert query.dialogue_id == sample.dialogue_id, (
            f"{sample.dialogue_id}: query {query.query_id} dialogue_id mismatch"
        )
        assert len(query.ground_truth_turn_ids) > 0, (
            f"{sample.dialogue_id}: query {query.query_id} has empty ground_truth_turn_ids"
        )
        for gt_tid in query.ground_truth_turn_ids:
            assert gt_tid in turn_map, (
                f"{sample.dialogue_id}: query {query.query_id} references unknown turn {gt_tid}"
            )
            gt_turn = turn_map[gt_tid]
            assert gt_turn.ts_hours < query.query_ts_hours, (
                f"{sample.dialogue_id}: temporal leakage in {query.query_id}: "
                f"gt_turn {gt_tid} ts_hours={gt_turn.ts_hours} >= query_ts_hours={query.query_ts_hours}"
            )
            assert gt_turn.turn_index < query.turn_index, (
                f"{sample.dialogue_id}: index leakage in {query.query_id}: "
                f"gt_turn {gt_tid} turn_index={gt_turn.turn_index} >= query.turn_index={query.turn_index}"
            )


def split_by_dialogue_id(
    samples: Sequence[DialogueBenchmarkSample],
    val_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[DialogueBenchmarkSample], list[DialogueBenchmarkSample]]:
    """Split samples strictly by ``dialogue_id`` into 20% val and 80% test.

    Validates causal ordering on every sample and asserts strict disjointness
    between ``val`` and ``test`` dialogue IDs.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if len(samples) < 2:
        raise ValueError("Need at least 2 dialogues to create disjoint val/test splits.")

    # Deduplicate check & validate causality on all incoming samples
    by_id: dict[str, DialogueBenchmarkSample] = {}
    for s in samples:
        validate_sample_causality(s)
        if s.dialogue_id in by_id:
            raise ValueError(f"Duplicate dialogue_id in input samples: {s.dialogue_id}")
        by_id[s.dialogue_id] = s

    sorted_ids = sorted(by_id.keys())
    rng = random.Random(seed)
    shuffled_ids = list(sorted_ids)
    rng.shuffle(shuffled_ids)

    n_val = max(1, int(round(len(shuffled_ids) * val_ratio)))
    if n_val >= len(shuffled_ids):
        n_val = len(shuffled_ids) - 1

    val_id_set = set(shuffled_ids[:n_val])
    test_id_set = set(shuffled_ids[n_val:])

    assert val_id_set.isdisjoint(test_id_set), "Val/test dialogue_id leakage detected!"
    assert len(val_id_set) + len(test_id_set) == len(sorted_ids)

    val_samples: list[DialogueBenchmarkSample] = []
    test_samples: list[DialogueBenchmarkSample] = []

    for did in sorted_ids:
        orig = by_id[did]
        split_name: Literal["val", "test"] = "val" if did in val_id_set else "test"
        cloned = DialogueBenchmarkSample(
            dialogue_id=orig.dialogue_id,
            dataset=orig.dataset,
            split=split_name,
            language=orig.language,
            turns=list(orig.turns),
            queries=list(orig.queries),
        )
        validate_sample_causality(cloned)
        if split_name == "val":
            val_samples.append(cloned)
        else:
            test_samples.append(cloned)

    return val_samples, test_samples


def _sample_to_dict(sample: DialogueBenchmarkSample) -> dict:
    payload = asdict(sample)
    # Ensure tuples serialize cleanly as lists in JSON
    for q in payload["queries"]:
        q["ground_truth_turn_ids"] = list(q["ground_truth_turn_ids"])
        q["ground_truth_rules"] = list(q["ground_truth_rules"])
    return payload


def _dict_to_sample(raw: dict) -> DialogueBenchmarkSample:
    turns = [
        DialogueTurn(
            turn_id=str(t["turn_id"]),
            dialogue_id=str(t["dialogue_id"]),
            session_id=int(t["session_id"]),
            turn_index=int(t["turn_index"]),
            speaker=str(t["speaker"]),
            text=str(t["text"]),
            ts_hours=float(t["ts_hours"]),
            language=t.get("language", "en"),
        )
        for t in raw["turns"]
    ]
    queries = [
        CausalQuery(
            query_id=str(q["query_id"]),
            dialogue_id=str(q["dialogue_id"]),
            text=str(q["text"]),
            query_ts_hours=float(q["query_ts_hours"]),
            turn_index=int(q["turn_index"]),
            language=q.get("language", "en"),
            ground_truth_turn_ids=tuple(str(x) for x in q.get("ground_truth_turn_ids", [])),
            ground_truth_answer=str(q.get("ground_truth_answer", "")),
            ground_truth_rules=tuple(dict(r) for r in q.get("ground_truth_rules", [])),
        )
        for q in raw["queries"]
    ]
    return DialogueBenchmarkSample(
        dialogue_id=str(raw["dialogue_id"]),
        dataset=raw["dataset"],
        split=raw["split"],
        language=raw["language"],
        turns=turns,
        queries=queries,
    )


def save_processed_samples(
    samples: Sequence[DialogueBenchmarkSample],
    output_path: str | Path,
) -> Path:
    """Write ``DialogueBenchmarkSample`` records to a UTF-8 JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            validate_sample_causality(sample)
            fh.write(json.dumps(_sample_to_dict(sample), ensure_ascii=False) + "\n")
    return path


def load_processed_samples(input_path: str | Path) -> list[DialogueBenchmarkSample]:
    """Load ``DialogueBenchmarkSample`` records from a UTF-8 JSONL file."""
    path = Path(input_path)
    samples: list[DialogueBenchmarkSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            sample = _dict_to_sample(json.loads(line))
            validate_sample_causality(sample)
            samples.append(sample)
    return samples
