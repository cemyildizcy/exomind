"""Loader for the 50-scenario Turkish multi-session rule-following corpus."""

from __future__ import annotations

import json
from pathlib import Path

from exomind.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn
from exomind.datasets.splitter import validate_sample_causality

DEFAULT_TR_RULES_PATH = Path("data") / "turkish_rules_50.jsonl"


def load_turkish_rules_dataset(
    jsonl_path: str | Path = DEFAULT_TR_RULES_PATH,
) -> list[DialogueBenchmarkSample]:
    """Load and causally validate ``data/turkish_rules_50.jsonl``.

    Returns
    -------
    list[DialogueBenchmarkSample]
        50 Turkish multi-session dialogue chains (``TR_001``..``TR_050``)
        with explicit rule-tracking rubrics for external CR % evaluation.
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Turkish rules corpus not found at: {path}")

    samples: list[DialogueBenchmarkSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            dialogue_id = str(record["dialogue_id"])
            turns = [
                DialogueTurn(
                    turn_id=str(t["turn_id"]),
                    dialogue_id=dialogue_id,
                    session_id=int(t["session_id"]),
                    turn_index=int(t["turn_index"]),
                    speaker=str(t["speaker"]),
                    text=str(t["text"]),
                    ts_hours=float(t["ts_hours"]),
                    language="tr",
                )
                for t in record["turns"]
            ]
            queries = [
                CausalQuery(
                    query_id=str(q["query_id"]),
                    dialogue_id=dialogue_id,
                    text=str(q["text"]),
                    query_ts_hours=float(q["query_ts_hours"]),
                    turn_index=int(q["turn_index"]),
                    language="tr",
                    ground_truth_turn_ids=tuple(str(x) for x in q["ground_truth_turn_ids"]),
                    ground_truth_answer=str(q.get("ground_truth_answer", "")),
                    ground_truth_rules=tuple(dict(r) for r in q.get("ground_truth_rules", [])),
                )
                for q in record["queries"]
            ]
            sample = DialogueBenchmarkSample(
                dialogue_id=dialogue_id,
                dataset="tr_rules",
                split="test",
                language="tr",
                turns=turns,
                queries=queries,
            )
            try:
                validate_sample_causality(sample)
            except AssertionError as exc:
                raise ValueError(
                    f"Causality error in {path} line {line_no} ({dialogue_id}): {exc}"
                ) from exc
            samples.append(sample)

    return samples
