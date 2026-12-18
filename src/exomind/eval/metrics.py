"""Core retrieval, compression, and conversation-level evaluation metrics.

All statistical tests in ExoMind operate on conversation-level aggregates
(grouping query logs by ``dialogue_id``) to prevent pseudo-replication across
correlated queries within the same multi-session conversation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


def compute_mrr(
    ranked_card_source_turn_ids: Sequence[Sequence[str] | str],
    gt_turn_ids: Sequence[str],
) -> float:
    """Compute Mean Reciprocal Rank (single-query reciprocal rank) of first hit.

    Each element in ``ranked_card_source_turn_ids`` represents a retrieved
    memory card in rank order (1-indexed). A card may map to one or more
    source ``turn_id`` strings (or a single ``turn_id`` string).

    Returns ``0.0`` if ``gt_turn_ids`` is empty or no card hits a ground-truth
    turn ID.
    """
    gt_set = {tid for tid in gt_turn_ids if tid}
    if not gt_set:
        return 0.0

    for rank, card_turns in enumerate(ranked_card_source_turn_ids, start=1):
        if isinstance(card_turns, str):
            turn_candidates = (card_turns,)
        else:
            turn_candidates = tuple(card_turns)
        if any(tid in gt_set for tid in turn_candidates):
            return 1.0 / float(rank)
    return 0.0


def compute_recall_at_k(
    ranked_card_source_turn_ids: Sequence[Sequence[str] | str],
    gt_turn_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Compute Recall@k over unique ground-truth source turn IDs.

    Returns ``0.0`` when ``gt_turn_ids`` is empty or ``k <= 0``.
    """
    gt_set = {tid for tid in gt_turn_ids if tid}
    if not gt_set or k <= 0:
        return 0.0

    retrieved_turns: set[str] = set()
    for card_turns in ranked_card_source_turn_ids[:k]:
        if isinstance(card_turns, str):
            if card_turns:
                retrieved_turns.add(card_turns)
        else:
            for tid in card_turns:
                if tid:
                    retrieved_turns.add(tid)

    hits = len(gt_set.intersection(retrieved_turns))
    return float(hits) / float(len(gt_set))


def compute_tcr(l_used: int | float, l_raw: int | float) -> float:
    """Compute Token Compression Ratio ``1.0 - (l_used / l_raw)``.

    Guarded for ``l_raw <= 0`` (returns ``0.0``). Values are not artificially
    clamped above 0 on the negative side if ``l_used > l_raw`` (so budget
    regressions remain visible), while negative ``l_used`` raises ``ValueError``.
    """
    if l_used < 0:
        raise ValueError(f"l_used must be non-negative, got {l_used}")
    if l_raw <= 0:
        return 0.0
    return 1.0 - (float(l_used) / float(l_raw))


@dataclass(frozen=True)
class ConversationAggregate:
    """Conversation-level aggregated metrics for one ``dialogue_id``."""

    dialogue_id: str
    num_queries: int
    metrics: dict[str, float]


def aggregate_conversation_level(
    query_logs: Sequence[Mapping[str, Any]],
    metric_keys: Sequence[str] | None = None,
) -> dict[str, ConversationAggregate]:
    """Group query-level logs by ``dialogue_id`` and compute per-dialogue means.

    Parameters
    ----------
    query_logs:
        Sequence of dictionaries, each containing ``"dialogue_id"`` and one or
        more numeric metric fields (e.g. ``mrr``, ``recall_at_5``, ``tcr``,
        ``cr``, ``latency_ms``). Boolean values (e.g. ``cr_violated``) are
        treated as ``0.0`` / ``1.0``.
    metric_keys:
        Optional explicit list of numeric metric keys to aggregate. If omitted,
        all numeric/bool keys other than ``dialogue_id`` and metadata IDs are
        aggregated automatically.

    Returns
    -------
    dict[str, ConversationAggregate]
        Mapping from ``dialogue_id`` to its ``ConversationAggregate``, sorted
        deterministically by ``dialogue_id``.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in query_logs:
        dialogue_id = str(row.get("dialogue_id", "")).strip()
        if not dialogue_id:
            raise ValueError("Every query log must contain a non-empty 'dialogue_id'.")
        grouped[dialogue_id].append(row)

    ignored_keys = {"dialogue_id", "query_id", "turn_index", "session_id", "seed"}
    result: dict[str, ConversationAggregate] = {}

    for dialogue_id in sorted(grouped.keys()):
        rows = grouped[dialogue_id]
        if metric_keys is not None:
            keys = list(metric_keys)
        else:
            discovered: set[str] = set()
            for r in rows:
                for k, v in r.items():
                    if k in ignored_keys:
                        continue
                    if isinstance(v, (int, float, bool)):
                        discovered.add(k)
            keys = sorted(discovered)

        means: dict[str, float] = {}
        for k in keys:
            vals = [
                float(r[k])
                for r in rows
                if k in r and isinstance(r[k], (int, float, bool))
            ]
            if vals:
                means[k] = sum(vals) / float(len(vals))

        result[dialogue_id] = ConversationAggregate(
            dialogue_id=dialogue_id,
            num_queries=len(rows),
            metrics=means,
        )

    return result
