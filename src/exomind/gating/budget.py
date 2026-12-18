"""Budget partitioning, rule conflict resolution, and dynamic packing (Eq. 1)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from exomind.contracts import MemoryCard, MemoryTier

DEFAULT_MAX_RULE_TOKENS: int = 250


def _rule_entity_key(card: MemoryCard) -> str:
    if card.rule_prop is not None and card.rule_prop.entity_key.strip():
        return card.rule_prop.entity_key.strip().lower()
    if card.entities:
        return card.entities[0].strip().lower()
    return card.card_id.strip().lower()


def _rule_created_ts(card: MemoryCard) -> float:
    if card.rule_prop is not None:
        return float(card.rule_prop.created_ts_hours)
    return float(card.created_ts_hours)


def _rule_triggered_ts(card: MemoryCard) -> float:
    if card.rule_prop is not None:
        trig = card.rule_prop.last_triggered_ts_hours
        if trig is not None and trig >= 0.0:
            return float(trig)
        return float(card.rule_prop.created_ts_hours)
    if card.last_access_ts_hours >= 0.0:
        return float(card.last_access_ts_hours)
    return float(card.created_ts_hours)


def _rule_omega(card: MemoryCard) -> float:
    if card.rule_prop is not None:
        return float(card.rule_prop.omega)
    return float(card.omega)


def _rule_identifier(card: MemoryCard) -> str:
    if card.rule_prop is not None and card.rule_prop.rule_id:
        return card.rule_prop.rule_id
    return card.card_id


def resolve_active_rules(
    rule_cards: Sequence[MemoryCard],
    max_rule_tokens: int = DEFAULT_MAX_RULE_TOKENS,
) -> list[MemoryCard]:
    """Resolve same-entity rule conflicts and select pinned rules within max_rule_tokens.

    Implements Eq. (1) rule-tier resolution:
    1. Same ``entity_key`` conflicts are resolved via last-write-wins using
       ``created_ts_hours`` (latest revision wins; older revisions are marked
       inactive with ``superseded_by`` pointing to the winner's ``rule_id``).
    2. Across distinct entities, if total tokens exceed ``max_rule_tokens`` (250),
       rules are prioritized by explicit user corrections (``omega == 5.0``,
       then descending ``omega``), followed by most-recently-triggered
       (``last_triggered_ts_hours`` descending, falling back to
       ``created_ts_hours``), greedily packing until ``sum(tokens) <= max_rule_tokens``.
    """
    if max_rule_tokens < 0:
        raise ValueError(f"max_rule_tokens must be >= 0, got {max_rule_tokens}")

    only_rules = [c for c in rule_cards if c.tier == MemoryTier.RULE]
    for card in only_rules:
        if card.token_count < 0:
            raise ValueError(
                f"Rule card {card.card_id} has negative token_count={card.token_count}"
            )

    if not only_rules:
        return []

    # Step 1: Last-write-wins per entity_key
    groups: dict[str, list[MemoryCard]] = {}
    for card in only_rules:
        key = _rule_entity_key(card)
        groups.setdefault(key, []).append(card)

    winners: list[MemoryCard] = []
    for _key, group in groups.items():
        # Sort ascending by (created_ts_hours, card_id); last element is the winner.
        ordered = sorted(group, key=lambda c: (_rule_created_ts(c), c.card_id))
        winner = ordered[-1]
        winner_id = _rule_identifier(winner)

        if winner.rule_prop is not None:
            winner.rule_prop.active = True
            winner.rule_prop.superseded_by = None

        for older in ordered[:-1]:
            if older.rule_prop is not None:
                older.rule_prop.active = False
                older.rule_prop.superseded_by = winner_id

        winners.append(winner)

    # Step 2: Priority ordering across distinct entities
    def _priority_key(card: MemoryCard) -> tuple[int, float, float, float, str]:
        omega = _rule_omega(card)
        is_explicit_correction = 1 if (math.isclose(omega, 5.0, abs_tol=1e-9) or omega >= 5.0) else 0
        triggered_ts = _rule_triggered_ts(card)
        created_ts = _rule_created_ts(card)
        # Negate numeric values for descending order; card_id ascending for deterministic tie-break
        return (
            -is_explicit_correction,
            -omega,
            -triggered_ts,
            -created_ts,
            card.card_id,
        )

    prioritized = sorted(winners, key=_priority_key)

    selected: list[MemoryCard] = []
    used_tokens = 0
    for card in prioritized:
        if used_tokens + card.token_count <= max_rule_tokens:
            selected.append(card)
            used_tokens += card.token_count

    return selected


def allocate_budgets(
    total_budget: int,
    pinned_rules: Sequence[MemoryCard],
    enable_rule_tier: bool,
    max_rule_tokens: int = DEFAULT_MAX_RULE_TOKENS,
) -> tuple[int, int]:
    """Compute Eq. (1) budget split ``(budget_rule_used, budget_dyn_cap)``.

    - When ``enable_rule_tier=True`` (Arm 5):
      ``budget_rule_used = sum(r.token_count for r in pinned_rules) <= max_rule_tokens``,
      ``budget_dyn_cap = max(0, total_budget - budget_rule_used)``.
    - When ``enable_rule_tier=False`` (Arms 2, 3, 4):
      ``budget_rule_used = 0``, ``budget_dyn_cap = total_budget``.
    """
    if total_budget < 0:
        raise ValueError(f"total_budget must be >= 0, got {total_budget}")
    if max_rule_tokens < 0:
        raise ValueError(f"max_rule_tokens must be >= 0, got {max_rule_tokens}")

    if not enable_rule_tier:
        return 0, total_budget

    budget_rule_used = sum(r.token_count for r in pinned_rules)
    if budget_rule_used > max_rule_tokens:
        raise ValueError(
            f"Pinned rules token sum ({budget_rule_used}) exceeds "
            f"max_rule_tokens ({max_rule_tokens})"
        )

    budget_dyn_cap = max(0, total_budget - budget_rule_used)
    return budget_rule_used, budget_dyn_cap


def pack_dynamic_budget(
    ranked_cards: Sequence[MemoryCard],
    budget_dyn_cap: int,
    *,
    exclude_rule_tier: bool = False,
) -> list[MemoryCard]:
    """Greedily pack highest-scored cards strictly within ``budget_dyn_cap``.

    Preserves ``sum(c.token_count for c in S*) <= budget_dyn_cap``.
    When ``exclude_rule_tier=True`` (Arm 5), rule-tier cards are strictly excluded
    from the dynamic Top-K pool.
    """
    if budget_dyn_cap < 0:
        raise ValueError(f"budget_dyn_cap must be >= 0, got {budget_dyn_cap}")

    selected: list[MemoryCard] = []
    seen_ids: set[str] = set()
    used_tokens = 0

    for card in ranked_cards:
        if card.card_id in seen_ids:
            continue
        if exclude_rule_tier and card.tier == MemoryTier.RULE:
            continue
        if card.token_count < 0:
            raise ValueError(
                f"Card {card.card_id} has negative token_count={card.token_count}"
            )
        if used_tokens + card.token_count <= budget_dyn_cap:
            selected.append(card)
            seen_ids.add(card.card_id)
            used_tokens += card.token_count

    return selected
