"""Cognitive modeling layer: Ebbinghaus decay (Eq. 2), importance omega (Eq. 3), and causal PPR (Eq. 4)."""

from __future__ import annotations

from typing import Any

from exomind.cognitive.ebbinghaus import (
    compute_card_retention,
    compute_retention,
    compute_stability,
    effective_half_life_hours,
    half_life_hours,
    maybe_consolidate_to_semantic,
    reinforce_card,
)
from exomind.cognitive.importance import (
    OMEGA_CASUAL,
    OMEGA_RULE,
    OMEGA_SEMANTIC,
    OMEGA_SUBTASK,
    VALID_OMEGA_VALUES,
    ImportanceClassification,
    build_rule_proposition,
    classify_importance,
    classify_turn,
    extract_entities_and_roots,
    tr_lower,
)


def __getattr__(name: str) -> Any:
    if name in ("CausalConceptGraph", "PPRResult"):
        from exomind.cognitive import causal_graph

        return getattr(causal_graph, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CausalConceptGraph",
    "ImportanceClassification",
    "OMEGA_CASUAL",
    "OMEGA_RULE",
    "OMEGA_SEMANTIC",
    "OMEGA_SUBTASK",
    "PPRResult",
    "VALID_OMEGA_VALUES",
    "build_rule_proposition",
    "classify_importance",
    "classify_turn",
    "compute_card_retention",
    "compute_retention",
    "compute_stability",
    "effective_half_life_hours",
    "extract_entities_and_roots",
    "half_life_hours",
    "maybe_consolidate_to_semantic",
    "reinforce_card",
    "tr_lower",
]
