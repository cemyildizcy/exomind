"""Gating, MCDM scoring, rule contradiction verification, calibration, and LLM backends."""

from __future__ import annotations

from typing import Any

from exomind.gating.budget import (
    DEFAULT_MAX_RULE_TOKENS,
    allocate_budgets,
    pack_dynamic_budget,
    resolve_active_rules,
)
from exomind.gating.contradiction import (
    DEFAULT_NLI_CONTRADICTION_THRESHOLD,
    DEFAULT_NLI_MODEL_ID,
    LazyNLIScorer,
    check_rule_contradictions,
    enforce_rules_with_single_pass_regen,
    normalize_rule_proposition,
    turkish_lower,
)
from exomind.gating.llm_backends import (
    HuggingFaceNF4Backend,
    LLMBackend,
    OllamaLlamaCppBackend,
)
from exomind.gating.mcdm import (
    compute_critic_entropy_weights,
    compute_effective_weights,
    normalize_graph_scores,
    normalize_semantic_scores,
    score_candidates_mcdm,
)


def __getattr__(name: str) -> Any:
    if name == "calibrate_mcdm_optuna":
        from exomind.gating.calibration import calibrate_mcdm_optuna

        return calibrate_mcdm_optuna
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_MAX_RULE_TOKENS",
    "DEFAULT_NLI_CONTRADICTION_THRESHOLD",
    "DEFAULT_NLI_MODEL_ID",
    "HuggingFaceNF4Backend",
    "LLMBackend",
    "LazyNLIScorer",
    "OllamaLlamaCppBackend",
    "allocate_budgets",
    "calibrate_mcdm_optuna",
    "check_rule_contradictions",
    "compute_critic_entropy_weights",
    "compute_effective_weights",
    "enforce_rules_with_single_pass_regen",
    "normalize_graph_scores",
    "normalize_rule_proposition",
    "normalize_semantic_scores",
    "pack_dynamic_budget",
    "resolve_active_rules",
    "score_candidates_mcdm",
    "turkish_lower",
]
