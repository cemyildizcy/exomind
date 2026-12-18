"""Immutable data contracts shared across all ExoMind modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class MemoryTier(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    RULE = "rule"


@dataclass
class RuleProposition:
    rule_id: str
    entity_key: str
    condition: str
    consequence: str
    mandatory_terms: tuple[str, ...]
    forbidden_terms: tuple[str, ...]
    polarity: Literal["positive", "negative"]
    raw_text: str
    omega: float
    created_ts_hours: float
    last_triggered_ts_hours: float
    active: bool = True
    superseded_by: str | None = None
    source_turn_id: str = ""


@dataclass
class MemoryCard:
    card_id: str
    dialogue_id: str
    tier: MemoryTier
    text: str
    token_count: int
    created_ts_hours: float
    last_access_ts_hours: float
    retrieval_count: int = 0
    omega: float = 1.0
    entities: tuple[str, ...] = ()
    concept_roots: tuple[str, ...] = ()
    source_turn_ids: tuple[str, ...] = ()
    rule_prop: RuleProposition | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalQuery:
    query_id: str
    dialogue_id: str
    text: str
    query_ts_hours: float
    turn_index: int
    language: Literal["en", "tr"] = "en"
    ground_truth_turn_ids: tuple[str, ...] = ()
    ground_truth_answer: str = ""
    ground_truth_rules: tuple[dict[str, Any], ...] = ()


@dataclass
class MCDMScoreBreakdown:
    card_id: str
    c_sem: float
    c_temp: float
    c_graph: float
    w1_eff: float
    w2_eff: float
    w3_eff: float
    score: float
    eta_sem: float
    eta_temp: float
    eta_graph: float
    zero_seed_fallback: bool = False


@dataclass
class VaultDocHit:
    path: str
    title: str
    snippet: str
    score: float
    token_count: int = 0


@dataclass
class GateDecision:
    arm_id: Literal["arm1", "arm2", "arm3", "arm4", "arm5"]
    budget_total: int
    budget_rule_used: int
    budget_dyn_cap: int
    budget_dyn_used: int
    raw_history_tokens: int
    pinned_rules: list[MemoryCard]
    selected_cards: list[MemoryCard]
    ranked_breakdowns: list[MCDMScoreBreakdown]
    latency_ms: float
    ppr_pruned_bplan: bool = False
    jev_report: dict[str, Any] | None = None
    vault_hits: list[VaultDocHit] = field(default_factory=list)


@dataclass
class ContradictionCheckResult:
    violated: bool
    violated_rule_ids: list[str]
    reasons: list[str]
    nli_scores: dict[str, float]
    regenerated: bool
    initial_response: str
    final_response: str


@dataclass
class DialogueTurn:
    turn_id: str
    dialogue_id: str
    session_id: int
    turn_index: int
    speaker: str
    text: str
    ts_hours: float
    language: Literal["en", "tr"] = "en"


@dataclass
class DialogueBenchmarkSample:
    dialogue_id: str
    dataset: Literal["msc", "locomo", "tr_rules"]
    split: Literal["val", "test"]
    language: Literal["en", "tr"]
    turns: list[DialogueTurn]
    queries: list[CausalQuery]
