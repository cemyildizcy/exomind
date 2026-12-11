"""CogMem-MCDM: Cognitive-Inspired Multi-Criteria Decision Making Memory Architecture."""

from __future__ import annotations

from cogmem.contracts import (
    CausalQuery,
    ContradictionCheckResult,
    DialogueBenchmarkSample,
    DialogueTurn,
    GateDecision,
    MCDMScoreBreakdown,
    MemoryCard,
    MemoryTier,
    RuleProposition,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MemoryTier",
    "RuleProposition",
    "MemoryCard",
    "CausalQuery",
    "MCDMScoreBreakdown",
    "GateDecision",
    "ContradictionCheckResult",
    "DialogueTurn",
    "DialogueBenchmarkSample",
]
