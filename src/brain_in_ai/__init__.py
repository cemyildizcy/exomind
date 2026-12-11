"""brAIn (Brain in AI) — Multi-Tier Cognitive Memory Architecture for LLMs."""

from __future__ import annotations

from brain_in_ai.onboarding import (
    BrainProfile,
    BrainWorkspace,
    init_brain_workspace,
    interactive_onboarding,
    load_active_workspace,
    slugify_project,
)
from cogmem import (
    CausalQuery,
    ContradictionCheckResult,
    DialogueBenchmarkSample,
    DialogueTurn,
    GateDecision,
    MCDMScoreBreakdown,
    MemoryCard,
    MemoryTier,
    RuleProposition,
    __version__,
)
from cogmem.pipeline import CogMemPipeline, create_offline_pipeline

__all__ = [
    "__version__",
    "BrainProfile",
    "BrainWorkspace",
    "init_brain_workspace",
    "interactive_onboarding",
    "load_active_workspace",
    "slugify_project",
    "CogMemPipeline",
    "create_offline_pipeline",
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
