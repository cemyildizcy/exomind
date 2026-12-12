"""ExoMind — Multi-Tier Cognitive Memory Architecture for Autonomous AI Agents."""

from __future__ import annotations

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
)
from cogmem.pipeline import CogMemPipeline, create_offline_pipeline
from exomind.continuity import (
    append_daily_log,
    append_journal_entry,
    compact_workspace,
    record_knowledge_concept,
    record_receipt,
    upsert_last_session_card,
    upsert_thread,
)
from exomind.doctor import run_doctor
from exomind.hooks import (
    detect_installed_hooks,
    install_agent_hooks,
    run_session_end,
    run_session_start,
)
from exomind.onboarding import (
    ExoMindProfile,
    ExoMindWorkspace,
    init_exomind_workspace,
    interactive_onboarding,
    load_active_workspace,
    slugify_project,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "ExoMindProfile",
    "ExoMindWorkspace",
    "init_exomind_workspace",
    "interactive_onboarding",
    "load_active_workspace",
    "slugify_project",
    "upsert_last_session_card",
    "upsert_thread",
    "append_daily_log",
    "append_journal_entry",
    "record_knowledge_concept",
    "record_receipt",
    "compact_workspace",
    "run_session_start",
    "run_session_end",
    "install_agent_hooks",
    "detect_installed_hooks",
    "run_doctor",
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
