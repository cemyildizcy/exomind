"""ExoMind — Local-first memory for coding agents."""

from __future__ import annotations

from typing import Any

__version__ = "0.3.1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ExoMindProfile": ("exomind.onboarding", "ExoMindProfile"),
    "ExoMindWorkspace": ("exomind.onboarding", "ExoMindWorkspace"),
    "find_exomind_root": ("exomind.onboarding", "find_exomind_root"),
    "init_exomind_workspace": ("exomind.onboarding", "init_exomind_workspace"),
    "interactive_onboarding": ("exomind.onboarding", "interactive_onboarding"),
    "load_active_workspace": ("exomind.onboarding", "load_active_workspace"),
    "slugify_project": ("exomind.onboarding", "slugify_project"),
    "upsert_last_session_card": ("exomind.continuity", "upsert_last_session_card"),
    "upsert_thread": ("exomind.continuity", "upsert_thread"),
    "append_daily_log": ("exomind.continuity", "append_daily_log"),
    "append_journal_entry": ("exomind.continuity", "append_journal_entry"),
    "record_knowledge_concept": ("exomind.continuity", "record_knowledge_concept"),
    "record_receipt": ("exomind.continuity", "record_receipt"),
    "compact_workspace": ("exomind.continuity", "compact_workspace"),
    "run_session_start": ("exomind.hooks", "run_session_start"),
    "run_session_end": ("exomind.hooks", "run_session_end"),
    "install_agent_hooks": ("exomind.hooks", "install_agent_hooks"),
    "uninstall_agent_hooks": ("exomind.hooks", "uninstall_agent_hooks"),
    "detect_installed_hooks": ("exomind.hooks", "detect_installed_hooks"),
    "detect_workspace_agents": ("exomind.hooks", "detect_workspace_agents"),
    "resolve_exomind_command": ("exomind.hooks", "resolve_exomind_command"),
    "run_doctor": ("exomind.doctor", "run_doctor"),
    "sync_workspace": ("exomind.doctor", "sync_workspace"),
    "ExoMindMCPServer": ("exomind.mcp_server", "ExoMindMCPServer"),
    "CogMemPipeline": ("cogmem.pipeline", "CogMemPipeline"),
    "create_offline_pipeline": ("cogmem.pipeline", "create_offline_pipeline"),
    "MemoryTier": ("cogmem.contracts", "MemoryTier"),
    "RuleProposition": ("cogmem.contracts", "RuleProposition"),
    "MemoryCard": ("cogmem.contracts", "MemoryCard"),
    "CausalQuery": ("cogmem.contracts", "CausalQuery"),
    "MCDMScoreBreakdown": ("cogmem.contracts", "MCDMScoreBreakdown"),
    "GateDecision": ("cogmem.contracts", "GateDecision"),
    "ContradictionCheckResult": ("cogmem.contracts", "ContradictionCheckResult"),
    "DialogueTurn": ("cogmem.contracts", "DialogueTurn"),
    "DialogueBenchmarkSample": ("cogmem.contracts", "DialogueBenchmarkSample"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    import importlib

    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


__all__ = ["__version__", *_LAZY_EXPORTS.keys()]
