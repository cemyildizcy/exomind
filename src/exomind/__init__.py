"""ExoMind — Local-first memory for coding agents."""

from __future__ import annotations

from typing import Any

__version__ = "1.0.3"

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
    "ThreadItem": ("exomind.continuity", "ThreadItem"),
    "parse_threads": ("exomind.continuity", "parse_threads"),
    "close_thread": ("exomind.continuity", "close_thread"),
    "measure_continuity_hygiene": ("exomind.continuity", "measure_continuity_hygiene"),
    "append_daily_log": ("exomind.continuity", "append_daily_log"),
    "append_journal_entry": ("exomind.continuity", "append_journal_entry"),
    "record_knowledge_concept": ("exomind.continuity", "record_knowledge_concept"),
    "record_receipt": ("exomind.continuity", "record_receipt"),
    "compact_workspace": ("exomind.continuity", "compact_workspace"),
    "run_session_start": ("exomind.hooks", "run_session_start"),
    "run_session_end": ("exomind.hooks", "run_session_end"),
    "run_user_prompt": ("exomind.hooks", "run_user_prompt"),
    "run_pre_compact": ("exomind.hooks", "run_pre_compact"),
    "run_stop": ("exomind.hooks", "run_stop"),
    "run_post_tool": ("exomind.hooks", "run_post_tool"),
    "filter_cards_with_jev": ("exomind.jev", "filter_cards_with_jev"),
    "probe_jev_status": ("exomind.jev", "probe_jev_status"),
    "resolve_jev_config": ("exomind.jev", "resolve_jev_config"),
    "install_agent_hooks": ("exomind.hooks", "install_agent_hooks"),
    "uninstall_agent_hooks": ("exomind.hooks", "uninstall_agent_hooks"),
    "detect_installed_hooks": ("exomind.hooks", "detect_installed_hooks"),
    "detect_workspace_agents": ("exomind.hooks", "detect_workspace_agents"),
    "resolve_exomind_command": ("exomind.hooks", "resolve_exomind_command"),
    "run_doctor": ("exomind.doctor", "run_doctor"),
    "sync_workspace": ("exomind.doctor", "sync_workspace"),
    "run_audit": ("exomind.audit", "run_audit"),
    "CURRENT_SCHEMA_VERSION": ("exomind.updater", "CURRENT_SCHEMA_VERSION"),
    "check_pypi_update": ("exomind.updater", "check_pypi_update"),
    "get_cached_update_status": ("exomind.updater", "get_cached_update_status"),
    "migrate_workspace": ("exomind.updater", "migrate_workspace"),
    "run_update": ("exomind.updater", "run_update"),
    "list_backups": ("exomind.updater", "list_backups"),
    "run_rollback": ("exomind.updater", "run_rollback"),
    "ExoMindMCPServer": ("exomind.mcp_server", "ExoMindMCPServer"),
    "redact_secrets": ("exomind.portable", "redact_secrets"),
    "export_context_bundle": ("exomind.portable", "export_context_bundle"),
    "ingest_inbox": ("exomind.portable", "ingest_inbox"),
    "resolve_export_path": ("exomind.portable", "resolve_export_path"),
    "maybe_auto_export": ("exomind.portable", "maybe_auto_export"),
    "ExoMindHTTPServer": ("exomind.server_http", "ExoMindHTTPServer"),
    "create_http_server": ("exomind.server_http", "create_http_server"),
    "serve_http": ("exomind.server_http", "serve_http"),
    "build_setup_prompt": ("exomind.prompts", "build_setup_prompt"),
    "render_setup_prompt": ("exomind.prompts", "render_setup_prompt"),
    "discover_instruction_files": ("exomind.importer", "discover_instruction_files"),
    "import_existing_rules": ("exomind.importer", "import_existing_rules"),
    "ExoMindConfig": ("exomind.config", "ExoMindConfig"),
    "ExoMindPipeline": ("exomind.pipeline", "ExoMindPipeline"),
    "create_offline_pipeline": ("exomind.pipeline", "create_offline_pipeline"),
    "OllamaLlamaCppBackend": ("exomind.gating.llm_backends", "OllamaLlamaCppBackend"),
    "HuggingFaceNF4Backend": ("exomind.gating.llm_backends", "HuggingFaceNF4Backend"),
    "MemoryTier": ("exomind.contracts", "MemoryTier"),
    "RuleProposition": ("exomind.contracts", "RuleProposition"),
    "MemoryCard": ("exomind.contracts", "MemoryCard"),
    "CausalQuery": ("exomind.contracts", "CausalQuery"),
    "MCDMScoreBreakdown": ("exomind.contracts", "MCDMScoreBreakdown"),
    "GateDecision": ("exomind.contracts", "GateDecision"),
    "VaultDocHit": ("exomind.contracts", "VaultDocHit"),
    "ContradictionCheckResult": ("exomind.contracts", "ContradictionCheckResult"),
    "DialogueTurn": ("exomind.contracts", "DialogueTurn"),
    "DialogueBenchmarkSample": ("exomind.contracts", "DialogueBenchmarkSample"),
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
