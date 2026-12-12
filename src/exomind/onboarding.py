"""Interactive and non-interactive onboarding & project-scoped workspace management for ExoMind."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import yaml

from cogmem.cognitive.importance import (
    OMEGA_RULE,
    build_rule_proposition,
    classify_importance,
    extract_entities_and_roots,
)
from cogmem.contracts import CausalQuery, DialogueTurn, GateDecision, MemoryCard, MemoryTier
from cogmem.pipeline import ArmId, create_offline_pipeline
from cogmem.storage.markdown_cards import MarkdownCardStore
from cogmem.storage.sqlite_fts import SQLiteFTSStore
from cogmem.tokenization import count_tokens

_TR_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
    }
)


def slugify_project(name: str) -> str:
    """Convert a project name (EN or TR) into a clean filesystem-safe lowercase slug."""
    ascii_str = name.translate(_TR_ASCII_MAP).lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_str).strip("-")
    return slug or "default-project"


@dataclass
class ExoMindProfile:
    """User, agent, and project configuration captured during `exomind init`."""

    language: Literal["en", "tr"] = "en"
    user_name: str = "User"
    user_context: str = ""
    agent_name: str = "ExoMind"
    agent_role: str = "Cognitive Thinking Partner"
    agent_tone: str = "direct, concise, high-signal"
    project_name: str = "Default Project"
    project_slug: str = ""
    goals: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    obsidian: bool = False
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def __post_init__(self) -> None:
        if not self.project_slug:
            self.project_slug = slugify_project(self.project_name)


def _frontmatter(title: str, doc_type: str, profile: ExoMindProfile) -> str:
    if not profile.obsidian:
        return ""
    return (
        "---\n"
        f"title: {title}\n"
        f"project: {profile.project_slug}\n"
        f"type: {doc_type}\n"
        f"created: {profile.created_at_utc}\n"
        f"tags: [exomind, {doc_type}]\n"
        "---\n\n"
    )


def _render_core_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter(f"{profile.agent_name} Core", "core", profile)
    links = (
        "\n## Bağlantılar\n- [[Dashboard]] · [[Rules]] · [[Goals]] · [[Last-Session]] · [[Threads]] · [[Journal]]\n"
        if (profile.obsidian and profile.language == "tr")
        else (
            "\n## Links\n- [[Dashboard]] · [[Rules]] · [[Goals]] · [[Last-Session]] · [[Threads]] · [[Journal]]\n"
            if profile.obsidian
            else ""
        )
    )
    if profile.language == "tr":
        return (
            f"{fm}# {profile.agent_name} — Çekirdek Kimlik\n\n"
            f"- **Kullanıcı:** {profile.user_name}\n"
            f"- **Bağlam:** {profile.user_context or 'Belirtilmedi'}\n"
            f"- **Ajan Adı:** {profile.agent_name}\n"
            f"- **Rol:** {profile.agent_role}\n"
            f"- **Ton:** {profile.agent_tone}\n"
            f"- **Proje:** {profile.project_name} (`{profile.project_slug}`)\n"
            f"- **Dil:** Türkçe (`tr`)\n"
            f"- **Obsidian Vault Modu:** {'Açık (isteğe bağlı)' if profile.obsidian else 'Kapalı'}\n"
            f"- **Oluşturulma (UTC):** {profile.created_at_utc}\n"
            f"{links}"
        )
    return (
        f"{fm}# {profile.agent_name} — Core Identity\n\n"
        f"- **User:** {profile.user_name}\n"
        f"- **Context:** {profile.user_context or 'Not specified'}\n"
        f"- **Agent Name:** {profile.agent_name}\n"
        f"- **Role:** {profile.agent_role}\n"
        f"- **Tone:** {profile.agent_tone}\n"
        f"- **Project:** {profile.project_name} (`{profile.project_slug}`)\n"
        f"- **Language:** English (`en`)\n"
        f"- **Obsidian Vault Mode:** {'Enabled (optional)' if profile.obsidian else 'Disabled'}\n"
        f"- **Created (UTC):** {profile.created_at_utc}\n"
        f"{links}"
    )


def _render_goals_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter(f"{profile.project_name} Goals", "goals", profile)
    heading = "# Proje Hedefleri\n\n" if profile.language == "tr" else "# Project Goals\n\n"
    if not profile.goals:
        empty = "_Henüz hedef eklenmedi._\n" if profile.language == "tr" else "_No goals added yet._\n"
        return fm + heading + empty
    lines = [f"- [ ] {g.strip()}" for g in profile.goals if g.strip()]
    return fm + heading + "\n".join(lines) + "\n"


def _render_rules_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter(f"{profile.project_name} Rules", "rules", profile)
    if profile.language == "tr":
        heading = "# Değişmez Kurallar (M_rule, omega = 5.0)\n\n"
        empty = "_Henüz kural eklenmedi._\n"
    else:
        heading = "# Invariant Rules (M_rule, omega = 5.0)\n\n"
        empty = "_No rules added yet._\n"
    if not profile.rules:
        return fm + heading + empty
    lines = [f"- {r.strip()}" for r in profile.rules if r.strip()]
    return fm + heading + "\n".join(lines) + "\n"


def _render_last_session_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter("Last Session", "continuity", profile)
    if profile.language == "tr":
        return f"{fm}# Son Oturumlar (Last-Session)\n\n_Henüz oturum devir kartı yok._\n"
    return f"{fm}# Last Sessions\n\n_No session handoff cards recorded yet._\n"


def _render_threads_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter("Open Threads", "threads", profile)
    if profile.language == "tr":
        return f"{fm}# Açık Konular (Threads)\n\n## Open Threads\n\n_Henüz açık konu yok._\n\n## Closed Threads\n"
    return f"{fm}# Open Threads\n\n## Open Threads\n\n_No open threads yet._\n\n## Closed Threads\n"


def _render_journal_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter("Journal", "journal", profile)
    if profile.language == "tr":
        return f"{fm}# Dönüm Noktası Günlüğü (Journal)\n\n- **{profile.created_at_utc[:10]}:** `{profile.project_name}` ExoMind çalışma alanı başlatıldı.\n"
    return f"{fm}# Milestone Journal\n\n- **{profile.created_at_utc[:10]}:** Initialized `{profile.project_name}` ExoMind workspace.\n"


def _render_knowledge_index_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter("Knowledge Index", "knowledge", profile)
    if profile.language == "tr":
        return f"{fm}# Bilgi Dizini (Knowledge Index)\n\nSentezlenen kavram notları (`knowledge/concepts/`):\n\n"
    return f"{fm}# Knowledge Index\n\nSynthesized concept notes (`knowledge/concepts/`):\n\n"


def _render_dashboard_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter(f"{profile.project_name} Dashboard", "dashboard", profile)
    if profile.language == "tr":
        return (
            f"{fm}# {profile.project_name} — ExoMind Panosu\n\n"
            f"> Obsidian isteğe bağlı görsel katmandır; ExoMind çekirdeği düz Markdown + SQLite/FTS5 + MCDM ile bağımsız çalışır.\n\n"
            f"## Çekirdek & Süreklilik\n"
            f"- [[Core]] — Kullanıcı ve ajan kimliği\n"
            f"- [[Rules]] — Sabitlenen değişmez kurallar (`M_rule`, `omega = 5.0`)\n"
            f"- [[Goals]] — Aktif proje hedefleri\n"
            f"- [[Last-Session]] — Oturum devir kartları\n"
            f"- [[Threads]] — Açık konular ve sonraki adımlar\n"
            f"- [[Journal]] — Dönüm noktası günlüğü\n"
            f"- [[knowledge/index|Knowledge Index]] — Sentezlenen kalıcı bilgi tabanı\n"
        )
    return (
        f"{fm}# {profile.project_name} — ExoMind Dashboard\n\n"
        f"> Obsidian is an optional visual layer; ExoMind's core runs independently on plain Markdown + SQLite/FTS5 + MCDM.\n\n"
        f"## Core & Continuity\n"
        f"- [[Core]] — User and agent identity anchor\n"
        f"- [[Rules]] — Hard-pinned invariant rules (`M_rule`, `omega = 5.0`)\n"
        f"- [[Goals]] — Active project goals\n"
        f"- [[Last-Session]] — Per-session handoff cards\n"
        f"- [[Threads]] — Open threads & next steps\n"
        f"- [[Journal]] — Milestone log\n"
        f"- [[knowledge/index|Knowledge Index]] — Synthesized permanent knowledge\n"
    )


def _scaffold_obsidian_vault(ws_dir: Path, profile: ExoMindProfile) -> None:
    """Create optional `.obsidian/app.json`, `.obsidian/graph.json`, and `Dashboard.md`."""
    obs_dir = ws_dir / ".obsidian"
    obs_dir.mkdir(parents=True, exist_ok=True)
    app_cfg = {
        "alwaysUpdateLinks": True,
        "newLinkFormat": "shortest",
        "useMarkdownLinks": False,
        "showUnsupportedFiles": False,
    }
    graph_cfg = {
        "collapse-filter": False,
        "showArrow": True,
        "colorGroups": [
            {"query": "file:Rules", "color": {"a": 1, "rgb": 14701138}},
            {"query": "file:Core", "color": {"a": 1, "rgb": 13542474}},
            {"query": "file:Threads", "color": {"a": 1, "rgb": 4886754}},
            {"query": "path:daily", "color": {"a": 1, "rgb": 10066329}},
            {"query": "path:knowledge", "color": {"a": 1, "rgb": 3394611}},
        ],
    }
    (obs_dir / "app.json").write_text(json.dumps(app_cfg, indent=2), encoding="utf-8")
    (obs_dir / "graph.json").write_text(json.dumps(graph_cfg, indent=2), encoding="utf-8")
    (ws_dir / "Dashboard.md").write_text(_render_dashboard_md(profile), encoding="utf-8")


class ExoMindWorkspace:
    """Project-scoped `.exomind/<project_slug>/` workspace with full companion layer + SQLite/FTS5 + Markdown cards."""

    def __init__(self, workspace_dir: Path, profile: ExoMindProfile) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.profile = profile
        self.profile_path = self.workspace_dir / "profile.yaml"
        self.core_path = self.workspace_dir / "Core.md"
        self.rules_path = self.workspace_dir / "Rules.md"
        self.goals_path = self.workspace_dir / "Goals.md"
        self.last_session_path = self.workspace_dir / "Last-Session.md"
        self.threads_path = self.workspace_dir / "Threads.md"
        self.journal_path = self.workspace_dir / "Journal.md"
        self.daily_dir = self.workspace_dir / "daily"
        self.knowledge_dir = self.workspace_dir / "knowledge"
        self.knowledge_index_path = self.knowledge_dir / "index.md"
        self.knowledge_concepts_dir = self.knowledge_dir / "concepts"
        self.receipts_dir = self.workspace_dir / "receipts"
        self.archive_dir = self.workspace_dir / "archive"
        self.dashboard_path = self.workspace_dir / "Dashboard.md"
        self.sqlite_path = self.workspace_dir / "memory.sqlite"
        self.cards_dir = self.workspace_dir / "cards"

        self.sqlite_store = SQLiteFTSStore(self.sqlite_path)
        self.markdown_store = MarkdownCardStore(self.cards_dir)

    @property
    def dialogue_id(self) -> str:
        return self.profile.project_slug

    def _next_turn_index_and_ts(self) -> tuple[int, float]:
        existing = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
        )
        if not existing:
            return 0, 0.0
        max_idx = max(int(c.metadata.get("turn_index", 0)) for c in existing)
        max_ts = max(float(c.created_ts_hours) for c in existing)
        created_dt = datetime.strptime(self.profile.created_at_utc, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        elapsed_h = max(0.0, (datetime.now(timezone.utc) - created_dt).total_seconds() / 3600.0)
        next_ts = max(elapsed_h, max_ts + 0.01)
        return max_idx + 1, next_ts

    def remember(
        self,
        text: str,
        *,
        speaker: str = "user",
        force_rule: bool = False,
        session_id: int = 1,
    ) -> MemoryCard:
        """Classify and persist a memory entry (or explicit invariant rule) into SQLite + Markdown."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot remember empty text.")

        turn_index, ts_hours = self._next_turn_index_and_ts()
        turn_id = f"{self.dialogue_id}_t{turn_index}"
        lang = self.profile.language

        if force_rule:
            entities, roots = extract_entities_and_roots(cleaned, language=lang, use_nlp_models=False)
            rule_prop = build_rule_proposition(
                text=cleaned,
                language=lang,
                entities=entities,
                concept_roots=roots,
                created_ts_hours=ts_hours,
                source_turn_id=turn_id,
            )
            tier = MemoryTier.RULE
            omega = OMEGA_RULE
            reason = "explicit_invariant_rule"
        else:
            cls = classify_importance(
                cleaned,
                language=lang,
                created_ts_hours=ts_hours,
                source_turn_id=turn_id,
                use_nlp_models=False,
            )
            entities = cls.entities
            roots = cls.concept_roots
            rule_prop = cls.rule_prop
            tier = cls.tier
            omega = float(cls.omega)
            reason = cls.reason

        formatted = f"{speaker}: {cleaned}"
        card = MemoryCard(
            card_id=f"card_{turn_id}",
            dialogue_id=self.dialogue_id,
            tier=tier,
            text=formatted,
            token_count=count_tokens(formatted),
            created_ts_hours=ts_hours,
            last_access_ts_hours=ts_hours,
            retrieval_count=0,
            omega=omega,
            entities=entities,
            concept_roots=roots,
            source_turn_ids=(turn_id,),
            rule_prop=rule_prop,
            metadata={
                "turn_index": turn_index,
                "session_id": session_id,
                "speaker": speaker,
                "language": lang,
                "importance_reason": reason,
            },
        )
        self.sqlite_store.upsert_card(card, turn_index=turn_index)
        self.markdown_store.save_card(card)

        if tier == MemoryTier.RULE and cleaned not in self.profile.rules:
            self.profile.rules.append(cleaned)
            self.rules_path.write_text(_render_rules_md(self.profile), encoding="utf-8")
            self.profile_path.write_text(
                yaml.safe_dump(asdict(self.profile), allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
        return card

    def recall(
        self,
        query_text: str,
        *,
        arm_id: ArmId = "arm5",
        budget_total: int = 1000,
        max_rule_tokens: int = 250,
    ) -> GateDecision:
        """Run causal retrieval + explainable MCDM gating over all stored workspace memories."""
        cards = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
        )
        if not cards:
            return GateDecision(
                arm_id=arm_id,
                budget_total=budget_total,
                budget_rule_used=0,
                budget_dyn_cap=budget_total,
                budget_dyn_used=0,
                raw_history_tokens=0,
                pinned_rules=[],
                selected_cards=[],
                ranked_breakdowns=[],
                latency_ms=0.0,
                ppr_pruned_bplan=False,
            )

        max_idx = max(int(c.metadata.get("turn_index", 0)) for c in cards)
        max_ts = max(float(c.created_ts_hours) for c in cards)
        query = CausalQuery(
            query_id=f"q_{int(time.time() * 1000)}",
            dialogue_id=self.dialogue_id,
            text=query_text.strip(),
            query_ts_hours=max_ts + 0.1,
            turn_index=max_idx + 1,
            language=self.profile.language,
        )

        pipeline = create_offline_pipeline(dim=128, use_nlp_models=False)
        try:
            ordered = sorted(cards, key=lambda c: (c.created_ts_hours, int(c.metadata.get("turn_index", 0))))
            texts = [c.text for c in ordered]
            tidx_list = [int(c.metadata.get("turn_index", i)) for i, c in enumerate(ordered)]
            for c, tidx in zip(ordered, tidx_list):
                pipeline.sqlite_store.upsert_card(c, turn_index=tidx)
                turn = DialogueTurn(
                    turn_id=c.source_turn_ids[0] if c.source_turn_ids else c.card_id,
                    dialogue_id=c.dialogue_id,
                    session_id=int(c.metadata.get("session_id", 1)),
                    turn_index=tidx,
                    speaker=str(c.metadata.get("speaker", "user")),
                    text=c.text,
                    ts_hours=c.created_ts_hours,
                    language=self.profile.language,
                )
                pipeline._get_graph(self.dialogue_id).ingest_turn(turn, c.entities, c.concept_roots)
                pipeline._turns.setdefault(self.dialogue_id, []).append(turn)
                pipeline._turn_tokens[turn.turn_id] = c.token_count

            vecs = pipeline.embedder.encode(texts)
            pipeline.hnsw_index.add_cards(ordered, vecs, turn_indices=tidx_list)

            decision = pipeline.select_memory(
                query,
                arm_id=arm_id,
                budget_total=budget_total,
                max_rule_tokens=max_rule_tokens,
                reinforce_selected=True,
            )
            for sc in decision.selected_cards:
                self.sqlite_store.upsert_card(sc)
                self.markdown_store.save_card(sc)
            return decision
        finally:
            pipeline.close()

    def status(self) -> dict[str, Any]:
        """Return workspace summary including memory counts by tier, continuity files, and active rules."""
        cards = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
        )
        tier_counts = {
            "rule": sum(1 for c in cards if c.tier == MemoryTier.RULE),
            "semantic": sum(1 for c in cards if c.tier == MemoryTier.SEMANTIC),
            "episodic": sum(1 for c in cards if c.tier == MemoryTier.EPISODIC),
        }
        return {
            "project_name": self.profile.project_name,
            "project_slug": self.profile.project_slug,
            "language": self.profile.language,
            "user_name": self.profile.user_name,
            "agent_name": self.profile.agent_name,
            "agent_role": self.profile.agent_role,
            "obsidian": bool(self.profile.obsidian),
            "workspace_dir": str(self.workspace_dir),
            "total_cards": len(cards),
            "tier_counts": tier_counts,
            "goals_count": len(self.profile.goals),
            "active_rules": [c.text for c in cards if c.tier == MemoryTier.RULE],
        }


def init_exomind_workspace(base_dir: Path | str, profile: ExoMindProfile) -> ExoMindWorkspace:
    """Create `.exomind/<project_slug>/`, scaffold full companion/continuity layer, optional Obsidian config, and seed M_rule cards."""
    root = Path(base_dir)
    exomind_root = root / ".exomind"
    ws_dir = exomind_root / profile.project_slug
    for sub in ("cards", "daily", "knowledge/concepts", "receipts", "archive"):
        (ws_dir / sub).mkdir(parents=True, exist_ok=True)

    (ws_dir / "profile.yaml").write_text(
        yaml.safe_dump(asdict(profile), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    (ws_dir / "Core.md").write_text(_render_core_md(profile), encoding="utf-8")
    (ws_dir / "Rules.md").write_text(_render_rules_md(profile), encoding="utf-8")
    (ws_dir / "Goals.md").write_text(_render_goals_md(profile), encoding="utf-8")
    (ws_dir / "Last-Session.md").write_text(_render_last_session_md(profile), encoding="utf-8")
    (ws_dir / "Threads.md").write_text(_render_threads_md(profile), encoding="utf-8")
    (ws_dir / "Journal.md").write_text(_render_journal_md(profile), encoding="utf-8")
    (ws_dir / "knowledge" / "index.md").write_text(_render_knowledge_index_md(profile), encoding="utf-8")

    if profile.obsidian:
        _scaffold_obsidian_vault(ws_dir, profile)

    (exomind_root / "active.json").write_text(
        json.dumps({"active_project": profile.project_slug}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ws = ExoMindWorkspace(ws_dir, profile)

    initial_rules = [r.strip() for r in profile.rules if r.strip()]
    for rule_text in initial_rules:
        ws.remember(rule_text, speaker="user", force_rule=True)

    return ws


def load_active_workspace(base_dir: Path | str, project_slug: str | None = None) -> ExoMindWorkspace | None:
    """Load the active `.exomind/<project_slug>/` workspace from `base_dir`, or None if uninitialized."""
    exomind_root = Path(base_dir) / ".exomind"
    if not exomind_root.exists():
        return None

    slug = project_slug
    if not slug:
        active_file = exomind_root / "active.json"
        if not active_file.exists():
            return None
        active_data = json.loads(active_file.read_text(encoding="utf-8"))
        slug = str(active_data.get("active_project", "")).strip()
        if not slug:
            return None

    ws_dir = exomind_root / slug
    profile_path = ws_dir / "profile.yaml"
    if not profile_path.exists():
        return None
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    profile = ExoMindProfile(**raw)
    return ExoMindWorkspace(ws_dir, profile)


def _split_items(raw: str) -> list[str]:
    if not raw.strip():
        return []
    parts = re.split(r"[;\n]+", raw)
    return [p.strip() for p in parts if p.strip()]


def interactive_onboarding(
    base_dir: Path | str,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> ExoMindWorkspace:
    """Run the 6-step interactive `exomind init` onboarding wizard (TR or EN), including optional Obsidian mode."""
    output_fn("=== ExoMind — Cognitive Memory Setup ===")
    lang_raw = input_fn("[1/6] Language / Dil (en/tr) [en]: ").strip().lower()
    lang: Literal["en", "tr"] = "tr" if lang_raw.startswith("tr") else "en"

    if lang == "tr":
        user_name = input_fn("[2/6] Adınız [Kullanıcı]: ").strip() or "Kullanıcı"
        user_context = input_fn("      Kısa bağlamınız (örn. bölüm, iş, odak): ").strip()
        agent_name = input_fn("[3/6] Ajan adı [ExoMind]: ").strip() or "ExoMind"
        agent_role = input_fn("      Ajan rolü [Bilişsel Düşünme Ortağı]: ").strip() or "Bilişsel Düşünme Ortağı"
        agent_tone = input_fn("      Ton [doğrudan, yüksek sinyal, öz]: ").strip() or "doğrudan, yüksek sinyal, öz"
        project_name = input_fn("[4/6] Proje adı [Ana Proje]: ").strip() or "Ana Proje"
        goals_raw = input_fn("      Ana hedefler (';' ile ayırın): ").strip()
        rules_raw = input_fn("[5/6] Başlangıç değişmez kuralları (omega=5.0, ';' ile ayırın): ").strip()
        obs_raw = (
            input_fn(
                "[6/6] Obsidian Vault modu açılsın mı? (Zorunlu DEĞİLDİR, tamamen isteğe bağlıdır — "
                "yalnızca şık Graph View ve görsel not gezintisi içindir) [e/H]: "
            )
            .strip()
            .lower()
        )
        obsidian = obs_raw in ("e", "evet", "y", "yes", "1", "true")
    else:
        user_name = input_fn("[2/6] Your name [User]: ").strip() or "User"
        user_context = input_fn("      Short context (e.g. role, focus area): ").strip()
        agent_name = input_fn("[3/6] Agent name [ExoMind]: ").strip() or "ExoMind"
        agent_role = input_fn("      Agent role [Cognitive Thinking Partner]: ").strip() or "Cognitive Thinking Partner"
        agent_tone = input_fn("      Tone [direct, concise, high-signal]: ").strip() or "direct, concise, high-signal"
        project_name = input_fn("[4/6] Project name [Main Project]: ").strip() or "Main Project"
        goals_raw = input_fn("      Primary goals (separate with ';'): ").strip()
        rules_raw = input_fn("[5/6] Initial invariant rules (omega=5.0, separate with ';'): ").strip()
        obs_raw = (
            input_fn(
                "[6/6] Enable Obsidian Vault mode? (NOT mandatory, completely optional — "
                "purely for sleek Graph View and visual note browsing) [y/N]: "
            )
            .strip()
            .lower()
        )
        obsidian = obs_raw in ("y", "yes", "1", "true")

    profile = ExoMindProfile(
        language=lang,
        user_name=user_name,
        user_context=user_context,
        agent_name=agent_name,
        agent_role=agent_role,
        agent_tone=agent_tone,
        project_name=project_name,
        goals=_split_items(goals_raw),
        rules=_split_items(rules_raw),
        obsidian=obsidian,
    )
    ws = init_exomind_workspace(base_dir, profile)
    if lang == "tr":
        output_fn(f"\n[OK] ExoMind çalışma alanı oluşturuldu: {ws.workspace_dir}")
    else:
        output_fn(f"\n[OK] ExoMind workspace initialized at: {ws.workspace_dir}")
    return ws
