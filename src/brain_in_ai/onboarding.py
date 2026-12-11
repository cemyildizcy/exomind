"""Interactive and non-interactive onboarding & project-scoped workspace management for brAIn."""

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
class BrainProfile:
    """User, agent, and project configuration captured during `brAIn init`."""

    language: Literal["en", "tr"] = "en"
    user_name: str = "User"
    user_context: str = ""
    agent_name: str = "brAIn"
    agent_role: str = "Cognitive Thinking Partner"
    agent_tone: str = "direct, concise, high-signal"
    project_name: str = "Default Project"
    project_slug: str = ""
    goals: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def __post_init__(self) -> None:
        if not self.project_slug:
            self.project_slug = slugify_project(self.project_name)


def _render_core_md(profile: BrainProfile) -> str:
    if profile.language == "tr":
        return (
            f"# {profile.agent_name} — Çekirdek Kimlik\n\n"
            f"- **Kullanıcı:** {profile.user_name}\n"
            f"- **Bağlam:** {profile.user_context or 'Belirtilmedi'}\n"
            f"- **Ajan Adı:** {profile.agent_name}\n"
            f"- **Rol:** {profile.agent_role}\n"
            f"- **Ton:** {profile.agent_tone}\n"
            f"- **Proje:** {profile.project_name} (`{profile.project_slug}`)\n"
            f"- **Dil:** Türkçe (`tr`)\n"
            f"- **Oluşturulma (UTC):** {profile.created_at_utc}\n"
        )
    return (
        f"# {profile.agent_name} — Core Identity\n\n"
        f"- **User:** {profile.user_name}\n"
        f"- **Context:** {profile.user_context or 'Not specified'}\n"
        f"- **Agent Name:** {profile.agent_name}\n"
        f"- **Role:** {profile.agent_role}\n"
        f"- **Tone:** {profile.agent_tone}\n"
        f"- **Project:** {profile.project_name} (`{profile.project_slug}`)\n"
        f"- **Language:** English (`en`)\n"
        f"- **Created (UTC):** {profile.created_at_utc}\n"
    )


def _render_goals_md(profile: BrainProfile) -> str:
    heading = "# Proje Hedefleri\n\n" if profile.language == "tr" else "# Project Goals\n\n"
    if not profile.goals:
        empty = "_Henüz hedef eklenmedi._\n" if profile.language == "tr" else "_No goals added yet._\n"
        return heading + empty
    lines = [f"- [ ] {g.strip()}" for g in profile.goals if g.strip()]
    return heading + "\n".join(lines) + "\n"


def _render_rules_md(profile: BrainProfile) -> str:
    if profile.language == "tr":
        heading = "# Değişmez Kurallar (M_rule, omega = 5.0)\n\n"
        empty = "_Henüz kural eklenmedi._\n"
    else:
        heading = "# Invariant Rules (M_rule, omega = 5.0)\n\n"
        empty = "_No rules added yet._\n"
    if not profile.rules:
        return heading + empty
    lines = [f"- {r.strip()}" for r in profile.rules if r.strip()]
    return heading + "\n".join(lines) + "\n"


class BrainWorkspace:
    """Project-scoped `.brain/<project_slug>/` workspace with SQLite/FTS5 + Markdown cards."""

    def __init__(self, workspace_dir: Path, profile: BrainProfile) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.profile = profile
        self.profile_path = self.workspace_dir / "profile.yaml"
        self.core_path = self.workspace_dir / "Core.md"
        self.rules_path = self.workspace_dir / "Rules.md"
        self.goals_path = self.workspace_dir / "Goals.md"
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
        # Monotonic hour timestamp relative to workspace creation (at least +0.01h step for causality)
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

        # Build deterministic offline pipeline over stored cards preserving exact stored tier/omega/rules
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
            # Persist updated retrieval_count / last_access_ts_hours back to workspace SQLite
            for sc in decision.selected_cards:
                self.sqlite_store.upsert_card(sc)
                self.markdown_store.save_card(sc)
            return decision
        finally:
            pipeline.close()

    def status(self) -> dict[str, Any]:
        """Return workspace summary including memory counts by tier and active rules."""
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
            "workspace_dir": str(self.workspace_dir),
            "total_cards": len(cards),
            "tier_counts": tier_counts,
            "goals_count": len(self.profile.goals),
            "active_rules": [c.text for c in cards if c.tier == MemoryTier.RULE],
        }


def init_brain_workspace(base_dir: Path | str, profile: BrainProfile) -> BrainWorkspace:
    """Create `.brain/<project_slug>/`, write Core/Rules/Goals/profile.yaml, and seed M_rule cards."""
    root = Path(base_dir)
    brain_root = root / ".brain"
    ws_dir = brain_root / profile.project_slug
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "cards").mkdir(parents=True, exist_ok=True)

    # Save profile.yaml, Core.md, Rules.md, Goals.md (UTF-8)
    (ws_dir / "profile.yaml").write_text(
        yaml.safe_dump(asdict(profile), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    (ws_dir / "Core.md").write_text(_render_core_md(profile), encoding="utf-8")
    (ws_dir / "Rules.md").write_text(_render_rules_md(profile), encoding="utf-8")
    (ws_dir / "Goals.md").write_text(_render_goals_md(profile), encoding="utf-8")

    # Mark active workspace
    (brain_root / "active.json").write_text(
        json.dumps({"active_project": profile.project_slug}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ws = BrainWorkspace(ws_dir, profile)

    # Persist every initial invariant rule as MemoryTier.RULE (omega = 5.0)
    initial_rules = [r.strip() for r in profile.rules if r.strip()]
    for rule_text in initial_rules:
        ws.remember(rule_text, speaker="user", force_rule=True)

    return ws


def load_active_workspace(base_dir: Path | str, project_slug: str | None = None) -> BrainWorkspace | None:
    """Load the active `.brain/<project_slug>/` workspace from `base_dir`, or None if uninitialized."""
    brain_root = Path(base_dir) / ".brain"
    if not brain_root.exists():
        return None

    slug = project_slug
    if not slug:
        active_file = brain_root / "active.json"
        if not active_file.exists():
            return None
        active_data = json.loads(active_file.read_text(encoding="utf-8"))
        slug = str(active_data.get("active_project", "")).strip()
        if not slug:
            return None

    ws_dir = brain_root / slug
    profile_path = ws_dir / "profile.yaml"
    if not profile_path.exists():
        return None
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    profile = BrainProfile(**raw)
    return BrainWorkspace(ws_dir, profile)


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
) -> BrainWorkspace:
    """Run the 5-step interactive `brAIn init` onboarding wizard (TR or EN)."""
    output_fn("=== brAIn (Brain in AI) — Cognitive Memory Setup ===")
    lang_raw = input_fn("[1/5] Language / Dil (en/tr) [en]: ").strip().lower()
    lang: Literal["en", "tr"] = "tr" if lang_raw.startswith("tr") else "en"

    if lang == "tr":
        user_name = input_fn("[2/5] Adınız [Kullanıcı]: ").strip() or "Kullanıcı"
        user_context = input_fn("      Kısa bağlamınız (örn. bölüm, iş, odak): ").strip()
        agent_name = input_fn("[3/5] Ajan adı [brAIn]: ").strip() or "brAIn"
        agent_role = input_fn("      Ajan rolü [Bilişsel Düşünme Ortağı]: ").strip() or "Bilişsel Düşünme Ortağı"
        agent_tone = input_fn("      Ton [doğrudan, yüksek sinyal, öz]: ").strip() or "doğrudan, yüksek sinyal, öz"
        project_name = input_fn("[4/5] Proje adı [Ana Proje]: ").strip() or "Ana Proje"
        goals_raw = input_fn("      Ana hedefler (';' ile ayırın): ").strip()
        rules_raw = input_fn("[5/5] Başlangıç değişmez kuralları (omega=5.0, ';' ile ayırın): ").strip()
    else:
        user_name = input_fn("[2/5] Your name [User]: ").strip() or "User"
        user_context = input_fn("      Short context (e.g. role, focus area): ").strip()
        agent_name = input_fn("[3/5] Agent name [brAIn]: ").strip() or "brAIn"
        agent_role = input_fn("      Agent role [Cognitive Thinking Partner]: ").strip() or "Cognitive Thinking Partner"
        agent_tone = input_fn("      Tone [direct, concise, high-signal]: ").strip() or "direct, concise, high-signal"
        project_name = input_fn("[4/5] Project name [Main Project]: ").strip() or "Main Project"
        goals_raw = input_fn("      Primary goals (separate with ';'): ").strip()
        rules_raw = input_fn("[5/5] Initial invariant rules (omega=5.0, separate with ';'): ").strip()

    profile = BrainProfile(
        language=lang,
        user_name=user_name,
        user_context=user_context,
        agent_name=agent_name,
        agent_role=agent_role,
        agent_tone=agent_tone,
        project_name=project_name,
        goals=_split_items(goals_raw),
        rules=_split_items(rules_raw),
    )
    ws = init_brain_workspace(base_dir, profile)
    if lang == "tr":
        output_fn(f"\n[OK] brAIn çalışma alanı oluşturuldu: {ws.workspace_dir}")
    else:
        output_fn(f"\n[OK] brAIn workspace initialized at: {ws.workspace_dir}")
    return ws
