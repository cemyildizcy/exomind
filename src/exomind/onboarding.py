"""Interactive and non-interactive onboarding & project-scoped workspace management for ExoMind."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import time
import unicodedata
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Literal, Sequence

import yaml

from exomind.cognitive.ebbinghaus import compute_card_retention
from exomind.cognitive.importance import (
    _NON_USER_SPEAKERS,
    OMEGA_RULE,
    OMEGA_SEMANTIC,
    build_rule_proposition,
    classify_importance,
    extract_entities_and_roots,
)
from exomind.contracts import CausalQuery, DialogueTurn, GateDecision, MemoryCard, MemoryTier
from exomind.locking import vault_locked, write_text_atomic
from exomind.memory_policy import (
    is_card_expired,
    is_only_private,
    lint_rule_text,
    normalize_rule_text,
    parse_path_globs,
    render_rules_view_marker,
    render_rule_meta_comment,
    resolve_rule_lane_tokens,
    strip_private,
    validate_path_globs,
)
from exomind.rule_scope import is_other_choice, rule_scope, scope_covers
from exomind.storage.markdown_cards import MarkdownCardStore
from exomind.storage.sqlite_fts import SQLiteFTSStore
from exomind.tokenization import count_tokens
from exomind.turkish_change import decision_change, read_decision
from exomind.vault_index import resolve_workspace_path

ArmId = Literal["arm1", "arm2", "arm3", "arm4", "arm5"]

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


def suggest_os_folder_name(user_name: str) -> str:
    """Build a personal second-brain folder name in ``<NameSurname>OS`` PascalCase format (e.g. ``CemYildizOS``)."""
    cleaned = user_name.strip()
    if not cleaned or cleaned.lower() in {"user", "kullanıcı", "kullanici"}:
        return "ExoMindOS"
    ascii_str = cleaned.translate(_TR_ASCII_MAP)
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", ascii_str) if tok]
    if not tokens:
        return "ExoMindOS"
    pascal = "".join(tok[0].upper() + tok[1:] for tok in tokens)
    if pascal.upper().endswith("OS") and len(pascal) > 2:
        return pascal[:-2] + "OS"
    return f"{pascal}OS"


def default_documents_dir() -> Path:
    """Return the user's standard Documents directory (``~/Documents``) for clean personal OS vaults."""
    return (Path.home() / "Documents").resolve()


def find_exomind_root(start_dir: Path | str) -> Path | None:
    """Walk upward from ``start_dir`` to find the nearest directory containing ``.exomind/``."""
    current = Path(start_dir).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / ".exomind").is_dir():
            return candidate
    return None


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
    jev: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "timeout_s": 5.0})
    export_path: str = ""
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    # v0.7.0+: product rule lane in tokens (None = unlimited). Only written to profile.yaml when set
    # explicitly, so older ExoMind versions sharing the vault never see an unknown key.
    rule_lane_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.project_slug:
            self.project_slug = slugify_project(self.project_name)
        if not isinstance(self.jev, dict):
            self.jev = {"enabled": False, "timeout_s": 5.0}
        else:
            self.jev.setdefault("enabled", False)
            self.jev.setdefault("timeout_s", 5.0)


#: Profile keys introduced after v0.6.5. They are omitted from profile.yaml while they hold their default
#: value and were not present in the loaded file, keeping the vault readable by 0.6.x machines.
_OPTIONAL_PROFILE_KEYS: dict[str, Any] = {"rule_lane_tokens": None}


def profile_from_mapping(raw: dict[str, Any] | None) -> ExoMindProfile:
    """Build a profile tolerating unknown keys (written by newer/older ExoMind versions on synced vaults).

    Unknown keys are kept verbatim in ``profile._extra_fields`` and written back unchanged on save.
    """
    data = dict(raw or {})
    known = {f.name for f in fields(ExoMindProfile)}
    kwargs = {k: v for k, v in data.items() if k in known}
    extras = {k: v for k, v in data.items() if k not in known}
    profile = ExoMindProfile(**kwargs)
    profile._extra_fields = extras  # type: ignore[attr-defined]
    profile._explicit_keys = set(kwargs)  # type: ignore[attr-defined]
    return profile


def profile_to_mapping(profile: ExoMindProfile) -> dict[str, Any]:
    """Serialize a profile for profile.yaml: known fields (minus untouched optional keys) + preserved extras."""
    data = asdict(profile)
    explicit: set[str] = set(getattr(profile, "_explicit_keys", set()))
    for key, default in _OPTIONAL_PROFILE_KEYS.items():
        if key in data and data[key] == default and key not in explicit:
            data.pop(key)
    for key, val in dict(getattr(profile, "_extra_fields", {}) or {}).items():
        if key not in data:
            data[key] = val
    return data


def set_profile_value(profile: ExoMindProfile, key: str, value: Any) -> None:
    """Explicitly set a profile field and mark it for persistence (even when equal to its default)."""
    setattr(profile, key, value)
    explicit: set[str] = set(getattr(profile, "_explicit_keys", set()))
    explicit.add(key)
    profile._explicit_keys = explicit  # type: ignore[attr-defined]


def _ensure_exomind_gitignore(exomind_root: Path) -> None:
    """Idempotently ensure `.exomind/.gitignore` ignores transient local files."""
    gi_path = exomind_root / ".gitignore"
    entries = (
        "session-touched.json",
        "session-state/",
        ".antigravity_sessions.json",
        "*.sqlite-wal",
        "*.sqlite-shm",
        "update.log",
        "update-rollback/",
        ".*.tmp",
    )
    if gi_path.exists():
        lines = gi_path.read_text(encoding="utf-8", errors="replace").splitlines()
        existing = {ln.strip() for ln in lines}
        missing = [e for e in entries if e not in existing]
        if not missing:
            return
        while lines and not lines[-1].strip():
            lines.pop()
        lines.extend(missing)
        gi_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        exomind_root.mkdir(parents=True, exist_ok=True)
        gi_path.write_text("\n".join(entries) + "\n", encoding="utf-8")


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


def _render_rules_md(
    profile: ExoMindProfile,
    superseded_entries: Sequence[tuple[str, str]] = (),
    rule_meta: dict[str, str] | None = None,
) -> str:
    fm = _frontmatter(f"{profile.project_name} Rules", "rules", profile)
    if profile.language == "tr":
        heading = "# Değişmez Kurallar (M_rule, omega = 5.0)\n\n"
        empty = "_Henüz kural eklenmedi._\n"
        sup_heading = "\n## Geçersiz Kılınan Kurallar\n\n"
    else:
        heading = "# Invariant Rules (M_rule, omega = 5.0)\n\n"
        empty = "_No rules added yet._\n"
        sup_heading = "\n## Superseded Rules\n\n"

    active_lines: list[str] = []
    bullets: list[str] = []
    for r in profile.rules:
        text = normalize_rule_text(r)
        if not text:
            continue
        active_lines.append(f"- {text}")
        bullets.append(text)
        meta_line = (rule_meta or {}).get(r.strip()) or (rule_meta or {}).get(text)
        if meta_line:
            # Indented HTML comment: ignored by "- " bullet parsers (incl. ExoMind <= 0.6.5)
            active_lines.append(meta_line)
    body = ("\n".join(active_lines) + "\n") if active_lines else empty
    # Generated-view marker: lets reconcile tell an untouched ExoMind view from a hand edit or a view
    # regenerated by an older version (which drops this line).
    body += "\n" + render_rules_view_marker(bullets) + "\n"
    if superseded_entries:
        sup_lines = [
            f"* ~~{raw_text.strip()}~~ (`superseded_by={sup_by}`)"
            for raw_text, sup_by in superseded_entries
            if raw_text.strip()
        ]
        if sup_lines:
            body += sup_heading + "\n".join(sup_lines) + "\n"
    return fm + heading + body


def _render_last_session_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter("Last Session", "continuity", profile)
    if profile.language == "tr":
        return f"{fm}# Son Oturumlar (Last-Session)\n\n_Henüz oturum devir kartı yok._\n"
    return f"{fm}# Last Sessions\n\n_No session handoff cards recorded yet._\n"


def _render_threads_md(profile: ExoMindProfile) -> str:
    fm = _frontmatter("Threads", "threads", profile)
    if profile.language == "tr":
        return f"{fm}# Konular (Threads)\n\n## Open Threads\n\n_Henüz açık konu yok._\n\n## Closed Threads\n"
    return f"{fm}# Threads\n\n## Open Threads\n\n_No open threads yet._\n\n## Closed Threads\n"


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
            f"- [[knowledge/index|Bilgi Dizini]] — Sentezlenen kalıcı bilgi tabanı\n"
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
            {"query": "path:cards", "color": {"a": 1, "rgb": 2450411}},
        ],
    }
    (obs_dir / "app.json").write_text(json.dumps(app_cfg, indent=2), encoding="utf-8")
    (obs_dir / "graph.json").write_text(json.dumps(graph_cfg, indent=2), encoding="utf-8")
    (ws_dir / "Dashboard.md").write_text(_render_dashboard_md(profile), encoding="utf-8")


def _card_raw_rule_text(card: MemoryCard) -> str:
    if card.rule_prop is not None and card.rule_prop.raw_text.strip():
        return card.rule_prop.raw_text.strip()
    if ":" in card.text:
        return card.text.split(":", 1)[1].strip()
    return card.text.strip()


def _is_card_active(card: MemoryCard) -> bool:
    if card.metadata.get("archived", False):
        return False
    if card.tier == MemoryTier.RULE and card.rule_prop is not None and not card.rule_prop.active:
        return False
    return True


def _is_card_live(card: MemoryCard, *, now_dt: datetime | None = None) -> bool:
    """Active and not past ``metadata.expires_at`` (expired cards stay in Rules.md/DB until compacted)."""
    return _is_card_active(card) and not is_card_expired(card, now_dt=now_dt)


def _card_plain_text(card: MemoryCard) -> str:
    """Return the user-authored text of a card without the ``speaker:`` prefix."""
    if card.tier == MemoryTier.RULE:
        return _card_raw_rule_text(card)
    txt = str(card.text).strip()
    speaker = str(card.metadata.get("speaker", "")).strip()
    if speaker and txt.lower().startswith(f"{speaker.lower()}:"):
        return txt.split(":", 1)[1].strip()
    return txt


_RULE_SUBJECT_STOPWORDS: frozenset[str] = frozenset(
    {
        # English polarity / function words
        "always", "never", "use", "using", "used", "dont", "don", "not", "and", "the", "for", "with", "from",
        "into", "this", "that", "these", "those", "instead", "only", "all", "any", "every", "must", "should",
        "can", "are", "was", "were", "you", "your", "our", "its", "his", "her", "their", "has", "have", "had",
        "will", "would", "when", "then", "than", "but", "also", "via", "per", "out", "off", "too", "very",
        # Turkish polarity / function words (ASCII-folded)
        "her", "zaman", "asla", "hep", "kullan", "kullanma", "kullanin", "ile", "icin", "veya", "ama", "fakat",
        "gibi", "daha", "cok", "bir", "bu", "su", "olarak", "olan", "yap", "yapma", "etme", "degil", "sadece",
        "yerine", "once", "sonra", "kadar", "hic", "bunu", "onu", "dosya",
    }
)
# Jaccard similarity of the two rules' subject words required to auto-supersede on a shared target term.
_RULE_SUPERSEDE_MIN_SUBJECT_OVERLAP = 0.3


def _rule_subject_tokens(text: str) -> set[str]:
    """ASCII-folded content words (>= 3 chars) of a rule, minus polarity/function words."""
    folded = _ascii_fold_text(text)
    return {
        w
        for w in re.findall(r"[a-z0-9]+", folded)
        if len(w) >= 3 and w not in _RULE_SUBJECT_STOPWORDS and not w.isdigit()
    }


def _ascii_fold_text(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text or "").translate(_TR_ASCII_MAP)).encode(
        "ascii", "ignore"
    ).decode("ascii").lower()


def _rule_subject_overlap(new_card: MemoryCard, old_card: MemoryCard) -> float:
    """Prefix-tolerant Jaccard similarity of the two rules' subject words (Turkish inflection aware)."""
    a = _rule_subject_tokens(_card_raw_rule_text(new_card))
    b = _rule_subject_tokens(_card_raw_rule_text(old_card))
    if not a or not b:
        return 0.0
    shared = 0
    for t in a:
        if t in b or (len(t) >= 5 and any(len(u) >= 5 and (u.startswith(t[:5]) and t.startswith(u[:5])) for u in b)):
            shared += 1
    union = len(a) + len(b) - shared
    return shared / float(union) if union else 0.0


# Re-gate N2: the cache file is versioned by algorithm + dimension, so a future change to the hash
# embedder (or another dim) can never read stale vectors; bump the suffix when the algorithm changes.
EMBED_CACHE_ALGO_VERSION = "v1"
EMBED_CACHE_MODEL_TAG = f"hash-ngram-128-{EMBED_CACHE_ALGO_VERSION}"
_EMBED_CACHE_MAX_ROWS = 50_000


def _embed_cache_dir(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / "session-state" / "embed-cache"


def _attach_embedding_cache(pipeline: Any, workspace_dir: Path) -> None:
    """Perf: reuse deterministic hash embeddings across hook calls (gitignored session-state/embed-cache).

    The hash embedder is a pure function of the text, so cached vectors are bit-identical; ~0.5s of a
    600-card UserPromptSubmit was spent re-embedding unchanged cards on every prompt.
    """
    try:
        from exomind.embeddings.bge_m3 import EmbeddingCache, HashEmbeddingProvider

        emb = getattr(pipeline, "embedder", None)
        if isinstance(emb, HashEmbeddingProvider) and getattr(emb, "_cache", None) is None:
            tag = f"hash-ngram-{int(emb.dimension)}-{EMBED_CACHE_ALGO_VERSION}"
            emb._cache = EmbeddingCache(_embed_cache_dir(workspace_dir), db_filename=f"{tag}.db")
    except Exception:
        pass


def prune_embedding_cache(ws: "ExoMindWorkspace") -> dict[str, int]:
    """Drop cached vectors whose text is no longer an active card (bounded; called by sync/compact)."""
    import sqlite3
    from contextlib import closing

    from exomind.embeddings.bge_m3 import text_sha256
    from exomind.storage.markdown_cards import card_from_dict

    db = _embed_cache_dir(ws.workspace_dir) / f"{EMBED_CACHE_MODEL_TAG}.db"
    if not db.is_file():
        return {"kept": 0, "removed": 0}
    keep: set[str] = set()
    try:
        with closing(sqlite3.connect(f"file:{ws.sqlite_path.as_posix()}?mode=ro", uri=True)) as src:
            for (cj,) in src.execute("SELECT card_json FROM cards WHERE dialogue_id = ?", (ws.dialogue_id,)):
                try:
                    card = card_from_dict(json.loads(cj))
                except Exception:
                    continue
                if _is_card_active(card):
                    keep.add(text_sha256("hash-ngram-128", card.text))
    except Exception:
        return {"kept": 0, "removed": 0}
    with closing(sqlite3.connect(str(db), timeout=30.0)) as conn:
        rows = [r[0] for r in conn.execute("SELECT cache_key FROM embedding_cache")]
        stale = [k for k in rows if k not in keep]
        for i in range(0, len(stale), 500):
            chunk = stale[i : i + 500]
            conn.execute(f"DELETE FROM embedding_cache WHERE cache_key IN ({','.join('?' for _ in chunk)})", chunk)
        conn.commit()
        kept = len(rows) - len(stale)
        if kept > _EMBED_CACHE_MAX_ROWS:  # hard bound: start over rather than grow without limit
            conn.execute("DELETE FROM embedding_cache")
            conn.commit()
            return {"kept": 0, "removed": len(rows)}
    return {"kept": kept, "removed": len(stale)}


class _SharedConnection:
    """Proxy for one sqlite3 connection whose ``close``/``commit`` are deferred to the bulk session."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __enter__(self) -> "_SharedConnection":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def close(self) -> None:
        return None

    def commit(self) -> None:
        return None


class _bulk_store_session:
    """Context manager: route a store's per-call connections through one connection + one commit."""

    def __init__(self, store: Any, *, durable: bool = False) -> None:
        self._store = store
        self._durable = durable  # True for the user's own index: normal fsync and an exclusive transaction
        self._conn: Any = None

    def __enter__(self) -> None:
        try:
            self._conn = self._store._connect()
            self._conn.execute("BEGIN IMMEDIATE;" if self._durable else "PRAGMA synchronous=OFF;")
        except Exception:
            self._conn = None
            return None
        shared = _SharedConnection(self._conn)
        self._store._connect = lambda: shared  # instance attribute shadows the method
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._conn is None:
            return None
        try:
            del self._store._connect
        except AttributeError:
            pass
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._conn.close()
        return None


def _decision_change_level(new_card: MemoryCard, old_card: MemoryCard) -> str | None:
    """Turkish decision change between two cards; ``"strong"`` only when their speaker and scope allow replacing."""
    level = decision_change(
        _card_plain_text(new_card), _card_plain_text(old_card), imperative=new_card.tier == MemoryTier.RULE
    )
    return "weak" if level == "strong" and not _may_replace(new_card, old_card) else level


def _may_replace(new_card: MemoryCard, old_card: MemoryCard) -> bool:
    """Whether the speaker, path scope, lifetime and tier of ``new_card`` allow it to replace ``old_card`` at all."""
    speaker = _ascii_fold_text(new_card.metadata.get("speaker", "user")).strip()
    same_paths = parse_path_globs(new_card.metadata.get("paths")) == parse_path_globs(old_card.metadata.get("paths"))
    # An assistant's remark never replaces the user's decision, a path-scoped or expiring note never a general one,
    # and a plain memory never a pinned rule.
    return not (
        speaker in _NON_USER_SPEAKERS
        or not same_paths
        or (new_card.metadata.get("expires_at") and not old_card.metadata.get("expires_at"))
        or (old_card.tier == MemoryTier.RULE and new_card.tier != MemoryTier.RULE)
    )


def _rules_conflict_strength(new_card: MemoryCard, old_card: MemoryCard) -> str | None:
    """Classify a rule pair: ``"strong"`` (same subject, contradictory -> auto-supersede), ``"weak"``
    (possibly contradictory, but about a different or narrower subject -> report only) or ``None``.

    v0.7.3: a single shared target term ("gemini") is no longer enough to deactivate an unrelated rule.
    v1.0.5: neither is a shared domain (database, language, format, ...); the scopes of both rules must match.
    """
    if new_card.card_id == old_card.card_id:
        return None
    if new_card.tier != MemoryTier.RULE or old_card.tier != MemoryTier.RULE:
        return None
    np_prop = new_card.rule_prop
    op_prop = old_card.rule_prop
    if np_prop is None or op_prop is None or not op_prop.active:
        return None

    # Turkish negates inside the verb ("X ile alma"), which term extraction cannot see
    change = _decision_change_level(new_card, old_card)
    if change == "strong":
        return "strong"

    new_forb = {t.lower() for t in np_prop.forbidden_terms}
    old_forb = {t.lower() for t in op_prop.forbidden_terms}
    # Cards stored before v1.0.5 can list the target of "Never use X." as mandatory too
    new_mand = {t.lower() for t in np_prop.mandatory_terms} - new_forb
    old_mand = {t.lower() for t in op_prop.mandatory_terms} - old_forb
    new_key = np_prop.entity_key.strip().lower()
    old_key = op_prop.entity_key.strip().lower()

    inverted = (new_forb & old_mand) | (new_mand & old_forb)
    # 1. Explicit polarity inversion on shared target terms (old mandates postgresql, new forbids postgresql)
    if inverted:
        # A target of the old rule that the new one does not mention would be lost with it
        replaces = not old_mand - new_forb - new_mand
        # Words extracted as a target of the old rule only may be its scope ("backend"), so they stay in it
        new_scope = rule_scope(np_prop.raw_text, inverted | new_mand)
        old_scope = rule_scope(op_prop.raw_text, inverted | new_mand)
        same_subject = (
            replaces
            and scope_covers(new_scope, old_scope)
            and _rule_subject_overlap(new_card, old_card) >= _RULE_SUPERSEDE_MIN_SUBJECT_OVERLAP
        )
    # 2. Another pick from the same alternatives (PostgreSQL -> SQLite); only one can apply to one scope
    elif is_other_choice(new_mand, old_mand):
        new_scope = rule_scope(np_prop.raw_text, ())
        old_scope = rule_scope(op_prop.raw_text, ())
        same_subject = scope_covers(new_scope, old_scope) and scope_covers(old_scope, new_scope)
    # 3. Opposite polarity about one named target, but no term says which way: report only. A shared domain such as
    # "database" is not enough ("never use MongoDB" and "always use PostgreSQL" agree with each other)
    elif np_prop.polarity != op_prop.polarity and new_key == old_key and new_key in (new_mand | new_forb):
        return "weak"
    else:
        return change
    return "strong" if same_subject and _may_replace(new_card, old_card) else "weak"


def _rules_conflict(new_card: MemoryCard, old_card: MemoryCard) -> bool:
    """Return True if ``new_card`` directly contradicts ``old_card`` on the same subject (auto-supersede)."""
    return _rules_conflict_strength(new_card, old_card) == "strong"


def card_signature_hash(card: MemoryCard) -> str:
    """Content hash of a card excluding local-only recall telemetry (same fields as doctor's signature)."""
    import hashlib

    from exomind.storage.markdown_cards import card_to_dict

    data = card_to_dict(card)
    data.pop("last_access_ts_hours", None)
    data.pop("retrieval_count", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _machine_tag() -> str:
    """Short, non-identifying per-machine tag (hash of hostname + home dir)."""
    import hashlib
    import platform

    seed = f"{platform.node()}|{Path.home()}"
    return hashlib.sha256(seed.encode("utf-8", "replace")).hexdigest()[:4]


def _workspace_path(relative: str) -> property:
    def get(workspace: ExoMindWorkspace) -> Path:
        path = workspace.workspace_dir / relative
        if resolve_workspace_path(path, workspace.project_root) is None:
            raise ValueError(f"Refusing workspace path outside the project or .exomind: {path}")
        return path

    return property(get)


class ExoMindWorkspace:
    """Project-scoped `.exomind/<project_slug>/` workspace with full companion layer + SQLite/FTS5 + Markdown cards."""

    profile_path = _workspace_path("profile.yaml")
    core_path = _workspace_path("Core.md")
    rules_path = _workspace_path("Rules.md")
    goals_path = _workspace_path("Goals.md")
    last_session_path = _workspace_path("Last-Session.md")
    threads_path = _workspace_path("Threads.md")
    journal_path = _workspace_path("Journal.md")
    dashboard_path = _workspace_path("Dashboard.md")
    knowledge_dir = _workspace_path("knowledge")
    knowledge_index_path = _workspace_path("knowledge/index.md")
    knowledge_concepts_dir = _workspace_path("knowledge/concepts")
    cards_dir = _workspace_path("cards")
    sqlite_path = _workspace_path("memory.sqlite")

    def __init__(
        self,
        workspace_dir: Path,
        profile: ExoMindProfile,
        *,
        connect_db: bool = True,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.project_root = self.workspace_dir.parent.parent
        self.profile = profile
        self.daily_dir = self.workspace_dir / "daily"
        self.receipts_dir = self.workspace_dir / "receipts"
        self.archive_dir = self.workspace_dir / "archive"

        self._sqlite_store: SQLiteFTSStore | None = (
            SQLiteFTSStore(self.sqlite_path) if connect_db else None
        )
        self.markdown_store = MarkdownCardStore(
            self.cards_dir, guard_card_ids=True, project_root=self.project_root,
        )
        self._last_vault_sync_mono: float | None = None

    @property
    def sqlite_store(self) -> SQLiteFTSStore:
        if self._sqlite_store is None:
            self._sqlite_store = SQLiteFTSStore(self.sqlite_path)
        return self._sqlite_store

    @property
    def dialogue_id(self) -> str:
        return self.profile.project_slug

    def _elapsed_hours(self, now_dt: datetime | None = None) -> float:
        now_utc = now_dt if now_dt is not None else datetime.now(timezone.utc)
        created_dt = datetime.strptime(self.profile.created_at_utc, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        return max(0.0, (now_utc - created_dt).total_seconds() / 3600.0)

    def _next_turn_index_and_ts(self, now_dt: datetime | None = None) -> tuple[int, float]:
        existing = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
        )
        if not existing:
            return 0, 0.0
        max_idx = max(int(c.metadata.get("turn_index", 0)) for c in existing)
        max_ts = max(float(c.created_ts_hours) for c in existing)
        elapsed_h = self._elapsed_hours(now_dt)
        next_ts = max(elapsed_h, max_ts + 0.01)
        return max_idx + 1, next_ts

    def _new_card_id(self, turn_id: str) -> str:
        """Collision-resistant card id ``card_<turn_id>_<machine4><rand4>``.

        Two machines syncing one vault compute the same next turn index, so the legacy ``card_<turn_id>``
        shape collided and git silently overwrote one card with the other. The suffix keeps the id
        filesystem-safe and ``turn_id`` parseable (``source_turn_ids`` and ``metadata.turn_index`` are what
        every version reads); existing legacy ids stay valid.
        """
        for _ in range(8):
            cand = f"card_{turn_id}_{_machine_tag()}{secrets.token_hex(2)}"
            if self.sqlite_store.get_card(cand) is None and self.markdown_store.load_card(self.dialogue_id, cand) is None:
                return cand
        raise RuntimeError("Could not allocate a unique card id.")  # pragma: no cover

    def _save_profile(self) -> None:
        write_text_atomic(self.profile_path, yaml.safe_dump(profile_to_mapping(self.profile), allow_unicode=True, sort_keys=False))

    @vault_locked
    def sync_rules_files(self) -> None:
        """Synchronize ``Rules.md`` and ``profile.yaml`` from authoritative SQLite rule states."""
        all_cards = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
            tiers=[MemoryTier.RULE],
        )
        active_texts: list[str] = []
        rule_meta: dict[str, str] = {}
        superseded: list[tuple[str, str]] = []
        for c in all_cards:
            raw_txt = _card_raw_rule_text(c)
            if not raw_txt:
                continue
            if _is_card_active(c):
                if raw_txt not in active_texts:
                    active_texts.append(raw_txt)
                    meta_line = render_rule_meta_comment(
                        expires_at=c.metadata.get("expires_at") or None,
                        paths=parse_path_globs(c.metadata.get("paths")),
                    )
                    if meta_line:
                        rule_meta[raw_txt] = meta_line
            else:
                sup_by = (
                    c.rule_prop.superseded_by
                    if (c.rule_prop is not None and c.rule_prop.superseded_by)
                    else str(c.metadata.get("archived_reason", "inactive"))
                )
                superseded.append((raw_txt, sup_by))

        self.profile.rules = active_texts
        write_text_atomic(self.rules_path, _render_rules_md(self.profile, superseded_entries=superseded, rule_meta=rule_meta))
        self._save_profile()
        self._record_rules_snapshot(all_cards)

    def _record_rules_snapshot(self, rule_cards: Sequence[MemoryCard]) -> None:
        """Remember what this machine last wrote to Rules.md (bullets + rule card identities) for 3-way sync."""
        bullets: list[str] = []
        cards: dict[str, str] = {}
        for c in rule_cards:
            if not _is_card_active(c):
                continue
            text = normalize_rule_text(_card_raw_rule_text(c))
            if text and text not in bullets:
                bullets.append(text)
            cards[c.card_id] = card_signature_hash(c)
        try:
            self.sqlite_store.set_meta(
                {f"rules_view_snapshot:{self.dialogue_id}": json.dumps({"bullets": bullets, "cards": cards})}
            )
        except Exception:
            pass

    def read_rules_snapshot(self) -> dict[str, Any] | None:
        raw = self.sqlite_store.get_meta(f"rules_view_snapshot:{self.dialogue_id}")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def find_conflicting_rules(self, candidate: MemoryCard) -> list[MemoryCard]:
        """Return active ``RULE`` cards in SQLite that directly conflict with ``candidate`` (same subject)."""
        return self.classify_rule_conflicts(candidate)[0]

    def classify_rule_conflicts(self, candidate: MemoryCard) -> tuple[list[MemoryCard], list[MemoryCard]]:
        """Return ``(strong, weak)`` conflicting active rules; only ``strong`` ones are auto-superseded."""
        if candidate.tier != MemoryTier.RULE or candidate.rule_prop is None:
            return [], []
        strong: list[MemoryCard] = []
        weak: list[MemoryCard] = []
        for old in self._active_rule_cards():
            level = _rules_conflict_strength(candidate, old)
            if level == "strong":
                strong.append(old)
            elif level == "weak":
                weak.append(old)
        return strong, weak

    def classify_decision_changes(self, candidate: MemoryCard) -> tuple[list[MemoryCard], list[MemoryCard]]:
        """Return ``(replaced, possible)`` active cards whose Turkish decision ``candidate`` changes.

        Rule against rule is left to :meth:`classify_rule_conflicts`.
        """
        if not read_decision(_card_plain_text(candidate)).changes_something:
            return [], []
        replaced: list[MemoryCard] = []
        possible: list[MemoryCard] = []
        for old in self.list_cards():
            if old.card_id == candidate.card_id or (old.tier == candidate.tier == MemoryTier.RULE):
                continue
            level = _decision_change_level(candidate, old)
            if level == "strong":
                replaced.append(old)
            elif level == "weak":
                possible.append(old)
        return replaced, possible

    def _active_rule_cards(self) -> list[MemoryCard]:
        return [
            c
            for c in self.sqlite_store.get_causal_cards(
                dialogue_id=self.dialogue_id,
                query_ts_hours=1e12,
                query_turn_index=10**9,
                tiers=[MemoryTier.RULE],
                active_rules_only=True,
            )
            if _is_card_active(c)
        ]

    @vault_locked
    def remember(
        self,
        text: str,
        *,
        speaker: str = "user",
        force_rule: bool = False,
        force_semantic: bool = False,
        session_id: int = 1,
        auto_supersede: bool = True,
        source: str | None = None,
        now_dt: datetime | None = None,
        expires_at: str | None = None,
        paths: Sequence[str] | str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> MemoryCard:
        """Classify and persist a memory entry (or explicit invariant rule) into SQLite + Markdown.

        ``<private>…</private>`` spans are replaced with ``[private]`` before anything is persisted.
        Auto-classified rules that look like project status (rule-shape lint) are demoted to SEMANTIC
        (``importance_reason=rule_shape_demoted``); explicit ``force_rule`` keeps the RULE tier but records
        ``metadata.rule_shape_warning``. ``expires_at`` (UTC ISO) and ``paths`` (globs) are stored in metadata.
        """
        if is_only_private(text or "") and (text or "").strip():
            raise ValueError("Nothing to remember: the text is entirely inside <private> tags.")
        cleaned = strip_private(text or "").strip()
        if not cleaned:
            raise ValueError("Cannot remember empty text.")
        path_globs = validate_path_globs(parse_path_globs(paths))

        turn_index, ts_hours = self._next_turn_index_and_ts(now_dt=now_dt)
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
        elif force_semantic:
            entities, roots = extract_entities_and_roots(cleaned, language=lang, use_nlp_models=False)
            rule_prop = None
            tier = MemoryTier.SEMANTIC
            omega = OMEGA_SEMANTIC
            reason = "explicit_semantic_memory"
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
            if tier == MemoryTier.RULE and not lint_rule_text(cleaned).ok:
                # Long project-status text is knowledge, not a behavioural invariant
                tier = MemoryTier.SEMANTIC
                omega = OMEGA_SEMANTIC
                rule_prop = None
                reason = "rule_shape_demoted"

        lint_warning: list[str] = []
        if force_rule:
            lint_res = lint_rule_text(cleaned)
            if not lint_res.ok:
                lint_warning = list(lint_res.reasons)

        # Rules are single-line in Rules.md: store them whitespace-normalized so the Markdown view,
        # SQLite and cross-machine reconcile always compare identical text.
        if tier == MemoryTier.RULE and normalize_rule_text(cleaned) != cleaned:
            cleaned = normalize_rule_text(cleaned)
            rule_prop = build_rule_proposition(
                text=cleaned,
                language=lang,
                entities=entities,
                concept_roots=roots,
                created_ts_hours=ts_hours,
                source_turn_id=turn_id,
            )

        # Exact duplicate active RULE idempotency: touch existing card instead of inserting a duplicate row
        if tier == MemoryTier.RULE:
            norm_rule = re.sub(r"\s+", " ", cleaned.strip()).lower()
            existing_rules = [
                c
                for c in self.sqlite_store.get_causal_cards(
                    dialogue_id=self.dialogue_id,
                    query_ts_hours=1e12,
                    query_turn_index=10**9,
                    tiers=[MemoryTier.RULE],
                    active_rules_only=True,
                )
                if _is_card_active(c)
            ]
            for existing_card in existing_rules:
                existing_norm = re.sub(r"\s+", " ", _card_raw_rule_text(existing_card).strip()).lower()
                if existing_norm == norm_rule:
                    existing_card.last_access_ts_hours = ts_hours
                    source_changed = False
                    if isinstance(source, str) and source.strip():
                        clean_src = source.strip()
                        if existing_card.metadata.get("source") != clean_src:
                            existing_card.metadata["source"] = clean_src
                            source_changed = True
                    if expires_at and existing_card.metadata.get("expires_at") != expires_at:
                        existing_card.metadata["expires_at"] = expires_at
                        source_changed = True
                    elif not expires_at and existing_card.metadata.get("expires_at"):
                        # Explicit re-add without an expiry makes the rule permanent again
                        existing_card.metadata.pop("expires_at", None)
                        existing_card.metadata["expiry_cleared_at"] = datetime.now(timezone.utc).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        )
                        source_changed = True
                    if path_globs and existing_card.metadata.get("paths") != path_globs:
                        existing_card.metadata["paths"] = path_globs
                        source_changed = True
                    self.sqlite_store.upsert_card(existing_card)
                    if source_changed:
                        self.markdown_store.save_card(existing_card)
                    self.sync_rules_files()
                    return existing_card

        formatted = f"{speaker}: {cleaned}"
        card = MemoryCard(
            card_id=self._new_card_id(turn_id),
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
        if isinstance(source, str) and source.strip():
            card.metadata["source"] = source.strip()
        if expires_at:
            card.metadata["expires_at"] = expires_at
        if path_globs:
            card.metadata["paths"] = path_globs
        if lint_warning:
            card.metadata["rule_shape_warning"] = lint_warning
        if extra_metadata:
            card.metadata.update(extra_metadata)

        # Write-time conflict detection & automatic supersession to prevent split-brain
        superseded_ids: list[str] = []
        superseded_texts: list[str] = []
        conflicts: list[MemoryCard] = []
        possible: list[MemoryCard] = []
        if tier == MemoryTier.RULE and rule_prop is not None:
            conflicts, possible = self.classify_rule_conflicts(card)
        if not card.metadata.get("retiered_from"):  # moving an old card to another tier is not a new decision
            changed, maybe_changed = self.classify_decision_changes(card)
            conflicts, possible = conflicts + changed, possible + maybe_changed
        if conflicts or possible:
            if possible:
                # Weak overlap (e.g. one shared target term, different subject): never deactivate, only report
                card.metadata["possible_conflict_card_ids"] = [c.card_id for c in possible]
                card.metadata["possible_conflict_texts"] = [_card_plain_text(c) for c in possible]
            if conflicts and auto_supersede:
                for old in conflicts:
                    new_ref = rule_prop.rule_id if rule_prop is not None else card.card_id
                    if old.rule_prop is not None:
                        old.rule_prop.active = False
                        old.rule_prop.superseded_by = new_ref
                    else:
                        old.metadata["archived"] = True
                        old.metadata["archived_reason"] = f"superseded_by:{new_ref}"
                    self.sqlite_store.upsert_card(old)
                    self.markdown_store.save_card(old)
                    superseded_ids.append(old.card_id)
                    superseded_texts.append(_card_plain_text(old))
            elif conflicts:
                card.metadata["conflict_warning_card_ids"] = [c.card_id for c in conflicts]

        if superseded_ids:
            card.metadata["superseded_card_ids"] = superseded_ids
            card.metadata["superseded_texts"] = superseded_texts

        self.sqlite_store.upsert_card(card, turn_index=turn_index)
        self.markdown_store.save_card(card)

        if tier == MemoryTier.RULE:
            self.sync_rules_files()
        return card

    def list_cards(
        self,
        *,
        tier: str | None = None,
        include_inactive: bool = False,
    ) -> list[MemoryCard]:
        """List stored memory cards in the workspace, optionally filtered by tier."""
        tiers = [MemoryTier(tier.lower())] if tier else None
        cards = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
            tiers=tiers,
        )
        if include_inactive:
            return cards
        return [c for c in cards if _is_card_active(c)]

    def inspect_card(self, identifier: str, *, now_dt: datetime | None = None) -> dict[str, Any] | None:
        """Inspect full metadata, rule proposition, and live Ebbinghaus retention for a card or rule ID."""
        card = self.sqlite_store.get_card_by_id_or_rule_id(identifier)
        if card is None or card.dialogue_id != self.dialogue_id:
            return None
        current_ts = max(self._elapsed_hours(now_dt), card.created_ts_hours)
        retention = compute_card_retention(
            card,
            current_ts_hours=current_ts,
            clamp_negative_delta=True,
        )
        rule_info: dict[str, Any] | None = None
        if card.rule_prop is not None:
            rp = card.rule_prop
            rule_info = {
                "rule_id": rp.rule_id,
                "entity_key": rp.entity_key,
                "polarity": rp.polarity,
                "mandatory_terms": list(rp.mandatory_terms),
                "forbidden_terms": list(rp.forbidden_terms),
                "active": rp.active,
                "superseded_by": rp.superseded_by,
                "raw_text": rp.raw_text,
            }
        return {
            "card_id": card.card_id,
            "tier": card.tier.value,
            "active": _is_card_active(card),
            "archived": bool(card.metadata.get("archived", False)),
            "omega": card.omega,
            "token_count": card.token_count,
            "retrieval_count": card.retrieval_count,
            "created_ts_hours": round(card.created_ts_hours, 4),
            "last_access_ts_hours": round(card.last_access_ts_hours, 4),
            "current_retention": round(retention, 4),
            "entities": list(card.entities),
            "concept_roots": list(card.concept_roots),
            "text": card.text,
            "rule": rule_info,
            "metadata": dict(card.metadata),
        }

    @vault_locked
    def supersede_card(
        self,
        identifier: str,
        new_text: str,
        *,
        speaker: str = "user",
        now_dt: datetime | None = None,
    ) -> dict[str, Any]:
        """Explicitly supersede an existing rule or memory card while preserving its memory tier."""
        cleaned = new_text.strip()
        if not cleaned:
            raise ValueError("Replacement text for supersede cannot be empty.")
        old_card = self.sqlite_store.get_card_by_id_or_rule_id(identifier)
        if old_card is None or old_card.dialogue_id != self.dialogue_id:
            raise ValueError(f"Card or rule not found: {identifier}")

        is_rule = old_card.tier == MemoryTier.RULE
        is_semantic = old_card.tier == MemoryTier.SEMANTIC
        new_card = self.remember(
            cleaned,
            speaker=speaker,
            force_rule=is_rule,
            force_semantic=is_semantic,
            auto_supersede=True,
            now_dt=now_dt,
        )
        new_ref = new_card.rule_prop.rule_id if new_card.rule_prop else new_card.card_id

        # Reload old card in case remember() already deactivated it via conflict detection
        refreshed_old = self.sqlite_store.get_card(old_card.card_id) or old_card
        if refreshed_old.card_id != new_card.card_id:
            if refreshed_old.rule_prop is not None:
                refreshed_old.rule_prop.active = False
                refreshed_old.rule_prop.superseded_by = new_ref
            else:
                refreshed_old.metadata["archived"] = True
                refreshed_old.metadata["archived_reason"] = f"superseded_by:{new_ref}"
            self.sqlite_store.upsert_card(refreshed_old)
            self.markdown_store.save_card(refreshed_old)
        if old_card.tier == MemoryTier.RULE or new_card.tier == MemoryTier.RULE:
            self.sync_rules_files()

        return {
            "superseded_card_id": refreshed_old.card_id,
            "superseded_text": _card_raw_rule_text(refreshed_old),
            "new_card_id": new_card.card_id,
            "new_rule_id": new_ref,
            "new_text": cleaned,
            "tier": new_card.tier.value,
        }

    @vault_locked
    def forget_card(
        self,
        identifier: str,
        *,
        reason: str = "forgotten",
        now_dt: datetime | None = None,
    ) -> dict[str, Any]:
        """Soft-archive a memory card or rule (never silent data loss) and sync Rules.md."""
        card = self.sqlite_store.get_card_by_id_or_rule_id(identifier)
        if card is None or card.dialogue_id != self.dialogue_id:
            raise ValueError(f"Card or rule not found: {identifier}")

        card.metadata["archived"] = True
        card.metadata["archived_reason"] = reason
        if card.rule_prop is not None:
            card.rule_prop.active = False
            card.rule_prop.superseded_by = reason
        self.sqlite_store.upsert_card(card)
        self.markdown_store.save_card(card)

        # Write non-destructive audit trail entry to archive/forgotten.md
        dt = now_dt if now_dt is not None else datetime.now(timezone.utc)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        forgot_path = self.archive_dir / "forgotten.md"
        if not forgot_path.exists():
            forgot_path.write_text("# Forgotten / Archived Memory Cards\n\n", encoding="utf-8")
        with forgot_path.open("a", encoding="utf-8") as fh:
            fh.write(
                f"- **{dt.strftime('%Y-%m-%d %H:%M')} UTC** | `{card.card_id}` (`{card.tier.value}`, reason={reason}): "
                f"{card.text}\n"
            )

        if card.tier == MemoryTier.RULE:
            self.sync_rules_files()

        return {
            "card_id": card.card_id,
            "tier": card.tier.value,
            "archived": True,
            "reason": reason,
            "archive_path": str(forgot_path),
            "text": card.text,
        }

    def lint_rules(self, *, now_dt: datetime | None = None) -> list[dict[str, Any]]:
        """Return active rules failing the rule-shape lint, each with a ready ``exomind demote <id>`` command."""
        flagged: list[dict[str, Any]] = []
        for c in self.list_cards(tier="rule"):
            raw = _card_raw_rule_text(c)
            res = lint_rule_text(raw)
            if res.ok:
                continue
            flagged.append(
                {
                    "card_id": c.card_id,
                    "rule_id": c.rule_prop.rule_id if c.rule_prop else None,
                    "tokens": res.tokens,
                    "sentences": res.sentences,
                    "reasons": list(res.reasons),
                    "expired": is_card_expired(c, now_dt=now_dt),
                    "text": raw,
                    "command": f"exomind demote {c.card_id}",
                }
            )
        flagged.sort(key=lambda d: -int(d["tokens"]))
        return flagged

    @vault_locked
    def retier_card(
        self,
        identifier: str,
        tier: str,
        *,
        now_dt: datetime | None = None,
    ) -> dict[str, Any]:
        """Move a card between RULE and SEMANTIC tiers without data loss.

        A new card with the same text/source/expiry/paths is created in the target tier first; only then is
        the old card soft-archived (``archived_reason=retiered_to:<tier>``, audit line in
        ``archive/forgotten.md``), and Rules.md/profile.yaml are re-synced so Rules.md <-> SQLite parity holds.
        Promoting to ``rule`` applies normal write-time supersession; superseded ids are returned.
        """
        target_raw = (tier or "").strip().lower()
        if target_raw not in ("rule", "semantic"):
            raise ValueError(f"Unsupported target tier '{tier}' (use 'rule' or 'semantic').")
        target = MemoryTier(target_raw)
        old = self.sqlite_store.get_card_by_id_or_rule_id(identifier)
        if old is None or old.dialogue_id != self.dialogue_id:
            raise ValueError(f"Card or rule not found: {identifier}")
        if not _is_card_active(old):
            raise ValueError(f"Card {old.card_id} is inactive (superseded or archived); nothing to retier.")
        if old.tier == target:
            raise ValueError(f"Card {old.card_id} is already in tier '{target.value}'.")

        text = _card_plain_text(old)
        if not strip_private(text).strip() or is_only_private(text):
            raise ValueError(f"Card {old.card_id} has no retierable text; nothing changed.")
        speaker = str(old.metadata.get("speaker", "user")) or "user"
        source = old.metadata.get("source")
        reason = f"retiered_to:{target.value}"
        # Create the replacement FIRST so a failure never leaves the old card archived without a successor
        new_card = self.remember(
            text,
            speaker=speaker,
            force_rule=target == MemoryTier.RULE,
            force_semantic=target == MemoryTier.SEMANTIC,
            source=str(source) if isinstance(source, str) and source.strip() else None,
            now_dt=now_dt,
            expires_at=old.metadata.get("expires_at") or None,
            paths=old.metadata.get("paths") or None,
            extra_metadata={"retiered_from": old.card_id, "importance_reason": f"retiered_from:{old.tier.value}"},
        )
        try:
            self.forget_card(old.card_id, reason=reason, now_dt=now_dt)
        except Exception:
            if new_card.card_id != old.card_id:
                self.forget_card(new_card.card_id, reason="retier_rollback", now_dt=now_dt)
            raise
        self.sync_rules_files()
        return {
            "old_card_id": old.card_id,
            "old_tier": old.tier.value,
            "new_card_id": new_card.card_id,
            "new_tier": new_card.tier.value,
            "rule_id": new_card.rule_prop.rule_id if new_card.rule_prop else None,
            "archived_reason": reason,
            "text": text,
            # Promoting to RULE runs write-time conflict detection: conflicting rules are superseded
            "superseded_card_ids": list(new_card.metadata.get("superseded_card_ids", [])),
            "warnings": list(new_card.metadata.get("rule_shape_warning", [])),
        }

    def recall(
        self,
        query_text: str,
        *,
        arm_id: ArmId = "arm5",
        budget_total: int = 1000,
        max_rule_tokens: int | None = None,
        now_dt: datetime | None = None,
        use_jev: bool | None = None,
        show_expired: bool = False,
    ) -> GateDecision:
        """Run hybrid FTS5 + semantic + wall-clock Ebbinghaus + causal PPR MCDM gating over active memories.

        Product rule lane: pinned rules sit in a SEPARATE lane on top of ``budget_total`` so they never
        starve dynamic cards. ``max_rule_tokens=None`` uses ``profile.rule_lane_tokens`` (default
        unlimited); ``0`` disables pinned rules. Expired cards are skipped unless ``show_expired``.
        (Research/benchmark paths call ``pipeline.select_memory`` directly and keep ``B_rule <= 250``.)
        """
        cleaned_query = query_text.strip()
        if not cleaned_query:
            raise ValueError("Recall query cannot be empty.")
        if budget_total < 0:
            raise ValueError(f"budget_total must be >= 0, got {budget_total}")
        if max_rule_tokens is not None and max_rule_tokens < 0:
            raise ValueError(f"max_rule_tokens must be >= 0, got {max_rule_tokens}")
        rule_lane = resolve_rule_lane_tokens(self.profile) if max_rule_tokens is None else int(max_rule_tokens)

        from exomind.vault_index import search_vault_docs

        vault_hits = search_vault_docs(self, cleaned_query, limit=5)

        all_cards = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
        )
        cards = [
            c
            for c in all_cards
            if _is_card_active(c) and (show_expired or not is_card_expired(c, now_dt=now_dt))
        ]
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
                vault_hits=vault_hits,
            )

        ordered = sorted(
            cards,
            key=lambda c: (float(c.created_ts_hours), int(c.metadata.get("turn_index", 0)), c.card_id),
        )
        tidx_list: list[int] = []
        prev_tidx = -1
        for i, c in enumerate(ordered):
            raw_tidx = int(c.metadata.get("turn_index", i))
            eff_tidx = max(raw_tidx, prev_tidx + 1)
            tidx_list.append(eff_tidx)
            prev_tidx = eff_tidx

        max_idx = max(int(c.metadata.get("turn_index", 0)) for c in all_cards)
        query_turn_idx = max(max_idx, tidx_list[-1] if tidx_list else 0) + 1
        max_ts = max(max(float(c.created_ts_hours), float(c.last_access_ts_hours)) for c in all_cards)
        elapsed_h = self._elapsed_hours(now_dt)
        query_ts_hours = max(elapsed_h, max_ts + 0.01)

        query = CausalQuery(
            query_id=f"q_{int(time.time() * 1000)}",
            dialogue_id=self.dialogue_id,
            text=cleaned_query,
            query_ts_hours=query_ts_hours,
            turn_index=query_turn_idx,
            language=self.profile.language,
        )

        # Hybrid FTS5 BM25 lexical signal directly from workspace SQLite FTS5 index
        fts_hits = self.sqlite_store.search_fts(
            dialogue_id=self.dialogue_id,
            query_text=cleaned_query,
            query_ts_hours=query_ts_hours,
            query_turn_index=query_turn_idx,
            limit=50,
        )
        live_ids = {c.card_id for c in cards}
        lexical_scores = {c.card_id: score for c, score in fts_hits if c.card_id in live_ids}

        # Separate product rule lane (arm5): every active rule already passed write-time supersession, so pin
        # them all in priority order (omega desc, newest first) within the configured lane. The research
        # pipeline's per-entity last-write-wins + B_rule <= 250 packing is NOT applied here; the MCDM pipeline
        # below runs with max_rule_tokens=0 so the dynamic budget is exactly ``budget_total``.
        product_pinned: list[MemoryCard] = []
        if arm_id == "arm5" and rule_lane != 0:
            rule_pool = sorted(
                (
                    c
                    for c in cards
                    if c.tier == MemoryTier.RULE and (c.rule_prop is None or c.rule_prop.active)
                ),
                key=lambda c: (
                    -(c.rule_prop.omega if c.rule_prop is not None else c.omega),
                    -(c.rule_prop.created_ts_hours if c.rule_prop is not None else c.created_ts_hours),
                    c.card_id,
                ),
            )
            lane_used = 0
            for c in rule_pool:
                if rule_lane is not None and lane_used + c.token_count > rule_lane:
                    continue
                product_pinned.append(c)
                lane_used += c.token_count

        from exomind.pipeline import create_offline_pipeline

        pipeline = create_offline_pipeline(dim=128, use_nlp_models=False)
        _attach_embedding_cache(pipeline, self.workspace_dir)
        try:
            texts = [c.text for c in ordered]
            seen_turn_ids: set[str] = set()
            # G7 perf: load the throwaway pipeline store in ONE connection/transaction instead of an
            # open/commit/close per card (600 cards: ~2.4s -> ~0.1s). The frozen store API is unchanged.
            with _bulk_store_session(pipeline.sqlite_store):
                for c, tidx in zip(ordered, tidx_list):
                    pipeline.sqlite_store.upsert_card(c, turn_index=tidx)
            for c, tidx in zip(ordered, tidx_list):
                raw_tid = c.source_turn_ids[0] if c.source_turn_ids else c.card_id
                turn_id = c.card_id if raw_tid in seen_turn_ids else raw_tid
                seen_turn_ids.add(turn_id)
                turn = DialogueTurn(
                    turn_id=turn_id,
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

            with _bulk_store_session(pipeline.sqlite_store):
                decision = pipeline.select_memory(
                    query,
                    arm_id=arm_id,
                    budget_total=budget_total,
                    max_rule_tokens=0,
                    reinforce_selected=True,
                    lexical_scores=lexical_scores or None,
                )
            if arm_id == "arm5":
                decision.pinned_rules = product_pinned
                decision.budget_rule_used = sum(c.token_count for c in product_pinned)

            from exomind.jev import filter_cards_with_jev, resolve_jev_config

            jev_enabled, jev_timeout = resolve_jev_config(self.profile, cli_override=use_jev)
            if jev_enabled:
                filtered_cards, jev_report = filter_cards_with_jev(
                    cleaned_query,
                    decision.selected_cards,
                    top_k=len(decision.selected_cards),
                    timeout_s=jev_timeout,
                    project_root=self.project_root,
                )
                decision.selected_cards = filtered_cards
                decision.budget_dyn_used = sum(c.token_count for c in filtered_cards)
                decision.jev_report = jev_report

            # Git-sync-safe telemetry: reinforce ONLY final selected_cards in local SQLite (never dirty cards/*.md)
            with _bulk_store_session(self.sqlite_store, durable=True):
                for sc in decision.selected_cards:
                    # Another agent may have forgotten or replaced the card since it was read: never undo that
                    current = self.sqlite_store.get_card(sc.card_id)
                    if current is not None and _is_card_active(current) and current.text == sc.text:
                        # Only telemetry: a tier promoted here would differ from the card's Markdown file
                        current.last_access_ts_hours = max(current.last_access_ts_hours, sc.last_access_ts_hours)
                        current.retrieval_count = max(current.retrieval_count, sc.retrieval_count)
                        self.sqlite_store.upsert_card(current)
            decision.vault_hits = vault_hits
            return decision
        finally:
            pipeline.close()

    def status(self) -> dict[str, Any]:
        """Return workspace summary including active memory counts by tier, continuity files, and active rules."""
        all_cards = self.sqlite_store.get_causal_cards(
            dialogue_id=self.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
        )
        cards = [c for c in all_cards if _is_card_active(c)]
        tier_counts = {
            "rule": sum(1 for c in cards if c.tier == MemoryTier.RULE),
            "semantic": sum(1 for c in cards if c.tier == MemoryTier.SEMANTIC),
            "episodic": sum(1 for c in cards if c.tier == MemoryTier.EPISODIC),
        }
        from exomind.jev import probe_jev_status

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
            "inactive_cards": len(all_cards) - len(cards),
            "tier_counts": tier_counts,
            "goals_count": len(self.profile.goals),
            "active_rules": [_card_raw_rule_text(c) for c in cards if c.tier == MemoryTier.RULE],
            "jev": probe_jev_status(self.profile, project_root=self.project_root),
            "rule_lane_tokens": resolve_rule_lane_tokens(self.profile),
            "expired_cards": sum(1 for c in cards if is_card_expired(c)),
            "path_scoped_rules": sum(
                1 for c in cards if c.tier == MemoryTier.RULE and parse_path_globs(c.metadata.get("paths"))
            ),
        }


def resolve_workspace_child(exomind_root: Path, slug: object) -> Path | None:
    """Return the workspace path only when the name selects a direct child."""
    if (
        not isinstance(slug, str)
        or slug in ("", ".", "..")
        or any(char in slug for char in ("/", "\\", "\0"))
        or PureWindowsPath(slug).drive
    ):
        return None
    candidate = exomind_root / slug
    try:
        if candidate.resolve().parent == exomind_root.resolve():
            return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def init_exomind_workspace(
    base_dir: Path | str,
    profile: ExoMindProfile,
    *,
    force: bool = False,
) -> ExoMindWorkspace:
    """Create `.exomind/<project_slug>/`, scaffold full companion/continuity layer, optional Obsidian config, and seed M_rule cards.

    Refuses to overwrite an existing workspace unless ``force=True``.
    """
    root = Path(base_dir)
    exomind_root = root / ".exomind"
    ws_dir = resolve_workspace_child(exomind_root, profile.project_slug)
    if ws_dir is None:
        raise ValueError("The project name must identify a direct child of .exomind.")

    existing_markers = (
        ws_dir / "profile.yaml",
        ws_dir / "Last-Session.md",
        ws_dir / "Rules.md",
        ws_dir / "memory.sqlite",
    )
    if any(p.exists() for p in existing_markers) and not force:
        raise FileExistsError(
            f"ExoMind workspace already exists at {ws_dir}. "
            "Pass --force to reinitialize (this overwrites continuity files), "
            "or choose a different --project name."
        )

    if force and ws_dir.exists():
        # Cleanly reset SQLite + cards so forced re-init never leaves stale DB drift
        for db_file in (
            ws_dir / "memory.sqlite",
            ws_dir / "memory.sqlite-wal",
            ws_dir / "memory.sqlite-shm",
        ):
            if db_file.exists():
                db_file.unlink()
        cards_path = ws_dir / "cards"
        if cards_path.exists():
            shutil.rmtree(cards_path, ignore_errors=True)

    for sub in ("cards", "daily", "knowledge/concepts", "receipts", "archive"):
        (ws_dir / sub).mkdir(parents=True, exist_ok=True)

    (ws_dir / "profile.yaml").write_text(
        yaml.safe_dump(profile_to_mapping(profile), allow_unicode=True, sort_keys=False),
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
    _ensure_exomind_gitignore(exomind_root)

    from exomind.updater import init_version_state

    init_version_state(root)

    ws = ExoMindWorkspace(ws_dir, profile)

    initial_rules = [r.strip() for r in profile.rules if r.strip()]
    for rule_text in initial_rules:
        ws.remember(rule_text, speaker="user", force_rule=True)

    return ws


def load_active_workspace(
    base_dir: Path | str,
    project_slug: str | None = None,
    *,
    search_parents: bool = True,
    connect_db: bool = True,
) -> ExoMindWorkspace | None:
    """Load the active `.exomind/<project_slug>/` workspace from `base_dir` (walking parent dirs by default)."""
    resolved_root: Path | None
    if search_parents:
        resolved_root = find_exomind_root(base_dir)
    else:
        cand = Path(base_dir)
        resolved_root = cand if (cand / ".exomind").is_dir() else None

    if resolved_root is None:
        return None
    exomind_root = resolved_root / ".exomind"

    slug = project_slug
    if not slug:
        active_file = resolve_workspace_path(exomind_root / "active.json", resolved_root)
        if active_file is None:
            return None
        try:
            active_data = json.loads(active_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
        if not isinstance(active_data, dict) or not isinstance(active_data.get("active_project"), str):
            return None
        slug = active_data["active_project"]

    ws_dir = resolve_workspace_child(exomind_root, slug)
    if not project_slug and slug != slug.strip() and (ws_dir is None or not (ws_dir / "profile.yaml").exists()):
        ws_dir = resolve_workspace_child(exomind_root, slug.strip())
    if ws_dir is None:
        return None
    profile_path = resolve_workspace_path(ws_dir / "profile.yaml", resolved_root)
    if profile_path is None or not profile_path.is_file():
        return None
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    profile = profile_from_mapping(raw if isinstance(raw, dict) else {})
    return ExoMindWorkspace(ws_dir, profile, connect_db=connect_db)


def _split_items(raw: str) -> list[str]:
    if not raw.strip():
        return []
    parts = re.split(r"[;\n]+", raw)
    return [p.strip() for p in parts if p.strip()]


def _resolve_folder_choice(
    raw_choice: str,
    resolved_base: Path,
    suggested_folder: str,
    documents_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Resolve step [3/7] folder choice into ``(target_dir, created_new_folder)``."""
    cleaned = raw_choice.strip()
    lower = cleaned.lower()
    if not cleaned or lower in {"1", "mevcut", "current", "."}:
        return resolved_base, False
    docs_root = (documents_dir if documents_dir is not None else default_documents_dir()).resolve()
    if lower in {"2", "yeni", "new", "os", "documents", "belgeler"}:
        target = (docs_root / suggested_folder).resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target, True
    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        candidate = (docs_root / candidate).resolve()
    else:
        candidate = candidate.resolve()
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate, candidate != resolved_base


def interactive_onboarding(
    base_dir: Path | str,
    *,
    force: bool = False,
    default_lang: Literal["en", "tr"] = "en",
    default_obsidian: bool = False,
    default_project: str | None = None,
    default_user: str | None = None,
    default_agent: str | None = None,
    documents_dir: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> ExoMindWorkspace:
    """Run the 7-step interactive `exomind init` onboarding wizard (TR or EN) with Documents/<Name>OS folder choice."""
    resolved_base = Path(base_dir).resolve()
    docs_root = (documents_dir if documents_dir is not None else default_documents_dir()).resolve()
    output_fn("=== ExoMind — Local-First Memory Setup / Yerel Bellek Kurulum Sihirbazı ===")
    output_fn(f"Mevcut klasör / Current folder: {resolved_base}")
    lang_raw = input_fn(f"[1/7] Language / Dil (en/tr) [{default_lang}]: ").strip().lower()
    if not lang_raw:
        lang: Literal["en", "tr"] = default_lang
    else:
        lang = "tr" if lang_raw.startswith("tr") else "en"

    if lang == "tr":
        u_def = (default_user or "").strip() or "Kullanıcı"
        a_def = (default_agent or "").strip() or "ExoMind"
        user_name = input_fn(f"[2/7] Adınız [{u_def}]: ").strip() or u_def
        user_context = input_fn(
            "      Kısa bağlamınız (öneri: bölüm/meslek, odak alanı, ne için kullanacağın): "
        ).strip()

        suggested_folder = suggest_os_folder_name(user_name)
        suggested_path = docs_root / suggested_folder
        output_fn("[3/7] Ana kurulum klasörü seçimi (tüm ExoMind hafızası tek bir düzenli yerde birikir):")
        output_fn(f"      1) Mevcut klasörde kur: {resolved_base}")
        output_fn(f"      2) Belgeler (Documents) altında yeni ana klasör aç ({suggested_folder}) [önerilen]: {suggested_path}")
        folder_raw = input_fn("      Seçiminiz [1/2, varsayılan: 1] (veya özel klasör adı/yolu): ")
        target_dir, created_new_folder = _resolve_folder_choice(
            folder_raw, resolved_base, suggested_folder, documents_dir=docs_root
        )

        p_def = (default_project or "").strip() or (target_dir.name if created_new_folder else "Ana Proje")
        agent_name = input_fn(f"[4/7] Ajan adı (öneri: Oryen, Nova, Atlas) [{a_def}]: ").strip() or a_def
        agent_role = input_fn("      Ajan rolü [Bilişsel Düşünme Ortağı]: ").strip() or "Bilişsel Düşünme Ortağı"
        agent_tone = input_fn("      Ton [doğrudan, yüksek sinyal, öz]: ").strip() or "doğrudan, yüksek sinyal, öz"
        project_name = input_fn(f"[5/7] Proje / kasa adı [{p_def}]: ").strip() or p_def
        goals_raw = input_fn(
            "      Ana hedefler (';' ile ayırın — örn. Ders ve projeleri takip et; AI alanında uzmanlaş): "
        ).strip()
        rules_raw = input_fn(
            "[6/7] Başlangıç değişmez kuralları (omega=5.0, ';' ile ayırın — örn. Her zaman Türkçe yanıtla; Gereksiz dolgu yazma): "
        ).strip()
        obs_hint = "[E/h]" if default_obsidian else "[e/H]"
        obs_raw = (
            input_fn(
                "[7/7] Obsidian Vault modu açılsın mı? (Zorunlu DEĞİLDİR, tamamen isteğe bağlıdır — "
                f"yalnızca Graph View ve görsel not gezintisi içindir) {obs_hint}: "
            )
            .strip()
            .lower()
        )
        obsidian = default_obsidian if not obs_raw else obs_raw in ("e", "evet", "y", "yes", "1", "true")
    else:
        u_def = (default_user or "").strip() or "User"
        a_def = (default_agent or "").strip() or "ExoMind"
        user_name = input_fn(f"[2/7] Your name [{u_def}]: ").strip() or u_def
        user_context = input_fn(
            "      Short context (e.g. role/major, focus area, what you want to track): "
        ).strip()

        suggested_folder = suggest_os_folder_name(user_name)
        suggested_path = docs_root / suggested_folder
        output_fn("[3/7] Main workspace folder (keeps all ExoMind memory cleanly in one place):")
        output_fn(f"      1) Use current folder: {resolved_base}")
        output_fn(f"      2) Create new personal folder in Documents ({suggested_folder}) [recommended]: {suggested_path}")
        folder_raw = input_fn("      Choice [1/2, default: 1] (or custom folder name/path): ")
        target_dir, created_new_folder = _resolve_folder_choice(
            folder_raw, resolved_base, suggested_folder, documents_dir=docs_root
        )

        p_def = (default_project or "").strip() or (target_dir.name if created_new_folder else "Main Project")
        agent_name = input_fn(f"[4/7] Agent name (e.g. Oryen, Nova, Atlas) [{a_def}]: ").strip() or a_def
        agent_role = input_fn("      Agent role [Cognitive Thinking Partner]: ").strip() or "Cognitive Thinking Partner"
        agent_tone = input_fn("      Tone [direct, concise, high-signal]: ").strip() or "direct, concise, high-signal"
        project_name = input_fn(f"[5/7] Project / vault name [{p_def}]: ").strip() or p_def
        goals_raw = input_fn(
            "      Primary goals (';'-separated — e.g. Track projects & decisions; Build AI skills): "
        ).strip()
        rules_raw = input_fn(
            "[6/7] Initial invariant rules (omega=5.0, ';'-separated — e.g. Keep answers concise; Always verify before commit): "
        ).strip()
        obs_hint = "[Y/n]" if default_obsidian else "[y/N]"
        obs_raw = (
            input_fn(
                "[7/7] Enable Obsidian Vault mode? (NOT mandatory, completely optional — "
                f"for Graph View and visual note browsing) {obs_hint}: "
            )
            .strip()
            .lower()
        )
        obsidian = default_obsidian if not obs_raw else obs_raw in ("y", "yes", "1", "true")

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
    ws = init_exomind_workspace(target_dir, profile, force=force)
    root_str = str(ws.project_root.resolve())
    ws_str = str(ws.workspace_dir.resolve())
    hook_cmd = f'cd "{root_str}" && exomind hooks install --auto --mcp' if created_new_folder else "exomind hooks install --auto --mcp"
    if lang == "tr":
        output_fn(f"\n[OK] ExoMind çalışma alanı oluşturuldu: {ws_str}")
        output_fn(f"     Ana klasörün (yeni sohbet açacağın yer): {root_str}")
        output_fn(f"     Bellek dosyalarının tutulduğu yer:       {ws_str}")
        output_fn("\nİlk açılış yönergesi:")
        output_fn(f"  1) Ajan kancalarını ve 13 araçlı MCP sunucusunu bağla: `{hook_cmd}`")
        output_fn("  2) Sağlık ve doğruluk kontrolü yap: `exomind doctor` ve `exomind audit`")
        output_fn(
            f"  3) Şimdi ajanında (Codex, Claude Code, Cursor, Antigravity) bu klasörü açıp YENİ BİR SOHBET başlat:\n"
            f"     {root_str}\n"
            "     Tüm ExoMind hafızan bundan sonra düzenli şekilde burada birikecek."
        )
        if obsidian:
            output_fn(f"  4) Obsidian kullanacaksan 'Open folder as vault' ile şu klasörü aç: {ws_str}")
    else:
        output_fn(f"\n[OK] ExoMind workspace initialized at: {ws_str}")
        output_fn(f"     Main folder (open a new chat here): {root_str}")
        output_fn(f"     Where memory files are stored:      {ws_str}")
        output_fn("\nFirst-launch guide:")
        output_fn(f"  1) Wire agent hooks and the 13-tool MCP server: `{hook_cmd}`")
        output_fn("  2) Verify health and workspace truth: `exomind doctor` and `exomind audit`")
        output_fn(
            f"  3) Now open this folder in your agent (Codex, Claude Code, Cursor, Antigravity) and start a NEW CHAT:\n"
            f"     {root_str}\n"
            "     All of your ExoMind memory will accumulate cleanly here going forward."
        )
        if obsidian:
            output_fn(f"  4) For Obsidian, open this folder via 'Open folder as vault': {ws_str}")
    return ws
