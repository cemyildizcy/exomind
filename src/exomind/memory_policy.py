"""Product memory policy helpers (stdlib only): rule-shape lint, rule-lane ceilings, `<private>` stripping,
expiring memories, path-scoped rule globs, and Turkish-aware title normalization.

Nothing in this module is used by the research pipeline (`pipeline.py`, `gating/`, `scripts/`), so the
benchmark/paper invariant ``B_rule <= 250`` (``gating.budget.DEFAULT_MAX_RULE_TOKENS``) is unaffected.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Sequence

from exomind.tokenization import count_tokens

# ---------------------------------------------------------------------------
# Rule lane (product) — single configured source
# ---------------------------------------------------------------------------

#: Default product rule lane in tokens. ``None`` = unlimited (all active rules are injected in full).
DEFAULT_RULE_LANE_TOKENS: int | None = None

#: Hard ceiling (characters) for one hook's TOTAL injected context. Claude Code replaces any hook
#: string over 10,000 characters with a file path + 2,000-char preview, so we stay safely below it.
HOOK_CONTEXT_CHAR_CEILING: int = 9_500

#: Per-harness ceilings (characters). Codex hooks additionally get ``additionalContextLimit: 0`` at
#: install time so its own ~2,500-token default does not clip the rule lane; Codex output is also capped
#: at 10,000 UTF-8 bytes by the CLI, so its char ceiling leaves room for multi-byte Turkish text.
HARNESS_CONTEXT_CHAR_CEILINGS: dict[str, int] = {
    "default": HOOK_CONTEXT_CHAR_CEILING,
    "claude": HOOK_CONTEXT_CHAR_CEILING,
    "codex": 8_000,
    "antigravity": HOOK_CONTEXT_CHAR_CEILING,
    "opencode": HOOK_CONTEXT_CHAR_CEILING,
    "hermes": HOOK_CONTEXT_CHAR_CEILING,
}


def context_char_ceiling(harness: str | None = None) -> int:
    """Return the total hook-output character ceiling for ``harness`` (falls back to the default)."""
    return HARNESS_CONTEXT_CHAR_CEILINGS.get((harness or "default").strip().lower(), HOOK_CONTEXT_CHAR_CEILING)


def resolve_rule_lane_tokens(profile: Any) -> int | None:
    """Return the configured product rule lane (``profile.rule_lane_tokens``); ``None`` means unlimited."""
    raw = getattr(profile, "rule_lane_tokens", DEFAULT_RULE_LANE_TOKENS)
    if raw is None or isinstance(raw, bool):
        return DEFAULT_RULE_LANE_TOKENS
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_RULE_LANE_TOKENS
    return max(0, val)


def describe_rule_lane(lane: int | None) -> str:
    """Human-readable rule lane label (``unlimited`` or ``<=N tok``)."""
    return "unlimited" if lane is None else f"<={lane} tok"


# ---------------------------------------------------------------------------
# Rule-shape lint
# ---------------------------------------------------------------------------

RULE_LINT_MAX_TOKENS: int = 60
#: Turkish text costs ~1.6x more cl100k tokens per word than English, so the length limit scales with it.
RULE_LINT_MAX_TOKENS_TR: int = 100
_TR_LETTERS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
RULE_LINT_MAX_SENTENCES: int = 2

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[^\s])")
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4})\b")
_VERSION_RE = re.compile(r"(?<![A-Za-z0-9])v\d+(?:\.\d+)*\b", re.IGNORECASE)
_STATUS_WORD_RE = re.compile(
    r"(?:\b(?:durum|durumu|status|tamamlandı|tamamlandi|tamamlanmıştır|bitti|completed|"
    r"shipped|merged|in\s+progress|devam\s+ediyor)\b|✅|❌)",
    re.IGNORECASE,
)
_STATUS_CASE_SENSITIVE_RE = re.compile(r"\b(?:PASS(?:ED)?|FAIL(?:ED)?|DONE)\b")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-*•+]|\d+[.)])\s+\S")


@dataclass(frozen=True)
class RuleLintResult:
    """Result of the write-time rule-shape lint."""

    ok: bool
    tokens: int
    sentences: int
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "tokens": self.tokens, "sentences": self.sentences, "reasons": list(self.reasons)}


def _count_sentences(text: str) -> int:
    flat = re.sub(r"\s+", " ", text.strip())
    if not flat:
        return 0
    return len([s for s in _SENTENCE_SPLIT_RE.split(flat) if s.strip()])


def lint_rule_text(text: str) -> RuleLintResult:
    """Flag text that looks like project status/knowledge rather than a durable behavioural rule.

    A rule is flagged when it is longer than ~60 tokens (100 for Turkish text), has more than 2 sentences,
    or carries status markers (dates, versions such as ``v0.7``, ``durum``/``status``, ``tamamlandı``, ``PASS``, bullet lists).
    """
    cleaned = (text or "").strip()
    toks = count_tokens(cleaned) if cleaned else 0
    sentences = _count_sentences(cleaned)
    max_tokens = RULE_LINT_MAX_TOKENS_TR if _TR_LETTERS_RE.search(cleaned) else RULE_LINT_MAX_TOKENS
    reasons: list[str] = []
    if toks > max_tokens:
        reasons.append(f"too_long:{toks}tok>{max_tokens}")
    if sentences > RULE_LINT_MAX_SENTENCES:
        reasons.append(f"too_many_sentences:{sentences}>{RULE_LINT_MAX_SENTENCES}")
    if _DATE_RE.search(cleaned):
        reasons.append("status_marker:date")
    if _VERSION_RE.search(cleaned):
        reasons.append("status_marker:version")
    # PASS/FAIL/DONE only count in caps (avoid "pass the tests" false positives)
    if _STATUS_WORD_RE.search(cleaned) or _STATUS_CASE_SENSITIVE_RE.search(cleaned):
        reasons.append("status_marker:status_word")
    bullet_lines = _BULLET_LINE_RE.findall(cleaned)
    if len(bullet_lines) >= 2 or (bullet_lines and not _BULLET_LINE_RE.match(cleaned)):
        reasons.append("status_marker:bullet_list")
    return RuleLintResult(ok=not reasons, tokens=toks, sentences=sentences, reasons=tuple(dict.fromkeys(reasons)))


# ---------------------------------------------------------------------------
# <private> tag stripping
# ---------------------------------------------------------------------------

PRIVATE_PLACEHOLDER = "[private]"
_PRIVATE_BLOCK_RE = re.compile(r"<private\b[^>]*>.*?</private\s*>", re.IGNORECASE | re.DOTALL)
_PRIVATE_UNCLOSED_RE = re.compile(r"<private\b[^>]*>.*\Z", re.IGNORECASE | re.DOTALL)


def strip_private(text: str) -> str:
    """Replace every ``<private>…</private>`` span (multi-line, case-insensitive) with ``[private]``.

    An unterminated ``<private>`` hides everything after it (fail-closed).
    """
    if not text or "<" not in text:
        return text
    out = _PRIVATE_BLOCK_RE.sub(PRIVATE_PLACEHOLDER, text)
    out = _PRIVATE_UNCLOSED_RE.sub(PRIVATE_PLACEHOLDER, out)
    return out


def has_private(text: str) -> bool:
    return bool(text) and "<private" in text.lower()


def strip_private_payload(obj: Any) -> Any:
    """Recursively strip ``<private>`` spans from every string inside dicts/lists (hook stdin payloads)."""
    if isinstance(obj, str):
        return strip_private(obj)
    if isinstance(obj, Mapping):
        return {k: strip_private_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_private_payload(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(strip_private_payload(v) for v in obj)
    return obj


def is_only_private(text: str) -> bool:
    """True when nothing meaningful remains after ``<private>`` stripping."""
    remaining = strip_private(text or "").replace(PRIVATE_PLACEHOLDER, "")
    return not re.sub(r"[\s\W_]+", "", remaining)


# ---------------------------------------------------------------------------
# Expiring memories
# ---------------------------------------------------------------------------

_TTL_RE = re.compile(r"^\s*(\d+)\s*([mhdw])\s*$", re.IGNORECASE)
_TTL_UNITS = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


def _utc_now(now_dt: datetime | None = None) -> datetime:
    dt = now_dt if now_dt is not None else datetime.now(timezone.utc)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def format_utc(dt: datetime) -> str:
    return _utc_now(dt).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ttl(raw: str, *, now_dt: datetime | None = None) -> str:
    """Parse a relative TTL (``30m``, ``12h``, ``7d``, ``2w``) into an absolute UTC ISO timestamp."""
    m = _TTL_RE.match(raw or "")
    if not m:
        raise ValueError(f"Invalid --ttl '{raw}'. Use <N>m, <N>h, <N>d or <N>w (e.g. 7d, 12h, 2w).")
    amount = int(m.group(1))
    if amount <= 0:
        raise ValueError(f"--ttl must be positive, got '{raw}'.")
    delta = timedelta(**{_TTL_UNITS[m.group(2).lower()]: amount})
    return format_utc(_utc_now(now_dt) + delta)


def parse_expires(raw: str) -> str:
    """Parse an absolute expiry (``YYYY-MM-DD`` = end of that UTC day, or full ISO-8601) to UTC ISO."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ValueError("Empty expiry date.")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        try:
            day = datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError(f"Invalid --expires date '{raw}' (expected YYYY-MM-DD).") from exc
        return format_utc(day + timedelta(hours=23, minutes=59, seconds=59))
    iso = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise ValueError(f"Invalid --expires value '{raw}' (expected YYYY-MM-DD or ISO-8601).") from exc
    return format_utc(dt)


def resolve_expiry(
    *, expires: str | None = None, ttl: str | None = None, now_dt: datetime | None = None
) -> str | None:
    """Resolve ``--expires`` / ``--ttl`` into a UTC ISO string (``None`` = never expires)."""
    if expires and ttl:
        raise ValueError("Use either --expires or --ttl, not both.")
    if ttl:
        return parse_ttl(ttl, now_dt=now_dt)
    if expires:
        return parse_expires(expires)
    return None


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def card_expires_at(card: Any) -> datetime | None:
    meta = getattr(card, "metadata", None) or {}
    return _parse_iso_utc(meta.get("expires_at"))


def is_card_expired(card: Any, *, now_dt: datetime | None = None) -> bool:
    """True when the card carries ``metadata.expires_at`` in the past (cards without it never expire)."""
    exp = card_expires_at(card)
    return exp is not None and exp <= _utc_now(now_dt)


# ---------------------------------------------------------------------------
# Path-scoped rules
# ---------------------------------------------------------------------------


def parse_path_globs(raw: str | Sequence[str] | None) -> list[str]:
    """Normalize ``"src/**/*.py,docs/*.md"`` (or a list) into a clean, de-duplicated POSIX glob list."""
    if raw is None:
        return []
    items: Iterable[str] = raw.split(",") if isinstance(raw, str) else [str(x) for x in raw]
    out: list[str] = []
    for item in items:
        g = item.strip().replace("\\", "/")
        while g.startswith("./"):
            g = g[2:]
        if g and g not in out:
            out.append(g)
    return out


def _glob_to_regex(pattern: str) -> str:
    i, n = 0, len(pattern)
    parts: list[str] = []
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                i += 2
                if i < n and pattern[i] == "/":
                    i += 1
                    parts.append("(?:.*/)?")
                else:
                    parts.append(".*")
                continue
            parts.append("[^/]*")
        elif c == "?":
            parts.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                parts.append(re.escape(c))
            else:
                body = pattern[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                parts.append(f"[{body}]")
                i = j
        else:
            parts.append(re.escape(c))
        i += 1
    return "".join(parts)


def validate_path_globs(patterns: Sequence[str]) -> list[str]:
    """Return ``patterns`` unchanged or raise ``ValueError`` naming the first invalid glob (write-time check)."""
    for pat in patterns:
        body = pat.replace("\\", "/").strip().lstrip("/")
        if not body:
            raise ValueError("Empty path glob.")
        try:
            re.compile(_glob_to_regex(body if not body.endswith("/") else body + "**"))
        except re.error as exc:
            raise ValueError(f"Invalid path glob '{pat}': {exc}") from exc
    return list(patterns)


def path_matches_glob(rel_path: str, pattern: str) -> bool:
    """Gitignore-style glob match on a POSIX relative path (``**`` spans dirs; slash-less patterns match basenames)."""
    path = rel_path.replace("\\", "/").lstrip("/")
    while path.startswith("./"):
        path = path[2:]
    pat = pattern.replace("\\", "/").strip()
    while pat.startswith("./"):
        pat = pat[2:]
    if not path or not pat:
        return False
    anchored = pat.startswith("/")
    pat = pat.lstrip("/")
    if pat.endswith("/"):
        pat += "**"
    flags = re.IGNORECASE if os.name == "nt" else 0
    rx = _glob_to_regex(pat)
    if "/" not in pat and not anchored:
        rx = "(?:.*/)?" + rx
    try:
        return re.fullmatch(rx, path, flags) is not None
    except re.error:
        return False  # malformed legacy glob (e.g. hand-edited card): never crash a hook


def path_matches_any(rel_path: str, patterns: Sequence[str]) -> bool:
    return any(path_matches_glob(rel_path, p) for p in patterns)


def card_path_globs(card: Any) -> list[str]:
    meta = getattr(card, "metadata", None) or {}
    raw = meta.get("paths")
    if isinstance(raw, (list, tuple, str)):
        return parse_path_globs(raw)
    return []


_PROMPT_PATH_RE = re.compile(
    r"(?<![\w@:/\\.-])((?:[A-Za-z]:[\\/])?(?:[\w.\-]+[\\/])*[\w\-]+\.[A-Za-z0-9]{1,8}|(?:[\w.\-]+[\\/])+[\w.\-]*)"
)


def extract_prompt_paths(prompt: str, *, limit: int = 20) -> list[str]:
    """Extract path-like tokens (``src/app.py``, ``docs\\guide.md``) from a user prompt."""
    found: list[str] = []
    for m in _PROMPT_PATH_RE.finditer(prompt or ""):
        tok = m.group(1).strip().strip("`'\".,;:()[]{}")
        if not tok or tok.startswith(("http", "www.")) or tok.count(".") > 4:
            continue
        if tok not in found:
            found.append(tok)
        if len(found) >= limit:
            break
    return found


# ---------------------------------------------------------------------------
# Turkish-aware title normalization
# ---------------------------------------------------------------------------


def tr_casefold(text: str) -> str:
    """Turkish-aware, NFC-stable case fold (``LOBİ`` == ``lobi`` == ``LOBI``; dotted/dotless i are unified)."""
    s = unicodedata.normalize("NFC", text or "")
    s = s.replace("İ", "i").replace("I", "ı")
    s = s.lower()
    s = s.replace("i̇", "i")  # stray combining dot from non-Turkish lowering
    s = s.replace("ı", "i")
    s = unicodedata.normalize("NFC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Rules.md metadata comments (tolerated by <= 0.6.5 parsers, which only read "- " bullets)
# ---------------------------------------------------------------------------

_RULE_META_COMMENT_RE = re.compile(r"^\s*<!--\s*exomind:\s*(.*?)\s*-->\s*$")
_RULES_VIEW_MARKER_RE = re.compile(r"^\s*<!--\s*exomind-rules-view:\s*sha=([0-9a-f]{8,64})\s*-->\s*$")
_ANY_EXOMIND_COMMENT_RE = re.compile(r"^\s*<!--\s*exomind[:\-]")


def normalize_rule_text(text: str) -> str:
    """Canonical single-line rule text (all whitespace incl. newlines collapsed to one space)."""
    return re.sub(r"\s+", " ", text or "").strip()


def rules_view_sha(bullets: Sequence[str]) -> str:
    """Order-insensitive hash of a Rules.md bullet set (normalized texts)."""
    import hashlib

    canon = "\n".join(sorted({normalize_rule_text(b) for b in bullets if normalize_rule_text(b)}))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def render_rules_view_marker(bullets: Sequence[str]) -> str:
    """Marker proving Rules.md is an untouched ExoMind-generated view of ``bullets``."""
    return f"<!-- exomind-rules-view: sha={rules_view_sha(bullets)} -->"


def parse_rules_view_marker(text: str) -> str | None:
    for line in (text or "").splitlines():
        m = _RULES_VIEW_MARKER_RE.match(line)
        if m:
            return m.group(1)
    return None


def parse_rules_md_bullets(text: str) -> list[str]:
    """Active rule texts from Rules.md: ``- `` bullets plus their continuation lines, whitespace-normalized.

    Stops at the Superseded section; ExoMind comment lines and other list items end a bullet.
    """
    items: list[str] = []
    current: list[str] | None = None

    def _flush() -> None:
        nonlocal current
        if current:
            joined = normalize_rule_text(" ".join(current))
            if joined:
                items.append(joined)
        current = None

    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("## ") and ("superseded" in s.lower() or "geçersiz" in s.lower()):
            break
        if s.startswith("- "):
            _flush()
            current = [s[2:]]
            continue
        if current is None:
            continue
        if not s or s.startswith(("#", "* ", "+ ", "---", "_")) or _ANY_EXOMIND_COMMENT_RE.match(line) or s.startswith("<!--"):
            _flush()
            continue
        current.append(s)
    _flush()
    return items


def render_rule_meta_comment(*, expires_at: str | None = None, paths: Sequence[str] | None = None) -> str:
    """Return an indented ``<!-- exomind: expires_at=...; paths=... -->`` line (``""`` when no metadata)."""
    bits: list[str] = []
    if expires_at:
        bits.append(f"expires_at={expires_at}")
    if paths:
        bits.append("paths=" + ",".join(paths))
    return f"  <!-- exomind: {'; '.join(bits)} -->" if bits else ""


def parse_rule_meta_comment(line: str) -> dict[str, Any] | None:
    """Parse a Rules.md metadata comment line into ``{"expires_at": str|None, "paths": [..]}``."""
    m = _RULE_META_COMMENT_RE.match(line or "")
    if m is None:
        return None
    out: dict[str, Any] = {"expires_at": None, "paths": []}
    for part in m.group(1).split(";"):
        if "=" not in part:
            continue
        k, v = (x.strip() for x in part.split("=", 1))
        if k == "expires_at":
            out["expires_at"] = v or None
        elif k == "paths":
            out["paths"] = parse_path_globs(v)
    return out


def is_rule_meta_comment(line: str) -> bool:
    """True for any ExoMind-owned Rules.md comment line (per-rule metadata or the view marker)."""
    return _ANY_EXOMIND_COMMENT_RE.match(line or "") is not None


def tr_ascii_fold(text: str) -> str:
    """:func:`tr_casefold` plus diacritic removal (``köprüsü`` -> ``koprusu``) for fuzzy comparisons."""
    decomposed = unicodedata.normalize("NFKD", tr_casefold(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


__all__ = [
    "DEFAULT_RULE_LANE_TOKENS",
    "HARNESS_CONTEXT_CHAR_CEILINGS",
    "HOOK_CONTEXT_CHAR_CEILING",
    "PRIVATE_PLACEHOLDER",
    "RULE_LINT_MAX_SENTENCES",
    "RULE_LINT_MAX_TOKENS",
    "RULE_LINT_MAX_TOKENS_TR",
    "RuleLintResult",
    "card_expires_at",
    "card_path_globs",
    "context_char_ceiling",
    "describe_rule_lane",
    "extract_prompt_paths",
    "format_utc",
    "has_private",
    "is_card_expired",
    "is_only_private",
    "is_rule_meta_comment",
    "lint_rule_text",
    "parse_expires",
    "normalize_rule_text",
    "parse_path_globs",
    "parse_rules_md_bullets",
    "parse_rules_view_marker",
    "render_rules_view_marker",
    "rules_view_sha",
    "parse_rule_meta_comment",
    "render_rule_meta_comment",
    "parse_ttl",
    "validate_path_globs",
    "path_matches_any",
    "path_matches_glob",
    "resolve_expiry",
    "resolve_rule_lane_tokens",
    "strip_private",
    "strip_private_payload",
    "tr_ascii_fold",
    "tr_casefold",
]
