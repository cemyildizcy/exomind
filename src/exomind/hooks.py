# Portions (prompt gating, continuity routing, Antigravity/OpenCode/Hermes handling, Stop gate) ported/
# adapted from AvenoxBeyin v3.29.0 (avenoxai/avenoxbeyin, beyin_v3_hook.py and companions),
# Copyright (c) 2026 Avenox, MIT License. See NOTICE for the full upstream notice.
"""Automatic agent lifecycle hooks (`session-start`, `user-prompt`, `post-tool`, `pre-compact`, `stop`, `session-end`), stdin/transcript parsing, and hook installer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import tomllib
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from exomind.tokenization import TiktokenCounter
from exomind.contracts import MemoryCard, MemoryTier
from exomind.continuity import (
    HYGIENE_LAST_SESSION_MAX_CARDS,
    _normalize_session_id,
    _split_session_cards,
    append_daily_log,
    compact_workspace,
    measure_continuity_hygiene,
    parse_threads,
    record_receipt,
    upsert_last_session_card,
    upsert_thread,
)
from exomind.memory_policy import (
    HOOK_CONTEXT_CHAR_CEILING,
    card_path_globs,
    extract_prompt_paths,
    is_card_expired,
    path_matches_any,
    resolve_rule_lane_tokens,
    is_only_private,
    is_rule_meta_comment,
    parse_rule_meta_comment,
    strip_private,
    strip_private_payload,
)
from exomind.onboarding import ExoMindWorkspace, _card_raw_rule_text, _is_card_active, load_active_workspace
from exomind.updater import get_cached_update_status
from exomind.turkish_change import TR_TAIL, TR_TAIL_RE, inflection_siblings as _inflection_siblings

AgentTarget = Literal["claude", "codex", "cursor", "opencode", "hermes", "antigravity", "all", "auto"]
ALL_AGENTS: tuple[str, ...] = ("claude", "codex", "cursor", "opencode", "hermes", "antigravity")
HARNESS_CHOICES: tuple[str, ...] = ("default", "claude", "codex", "antigravity", "opencode", "hermes")

_MARKER_START = "<!-- exomind:hooks:start -->"
_MARKER_END = "<!-- exomind:hooks:end -->"
_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n*", re.DOTALL)
_LINKS_TAIL_RE = re.compile(r"\n+##\s+(?:Bağlantılar|Links)\b.*\Z", re.DOTALL)
_SUPERSEDED_SECTION_RE = re.compile(
    r"\n+##\s+(?:Superseded Rules|Geçersiz Kılınan Kurallar)\b.*\Z", re.DOTALL
)

# Only imperative, durable behavioural directives trigger the save-rule notice (not every "always"/"asla").
_RULE_PROMPT_RE = re.compile(
    r"(?:\bbundan\s+(?:sonra|böyle)\b|\bbunu\s+(?:böyle|bir\s+daha)\s+yapma\b|\bbir\s+daha\s+(?:asla\s+)?\S+(?:ma|me)\b|"
    r"\bartık\s+(?:hep|her\s+zaman|asla)\b|\bhep\s+böyle\s+yap\b|"
    r"\bfrom\s+now\s+on\b|\bgoing\s+forward\b|\bstop\s+doing\b|\bdon['’]?t\s+ever\b|\bdo\s+not\s+ever\b|"
    r"\bnever\s+again\b|\bnever\s+do\s+(?:this|that)\b|\balways\s+do\s+(?:this|it\s+this\s+way)\b|"
    # v0.7.3 N7: more durable-intent shapes (still imperative-only; "her zaman merak etmişimdir" is not a rule)
    r"\bkal[ıi]c[ıi]\s+olsun\b|\b\S+(?:ip|ıp|up|üp)\s+durma\b|"
    r"\b(?:asla|hi[çc]bir\s+zaman)\b[^.?!\n]{0,40}?\S+(?:ma|me)\b|"
    r"\bher\s+zaman\b[^.?!\n]{0,40}?\b(?:ver|yap|kullan|yaz|tut|cevapla|ekle|[çc]al[ıi][şs]t[ıi]r|s[öo]yle|uygula|sun|koy|kontrol\s+et)\b(?![\wçğıöşü])|"
    r"\balways\s+(?:use|write|answer|reply|respond|run|keep|add|put|speak|format|include|start|end|ask|check|test|commit|be)\b|"
    r"\bnever\s+(?:use|write|answer|reply|respond|run|add|put|say|commit|push|delete|send|share|include|be)\b)",
    re.IGNORECASE,
)
_RULE_PROMPT_MAX_CHARS = 300
_RECALL_PROMPT_RE = re.compile(
    r"(?:daha\s+önce|\bgeçen\b|ne\s+karar|nerede\s+kalmıştık|"
    r"\bhat[ıi]rl[ıi]yor\s+mu(?:sun|sunuz)?\b|\bhat[ıi]rl[ıi]yor\s+musun\b|"
    r"\bpreviously\b|\blast\s+time\b|what\s+did\s+we\s+decide|\bdo\s+you\s+remember\b)",
    re.IGNORECASE,
)
_OPTOUT_RE = re.compile(r"\[(?:kaydetme|no-memory|nosave)\]", re.IGNORECASE)
_SYNTHETIC_PROMPT_RE = re.compile(
    r"(?:<task-notification>|<system-reminder>|<agent-message|"
    r"<local-command-caveat>|<command-name>|<local-command-stdout>|"
    r"Another Claude session sent a message:|\ATool loaded\.?\s*\Z|"
    r"This is an app-generated request for a suggested next user message\.)",
    re.IGNORECASE,
)
_VOICE_NOTE_RE = re.compile(
    r"\A\s*<system-reminder>\s*The first line of text after this note that is not a system reminder"
    r"\s+came from a voice call that the user started from this session\.[^<]*</system-reminder>\s*",
    re.IGNORECASE,
)
_LEADING_SYSTEM_REMINDER_RE = re.compile(
    r"<system-reminder>[^<]*(?:<(?!/?(?i:system-reminder)[\s/>])[^<]*)*</system-reminder>\s*"
)
_CLIENT_TAG_RE = re.compile(
    r"<(?=/?(?:system-reminder|task-notification|agent-message|command-name|local-command-[a-z0-9-]+)(?=[\s/>]|$))",
    re.IGNORECASE,
)
_TRIVIAL_PROMPT_RE = re.compile(
    r"^(?:sa|as|slm|selam|ok|tamam|evet|hayir|hayır|thanks|thx|yes|no|devam|go)\W*$",
    re.IGNORECASE,
)
HOOK_BUDGET = 3.8  # seconds; guard expensive recall steps on slow disks
_TOPIC_ANCHOR_TTL_SECONDS = 1200  # 20 minutes
_MISSING_RECEIPTS_FILE = "missing-receipts.json"
_MISSING_RECEIPTS_WINDOW_SECONDS = 7 * 86400
_UNATTENDED_PLATFORMS: frozenset[str] = frozenset(
    {"a2a", "cron", "telegram", "discord", "slack", "whatsapp", "signal", "matrix", "email", "sms", "webhook"}
)

# ---------------------------------------------------------------------------
# Strict prompt gating: continuity routing, topicless/deictic abstention, overlap
# ---------------------------------------------------------------------------

_CONTINUITY_FOLDED_RE = re.compile(
    r"(?:"
    r"\bnerede\s+(?:kaldik|kalmistik|kaldim|kalmistim)\b|"
    r"\b(?:kaldigin|kaldigimiz|kaldigim)\s+yerden\b|"
    r"\bson\s+(?:oturum|oturumda|konusma|konusmada|durum|durumda)\b|"
    r"\bne\s+(?:yaptik|yapmistik|yapiyorduk|yaptim)\b|"
    r"\bwhere\s+were\s+we\b|"
    r"\bwhere\s+did\s+we\s+leave(?:\s+off)?\b|"
    r"\bcatch\s+me\s+up\b|"
    r"\bcontinue\s+where\s+(?:you|we)\s+left\s+off\b"
    r")",
    re.IGNORECASE,
)
_THIRD_PERSON_WHERE_RE = re.compile(r"\b(?:nerede\s+kaldi|kaldiklari|nerede\s+kaldilar)\b", re.IGNORECASE)

_TOPICLESS_STRIP_WORDS: frozenset[str] = frozenset(
    {
        "da", "de", "ta", "te", "daha", "ya", "dan", "den", "ki", "sey", "gibi", "yeni", "cok",
        "tamam", "peki", "olur", "evet", "hayir", "bitti", "onayla", "onayliyorum", "hepsi",
        "hepsini", "yap", "et", "degil", "isler", "isleri", "devam", "ettir", "yer", "yerden",
        "kaldigin", "kaldigimiz", "limit", "limiti", "fulledim", "doldu", "kanka", "abi", "hadi",
        "simdi", "biraz", "tekrar", "ayrica", "lutfen", "baksana", "bak", "kontrol", "incele",
        "dene", "goster", "anlat", "ac", "acikla", "uygula", "onu", "bunu", "sunu", "onlari",
        "bunlari", "sunlari", "ona", "buna", "suna", "orada", "boyle", "sonra", "tesekkur",
        "tesekkurler", "sagol", "ok", "okay", "yes", "no", "done", "go", "continue", "thanks",
        "please", "it", "that", "this", "those",
        # idioms / intensifiers that are never a topic (natural-use E2E: "uçtan uca test", "sürekli sorun")
        "uctan", "uca", "surekli", "tamamen", "sadece",
        # common short Turkish/English function words
        "ve", "ile", "bir", "bu", "su", "o", "mi", "mu", "ne", "de", "da", "icin", "ben", "sen",
        "biz", "the", "and", "for", "with", "from", "to", "of", "in", "on", "is", "are", "be",
        "we", "you", "me", "my", "our", "your", "do", "did", "does", "can", "could", "would",
        "should", "just", "now", "here", "there", "let", "lets", "all",
        # Turkish question particles and recall meta verbs (never a topic on their own)
        "mi", "mu", "miyim", "misin", "musun", "muyum", "miyiz", "musunuz", "misiniz", "midir", "mudur",
        "nedir", "neydi", "hatirliyor", "hatirliyormusun", "hatirla", "hatirlat", "hatirladin",
        "remember",
        # Turkish pronoun/request/function words (E2E E2: "bana ... önerir misin", "ne zaman", "hangi")
        "bana", "sana", "bize", "size", "beni", "seni", "bizi", "sizi", "bende", "sende", "zaman", "zamandi", "nasil",
        "hangi", "hangisi", "oner", "onerir", "onerirmisin", "onerebilir", "onerebilirmisin", "soyle",
        "soyler", "soylermisin", "verir", "verirmisin", "olur", "olurmu", "icinde", "uzerine",
        # G4: "hakkında ne biliyorsun", "ne olmuştu", "anlatır mısın" carry no topic
        "hakkinda", "biliyorsun", "biliyormusun", "biliyor", "bilir", "olmustu", "olmus", "oldu", "idi",
        "anlatir", "anlatirmisin", "anlatabilir", "yardim", "help",
        # v0.7.4 U2: bare imperatives ("Evet, düzelt", "tamam hallet", "ok fix it") are acks, never topics
        "duzelt", "duzeltir", "duzeltelim", "duzeltin", "hallet", "halledelim", "halledin", "guncelle",
        "guncelleyelim", "degistir", "degistirelim", "calistir", "calistiralim", "baslat", "baslayalim",
        "basla", "bitir", "bitirelim", "tamamla", "tamamlayalim", "gonder", "ilerle", "ilerleyelim",
        "gecelim", "yapalim", "yapin", "yapiver", "devamke", "fix", "run", "apply", "proceed", "start", "finish",
        "update", "change", "sure", "yep", "yeah", "yup",
        # v1.0.2: English question and helper words. "how are we handling payments" is about payments only;
        # counted as topics they diluted the overlap and the right card was not recalled.
        "how", "what", "which", "when", "where", "who", "whom", "why", "whats", "whose", "an", "a", "at", "or", "if",
        "so", "by", "as", "but", "not", "was", "were", "been", "being", "am", "has", "have", "had", "will", "shall",
        "may", "might", "must", "about", "into", "than", "then", "them", "they", "their", "its", "his", "her", "him",
        "she", "he", "us", "im", "ive", "youre", "were", "dont", "didnt", "isnt", "get", "got", "getting", "give",
        "tell", "say", "said", "make", "making", "made", "take", "taking", "use", "using", "used", "want", "wanted",
        "need", "know", "think", "going", "doing", "handle", "handling", "handled", "again", "some", "any", "also",
    }
)
# Words that only describe the continuity request itself ("son oturumda ... ne karar verdik").
_CONTINUITY_META_WORDS: frozenset[str] = frozenset(
    {
        "son", "oturum", "oturumda", "oturumdaki", "oturumu", "konusma", "konusmada", "durum", "durumda",
        "durumu", "konusunda", "konusu", "hakkinda", "karar", "kararimiz", "verdik", "vermistik",
        "verdigimiz", "neler", "yaptik", "yapmistik", "yapiyorduk", "yaptim", "nerede", "kaldik",
        "kalmistik", "last", "session", "status", "what", "where", "were", "left", "off", "catch", "up",
        "about", "regarding", "decide", "decided",
        # G2: temporal / generic words never make a continuity prompt topical ("dün akşam ne yaptık")
        "bugun", "dun", "sabah", "sabahki", "aksam", "aksamki", "gece", "geceki", "hafta", "haftaki",
        "gecen", "genel", "genelde", "olarak", "simdi", "demin", "biraz", "once", "today", "yesterday",
        "morning", "evening", "tonight", "night", "week", "earlier", "recently", "overall", "general",
        "generally", "so", "far",
    }
)
_UPPER_ACRONYM_RE = re.compile(r"(?<![\w])[A-ZÇĞİÖŞÜ]{2,6}(?![\w])")
_ACK_ACRONYMS: frozenset[str] = frozenset({"ok", "no", "yes", "tm", "tmm", "eyv"})


def _prompt_acronyms(text: str) -> set[str]:
    """Folded all-caps acronyms written in ``text`` (acks like ``OK`` excluded)."""
    return {a for a in (_fold_tr(m.group(0)) for m in _UPPER_ACRONYM_RE.finditer(text or "")) if a not in _ACK_ACRONYMS}
# Deictic / continuation follow-ups that may re-surface the 20-minute topic anchor.
_FOLLOWUP_FOLDED_RE = re.compile(
    r"\b(?:devam|continue|go\s+on|keep\s+going|yap|yapalim|uygula|ilerle|aynen|bunu|onu|sunu|buna|ona|suna)\b",
    re.IGNORECASE,
)
_ANCHOR_MAX_CARDS = 3
_ANCHOR_MAX_TOKENS = 120
_REF_OBJECTS: frozenset[str] = frozenset(
    {"bunu", "onu", "şunu", "bunları", "onları", "şunları", "buna", "ona", "şuna", "bunlara", "onlara", "şunlara"}
)
_REF_MODIFIERS: frozenset[str] = frozenset(
    {"da", "de", "bir", "biraz", "daha", "tekrar", "ayrıca", "şimdi", "lütfen", "peki", "tamam", "evet"}
)
_REF_ACTIONS: frozenset[str] = frozenset(
    {
        "yap", "yapalım", "yapar mısın", "yapabilir misin", "uygula", "uygular mısın",
        "bak", "bakar mısın", "kontrol et", "test et", "test eder misin", "incele", "dene", "dener misin",
        "aç", "açar mısın", "açıkla", "açıklar mısın", "anlat", "anlatır mısın",
        "detaylandır", "detaylandırır mısın", "göster", "gösterir misin", "devam ettir",
        "bakabilir misin", "açabilir misin", "anlatabilir misin", "açıklayabilir misin",
        "detaylandırabilir misin", "inceleyebilir misin", "uygulayabilir misin",
        "deneyebilir misin", "gösterebilir misin", "kontrol eder misin", "kontrol edebilir misin",
    }
)
_HYPHEN_IDENT_RE = re.compile(r"(?<![a-z0-9-])[a-z]{1,10}-[0-9]{2,10}(?:-[0-9]{1,10})*(?![a-z0-9])", re.IGNORECASE)
_DOTTED_IDENT_RE = re.compile(r"(?<![\w.-])[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9_-]+)+(?![\w-])", re.IGNORECASE)
_VERSION_DOTTED_RE = re.compile(r"^v?\d+(?:\.\d+)+$", re.IGNORECASE)
_WORD_ASCII_RE = re.compile(r"[a-z0-9]+")
_PROJECT_SCOPE_TAG_RE = re.compile(r"\[(?:kapsam|scope)\s*:\s*([^\]]+?)\]", re.IGNORECASE)
_GLOBAL_SCOPE_NAMES: frozenset[str] = frozenset({"genel", "global", "all", "hepsi", "*"})

OVERLAP_MIN_SHARED = 2
OVERLAP_COVERAGE_CAP = 4
OVERLAP_FLOOR = 0.20
# Final gate S4: at 3-4 terms one shared word admitted noise ("aralık ayı tatilleri" -> exam card); the
# G4 prompts are now covered by Turkish stem matching + lexical agreement, so the relaxation is limited
# to <= 2-term questions.
TOP_FTS_MAX_TERMS = 2
LONG_PASTE_CHARS = 1500
LONG_PASTE_KEEP = 12
LONG_PASTE_MIN_SHARED = 4


def _fold_tr(text: str) -> str:
    from exomind.vault_index import fold_turkish_ascii

    return fold_turkish_ascii(text or "")


# v0.7.5 (natural-use E2E): a prefix match counts only when the leftover is a real inflection.
# "vize" ~ "vizesi" / "analiz" ~ "analizi" / "hook" ~ "hooks" pass; "soru" ~ "sorunlar" (question vs problem)
# used to pass too, so "exomindte sorunlar cikiyor analiz et" pulled an unrelated exam-analysis card.
_INFLECTION_TAIL_RE = re.compile(rf"^{TR_TAIL}$|^(?:s|es|ed|ing|er|ers|ly)$")


def _inflection_prefix(short: str, long: str) -> bool:
    """True when ``long`` is ``short`` plus a plausible Turkish/English inflection (folded ASCII)."""
    if len(short) < 4 or not long.startswith(short):
        return False
    return bool(_INFLECTION_TAIL_RE.match(long[len(short):]))


# Present-continuous verbs ("calisiyor", "istiyorum") and verbal nouns ("etmeni", "yapmasini") carry no topic.
_VERB_FORM_RE = re.compile(
    r"(?:[iu]yor(?:um|sun|uz|sunuz|lar|mus|(?:lar)?d[iu](?:m|n|k|nuz)?)?$)"
    r"|^(?:et|yap|ol|bak|kur|ver|al|yaz|oku|gor|getir|kullan|calis|duzelt|guncelle|incele|dene|anlat)"
    r"m[ae](?:ni|si|sini|yi|kte|kta|n)$"
    r"|^(?:al|yap|et|ol|git|ver|sec|kullan|soyle|yaz)s[ae](?:m|k|n|niz)?$"  # "ne alsam", "ne yapsak"
)  # stems are explicit: "danismani" (advisor) must stay a topic
_TOPIC_APOSTROPHE_RE = re.compile(r"(\w)['\u2019][^\W\d_]+")


def strip_voice_note(text: str) -> str:
    """Strip Claude Desktop voice-call leading ``<system-reminder>`` envelope while keeping user text."""
    if not isinstance(text, str) or not text:
        return ""
    m = _VOICE_NOTE_RE.match(text)
    if not m:
        return text
    pos = m.end()
    while True:
        nxt = _LEADING_SYSTEM_REMINDER_RE.match(text, pos)
        if not nxt:
            break
        pos = nxt.end()
    rest = text[pos:]
    return rest if rest.strip() else text


# Claude Code (and Codex, which mirrors its schema) accept ``hookSpecificOutput.additionalContext`` only on
# these events; PreCompact / SessionEnd / Stop output with hookSpecificOutput fails validation and the
# user sees an error on every /compact (https://code.claude.com/docs/en/hooks, "decision control" table).
CLAUDE_CONTEXT_EVENTS: frozenset[str] = frozenset({"SessionStart", "UserPromptSubmit", "PostToolUse", "PreToolUse"})
_CLAUDE_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"continue", "stopReason", "suppressOutput", "systemMessage", "decision", "reason", "hookSpecificOutput"}
)
_CLAUDE_DECISION_EVENTS: frozenset[str] = frozenset({"UserPromptSubmit", "PostToolUse", "Stop", "SubagentStop"})
CLAUDE_ADDITIONAL_CONTEXT_MAX_CHARS = 10_000


def validate_hook_output(harness: str, event: str, raw: str) -> list[str]:
    """Return schema violations of one hook stdout for ``harness``/``event`` (empty list == valid)."""
    try:
        obj = json.loads(raw) if raw.strip() else {}
    except ValueError as exc:
        return [f"not JSON: {exc}"]
    if not isinstance(obj, dict):
        return ["top-level JSON must be an object"]
    errs: list[str] = []
    if harness in ("claude", "codex"):
        extra = set(obj) - _CLAUDE_TOP_LEVEL_KEYS
        if extra:
            errs.append(f"unknown top-level keys: {sorted(extra)}")
        hso = obj.get("hookSpecificOutput")
        if hso is not None:
            if not isinstance(hso, dict):
                errs.append("hookSpecificOutput must be an object")
            else:
                if hso.get("hookEventName") != event:
                    errs.append(f"hookSpecificOutput.hookEventName {hso.get('hookEventName')!r} != {event!r}")
                if event not in CLAUDE_CONTEXT_EVENTS:
                    errs.append(f"{event} does not accept hookSpecificOutput")
                ctx = hso.get("additionalContext")
                if ctx is not None and not isinstance(ctx, str):
                    errs.append("additionalContext must be a string")
                elif isinstance(ctx, str) and len(ctx) > CLAUDE_ADDITIONAL_CONTEXT_MAX_CHARS:
                    errs.append(f"additionalContext exceeds {CLAUDE_ADDITIONAL_CONTEXT_MAX_CHARS} chars")
        if "decision" in obj:
            if event not in _CLAUDE_DECISION_EVENTS:
                errs.append(f"{event} must not return a top-level decision")
            elif obj.get("decision") != "block" or not isinstance(obj.get("reason"), str):
                errs.append('decision must be "block" with a string reason')
    elif harness == "antigravity":
        extra = set(obj) - {"injectSteps", "decision", "reason"}
        if extra:
            errs.append(f"unknown top-level keys: {sorted(extra)}")
        if "decision" in obj and obj["decision"] not in ("stop", "continue"):
            errs.append('antigravity decision must be "stop" or "continue"')
        steps = obj.get("injectSteps")
        if steps is not None and not (
            isinstance(steps, list)
            and all(isinstance(s, dict) and isinstance((s.get("systemMessage") or {}).get("systemMessage"), str) for s in steps)
        ):
            errs.append("injectSteps must be a list of {systemMessage: {systemMessage: str}}")
    return errs


def sanitize_hook_output(text: str) -> str:
    """Neutralize client-control tags inside emitted hook text so notes never spoof harness envelopes."""
    if not isinstance(text, str) or not text:
        return ""
    return _CLIENT_TAG_RE.sub("[", text)


def is_continuity_query(prompt: str) -> bool:
    """True for Turkish/English first-person continuity prompts (never third-person 'kargo nerede kaldı')."""
    if not isinstance(prompt, str) or not prompt.strip():
        return False
    folded = _fold_tr(strip_voice_note(prompt))
    if _THIRD_PERSON_WHERE_RE.search(folded):
        return False
    return bool(_CONTINUITY_FOLDED_RE.search(folded))


def continuity_topic_tokens(prompt: str, *, names: Sequence[str] = ()) -> list[str]:
    """Substantive topic tokens left after removing the continuity phrase and its meta words.

    ``"Docker konusunda ne yaptık?"`` -> ``["docker"]``; ``"nerede kaldık?"`` / ``"dün akşam ne yaptık"`` /
    ``"son oturumda Cem için ne karar verdik"`` (``names=["Cem"]``) -> ``[]``. Tokens shorter than 4 chars
    are ignored unless written as an acronym, so a stray short word never triggers topic recall (G2).
    """
    if not isinstance(prompt, str) or not prompt.strip():
        return []
    cleaned = strip_voice_note(prompt)
    acronyms = _prompt_acronyms(cleaned)
    name_tokens = {
        t for n in names for t in _WORD_ASCII_RE.findall(_fold_tr(str(n or ""))) if len(t) >= 2
    }
    residual = _CONTINUITY_FOLDED_RE.sub(" ", _fold_tr(cleaned))
    return [
        t
        for t in extract_substantive_topic_tokens(residual)
        if t not in _CONTINUITY_META_WORDS and t not in name_tokens and (len(t) >= 4 or t in acronyms)
    ]


def is_continuity_only_query(prompt: str, *, names: Sequence[str] = ()) -> bool:
    """True when the prompt is a continuity request WITHOUT any substantive topic (handoff-only routing)."""
    if not is_continuity_query(prompt):
        return False
    hyphs, dotted = extract_query_identifiers(strip_voice_note(prompt))
    if hyphs or dotted:
        return False
    return not continuity_topic_tokens(prompt, names=names)


def _profile_names(ws: ExoMindWorkspace) -> list[str]:
    prof = getattr(ws, "profile", None)
    return [str(getattr(prof, "user_name", "") or ""), str(getattr(prof, "agent_name", "") or "")]


def is_reference_only_prompt(prompt: str) -> bool:
    """True when the prompt is purely a deictic command like 'bunu yap', 'şuna bak', 'onu biraz aç'.

    Preserves uppercase acronyms (e.g. ``ONU``) and literal Turkish noun ``Sunu`` (presentation).
    """
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 160:
        return False
    raw_words = unicodedata.normalize("NFC", strip_voice_note(prompt)).strip().rstrip("!?.…").split()
    if not (2 <= len(raw_words) <= 12):
        return False
    # Check for preserved uppercase acronyms (e.g. ONU) or literal "Sunu"
    for w in raw_words:
        plain = w.removesuffix(",")
        if plain == "ONU" or plain.casefold() == "sunu":
            return False
        if len(plain) > 1 and plain.isupper() and plain.isalpha():
            return False
    words = list(raw_words)
    first = words[0]
    words[0] = ("i" if first[:1] == "İ" else first[:1].lower()) + first[1:]
    words = [w.removesuffix(",") for w in words]
    content = [w for w in words if w not in _REF_MODIFIERS]
    return bool(
        content
        and content[0] in _REF_OBJECTS
        and (" ".join(content[1:]) in _REF_ACTIONS or (len(content) == 1 and words[-1] in ("da", "de")))
    )


def extract_query_identifiers(text: str) -> tuple[set[str], set[str]]:
    """Return ``(hyphen_ids, dotted_ids)`` extracted from ``text``."""
    raw = str(text or "").replace("\u2010", "-")
    hyphs: set[str] = set()
    for m in _HYPHEN_IDENT_RE.finditer(raw.casefold()):
        hyphs.add(m.group(0))
    dotted: set[str] = set()
    for m in _DOTTED_IDENT_RE.finditer(raw.casefold()):
        val = m.group(0).strip(".")
        if "." in val and ".." not in val and len(val) <= 128 and not _VERSION_DOTTED_RE.fullmatch(val):
            if any(ch.isalpha() for ch in val):
                if val.startswith("www.") and val.count(".") >= 2:
                    val = val[4:]
                dotted.add(val)
    return hyphs, dotted


def extract_substantive_topic_tokens(prompt: str) -> list[str]:
    """Return deduplicated folded substantive topic tokens after stripping particles, acks, and meta words."""
    if not isinstance(prompt, str) or not prompt.strip():
        return []
    cleaned = _TOPIC_APOSTROPHE_RE.sub(r"\1", strip_voice_note(prompt))  # "hook'lar" -> "hook"
    folded = _fold_tr(cleaned)
    # G4: an all-caps acronym ("CAN", "ONU", "IT") is a topic even when its lowercase form is a stopword
    acronyms = _prompt_acronyms(cleaned)
    tokens: list[str] = []
    seen: set[str] = set()
    for m in _WORD_ASCII_RE.finditer(folded):
        tok = m.group(0)
        if len(tok) < 2 or (tok in _TOPICLESS_STRIP_WORDS and tok not in acronyms):
            continue
        if tok.isdigit() and len(tok) < 4:
            continue
        if len(tok) >= 5 and _VERB_FORM_RE.search(tok) and tok not in acronyms:
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


def is_topicless_prompt(prompt: str) -> bool:
    """True when the prompt carries 0 substantive topic tokens and 0 identifiers (e.g. acks/meta-control)."""
    if not isinstance(prompt, str) or not prompt.strip():
        return True
    cleaned = strip_voice_note(prompt).strip()
    if len(cleaned) < 2 or _TRIVIAL_PROMPT_RE.match(cleaned):
        return True
    if is_reference_only_prompt(cleaned):
        return True
    hyphs, dotted = extract_query_identifiers(cleaned)
    if hyphs or dotted:
        return False
    return len(extract_substantive_topic_tokens(cleaned)) == 0


def _candidate_tokens(text: str) -> tuple[set[str], set[str], set[str]]:
    folded = _fold_tr(text or "")
    words = {m.group(0) for m in _WORD_ASCII_RE.finditer(folded) if len(m.group(0)) >= 2}
    hyphs, dotted = extract_query_identifiers(text or "")
    # Also include joined spelling of hyphenated ids (e.g. d-68 -> d68)
    for h in list(hyphs):
        hyphs.add(h.replace("-", ""))
    return words, hyphs, dotted


_TR_FINAL_VOWELS = frozenset("aeiou")


def _tr_vowel_stem_match(qt: str, cand_words: set[str]) -> bool:
    """Turkish buffer-vowel suffix tolerance: ``saati`` ~ ``saatlerine``, ``secimi`` ~ ``secimler``.

    Drops one final vowel from a >= 5-char token (stem >= 4 chars) and prefix-matches the other side.
    """
    if len(qt) >= 5 and qt[-1] in _TR_FINAL_VOWELS:
        stem = qt[:-1]
        if any(len(cw) >= 4 and cw.startswith(stem) for cw in cand_words):
            return True
    for cw in cand_words:
        if len(cw) >= 5 and cw[-1] in _TR_FINAL_VOWELS and qt.startswith(cw[:-1]) and len(qt) >= 4:
            return True
    return False


def _passes_lexical_overlap_gate(
    prompt: str,
    candidate_text: str,
    *,
    card_id: str = "",
    recall_matched: bool = False,
    long_paste_terms: list[str] | None = None,
    concept_roots: Sequence[str] = (),
    lexical_agree: bool = False,
    top_fts_strong: bool = False,
) -> bool:
    """Enforce multi-term lexical overlap (MIN_SHARED=2, COVERAGE_CAP=4, FLOOR=0.20, long-paste >= 4).

    Turkish inflection: a query token also matches a card ``concept_root`` (>= 5 chars) it starts with.
    ``lexical_agree`` (the card is an FTS5 hit AND scored well by MCDM) relaxes the gate to one shared
    term, but only for short questions where that term is at least half of the topic (coverage >= 0.5),
    so a single accidental word in a long unrelated prompt is still filtered.
    """
    q_hyphs, q_dotted = extract_query_identifiers(prompt)
    cand_words, cand_hyphs, cand_dotted = _candidate_tokens(candidate_text)
    roots = {r for r in (_fold_tr(str(x)) for x in concept_roots) if len(r) >= 4 and r.isascii() and r.isalnum()}
    cand_folded = _fold_tr(candidate_text)
    prompt_low = prompt.casefold()

    # Exact card_id mention always passes
    if card_id and card_id.casefold() in prompt_low:
        return True
    # Exact hyphenated or dotted identifier match always passes
    for h in q_hyphs:
        if h in cand_hyphs or h.replace("-", "") in cand_hyphs or h in cand_folded:
            return True
    for d in q_dotted:
        if d in cand_dotted or d in cand_folded:
            return True

    if long_paste_terms is not None:
        if not long_paste_terms:
            return False
        shared = sum(
            1
            for qt in long_paste_terms
            if qt in cand_words or (len(qt) >= 4 and any(cw.startswith(qt) or qt.startswith(cw) for cw in cand_words if len(cw) >= 4))
        )
        return shared >= min(LONG_PASTE_MIN_SHARED, len(long_paste_terms))

    terms = extract_substantive_topic_tokens(prompt)
    if not terms:
        return False

    shared = 0
    shared_long = False
    for qt in terms:
        hit = False
        if qt in cand_words:
            hit = True
        elif len(qt) >= 4 and any(
            _inflection_prefix(qt, cw) or _inflection_prefix(cw, qt) or _inflection_siblings(qt, cw)
            for cw in cand_words
            if len(cw) >= 4
        ):
            hit = True
        elif roots and any(qt.startswith(r) for r in roots):
            hit = True
        elif _tr_vowel_stem_match(qt, cand_words):
            hit = True
        if hit:
            shared += 1
            shared_long = shared_long or len(qt) >= 4

    if recall_matched:
        return shared >= 1
    if len(terms) == 1:
        return shared >= 1
    # G4: the top-ranked FTS hit that MCDM also scores >= 0.9 needs only one shared >= 4-char term on a
    # short question (inflected verbs like "ekleyelim"/"seçmiştik" otherwise dilute the coverage).
    # <= 4 topic terms keeps the long-unrelated-prompt precision guard (single accidental word in 6+ terms).
    if top_fts_strong and shared_long and len(terms) <= TOP_FTS_MAX_TERMS:
        return True
    denom = min(len(terms), OVERLAP_COVERAGE_CAP)
    coverage = shared / float(denom) if denom else 0.0
    if lexical_agree and shared >= 1 and coverage >= 0.5:
        return True
    return shared >= OVERLAP_MIN_SHARED and coverage >= OVERLAP_FLOOR


def _select_long_paste_terms(prompt: str, candidate_texts: Sequence[str]) -> list[str]:
    """For prompts > 1500 chars, keep up to 12 rarest non-stopword tokens occurring in candidates."""
    terms = extract_substantive_topic_tokens(prompt)
    if not terms:
        return []
    cand_sets = [{m.group(0) for m in _WORD_ASCII_RE.finditer(_fold_tr(t)) if len(m.group(0)) >= 2} for t in candidate_texts]
    scored: list[tuple[int, int, str]] = []
    for t in terms:
        df = sum(1 for cs in cand_sets if t in cs)
        if df > 0:
            scored.append((df, -len(t), t))
    scored.sort()
    return [t for _, _, t in scored[:LONG_PASTE_KEEP]]


# ---------------------------------------------------------------------------
# Project-scoped rules ([kapsam: <proje>] / [scope: <proje>]) & project Kurallar.md
# ---------------------------------------------------------------------------


def parse_rule_project_scopes(rule_text: str) -> list[str]:
    """Extract normalized Turkish-folded project scopes from ``[kapsam: ...]`` or ``[scope: ...]`` tags."""
    if not isinstance(rule_text, str) or not rule_text:
        return []
    scopes: list[str] = []
    for match in _PROJECT_SCOPE_TAG_RE.finditer(rule_text):
        for raw_part in re.split(r"[,;/]", match.group(1)):
            folded = _fold_tr(raw_part).strip()
            if folded and folded not in _GLOBAL_SCOPE_NAMES and folded not in scopes:
                scopes.append(folded)
    return scopes


def _project_root_dirs(ws: ExoMindWorkspace) -> list[Path]:
    dirs: list[Path] = []
    for rel in ("🏰 300-Projects", "300-Projects", "projects", "Projects"):
        p = ws.project_root / rel
        if p.is_dir():
            dirs.append(p)
    return dirs


def list_vault_project_folders(ws: ExoMindWorkspace) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for base in _project_root_dirs(ws):
        try:
            for entry in sorted(base.iterdir()):
                if entry.is_dir() and not entry.name.startswith("."):
                    key = _fold_tr(entry.name)
                    if key not in seen:
                        seen.add(key)
                        found.append(entry)
        except OSError:
            continue
    return found


def resolve_active_project_name(
    ws: ExoMindWorkspace,
    *,
    cwd: Path | str | None = None,
    query: str = "",
    explicit_project: str | None = None,
) -> str | None:
    """Resolve an active sub-project name from explicit hint, cwd, or query mentioning a vault project folder."""
    if isinstance(explicit_project, str) and explicit_project.strip():
        return explicit_project.strip()
    folders = list_vault_project_folders(ws)
    if cwd is not None:
        try:
            cwd_p = Path(cwd).expanduser().resolve()
            cwd_name_folded = _fold_tr(cwd_p.name)
            for folder in folders:
                try:
                    if cwd_p == folder.resolve() or cwd_p.is_relative_to(folder.resolve()):
                        return folder.name
                except ValueError:
                    pass
                if _fold_tr(folder.name) == cwd_name_folded:
                    return folder.name
        except OSError:
            pass
    if query:
        q_folded = _fold_tr(query)
        q_tokens = set(_WORD_ASCII_RE.findall(q_folded))
        for folder in folders:
            f_folded = _fold_tr(folder.name)
            if not f_folded or len(f_folded) < 2:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(f_folded)}(?![a-z0-9])", q_folded):
                return folder.name
            f_parts = [p for p in _WORD_ASCII_RE.findall(f_folded) if len(p) >= 3]
            if f_parts and all(p in q_tokens for p in f_parts):
                return folder.name
    return None


def find_project_rules_file(ws: ExoMindWorkspace, project_name: str | None) -> Path | None:
    """Find ``Kurallar.md`` or ``Rules.md`` inside the matching vault project folder."""
    if not project_name:
        return None
    target_folded = _fold_tr(project_name)
    for folder in list_vault_project_folders(ws):
        if _fold_tr(folder.name) == target_folded:
            for fname in ("Kurallar.md", "Rules.md"):
                cand = folder / fname
                if cand.is_file() and not cand.is_symlink():
                    return cand
    return None


def filter_rules_for_project(
    rules: Sequence[MemoryCard],
    active_project: str | None,
) -> list[MemoryCard]:
    """Keep global/untagged rules plus ``[kapsam: <proje>]`` rules matching ``active_project``; drop other-project rules."""
    active_folded = _fold_tr(active_project) if active_project else ""
    out: list[MemoryCard] = []
    for c in rules:
        scopes = parse_rule_project_scopes(_card_raw_rule_text(c))
        if not scopes:
            out.append(c)
        elif active_folded and active_folded in scopes:
            out.append(c)
    return out


def deliver_project_scoped_rules(
    ws: ExoMindWorkspace,
    session_id: str,
    project_name: str,
) -> tuple[str, list[str]]:
    """Deliver undelivered ``[kapsam: <proje>]`` rules + project ``Kurallar.md``/``Rules.md`` (<=1200 chars) once per session."""
    proj_folded = _fold_tr(project_name)
    if not proj_folded:
        return "", []
    sstate = read_session_state(ws, session_id)
    already = set(sstate.get("scoped_rules_delivered", []))
    global_rules, _path_scoped = collect_live_rules(ws)
    matched_cards = [
        c
        for c in global_rules
        if proj_folded in parse_rule_project_scopes(_card_raw_rule_text(c)) and c.card_id not in already
    ]
    rules_file = find_project_rules_file(ws, project_name)
    file_key = f"proj_rules:{proj_folded}"
    file_body = ""
    if rules_file is not None and file_key not in already:
        try:
            raw_body = _strip_md_for_prompt(rules_file.read_text(encoding="utf-8", errors="replace")).strip()
            if raw_body:
                if len(raw_body) > 1200:
                    raw_body = raw_body[:1197].rstrip() + "..."
                file_body = raw_body
        except OSError:
            file_body = ""

    if not matched_cards and not file_body:
        return "", []

    lines = [f"### Project-Scoped Rules ({project_name})"]
    delivered_ids: list[str] = []
    for c in matched_cards:
        lines.append(f"- {_card_raw_rule_text(c)}")
        delivered_ids.append(c.card_id)
    if file_body:
        lines.append(f"\n#### {rules_file.name if rules_file else 'Kurallar.md'}\n{file_body}")
        delivered_ids.append(file_key)

    merged = list(sstate.get("scoped_rules_delivered", []))
    for cid in delivered_ids:
        if cid not in merged:
            merged.append(cid)
    sstate["scoped_rules_delivered"] = merged[-_MAX_DELIVERED_IDS:]
    write_session_state(ws, session_id, sstate)
    return "\n".join(lines), delivered_ids
_APPLY_PATCH_FILE_RE = re.compile(r"(?m)^\*\*\*\s+(?:Add|Update|Delete)\s+File:\s*(.+?)\s*$")
_POST_TOOL_FILE_KEYS: tuple[str, ...] = (
    "file_path",
    "path",
    "TargetFile",
    "AbsolutePath",
    "Path",
    "filename",
    "target_file",
    "notebook_path",
)
_MAX_SESSION_TOUCHED_FILES = 50
_MAX_DELIVERED_IDS = 100
_MAX_ANTIGRAVITY_SESSIONS = 100
_SESSION_STATE_TTL_SECONDS = 7 * 86400
_CODEX_MAX_CONTEXT_BYTES = 10_000


def session_state_dir(ws: ExoMindWorkspace) -> Path:
    """Return path to per-session lifecycle state directory (`.exomind/<project>/session-state/`)."""
    return ws.workspace_dir / "session-state"


_CURRENT_SESSION_FILE = "current-session.ptr"
_CURRENT_SESSION_MAX_AGE_S = 12 * 3600
_ENV_SAFE_SID_RE = re.compile(r"^[A-Za-z0-9_.:@+-]{3,128}$")


def write_current_session_pointer(ws: ExoMindWorkspace, session_id: str, *, harness: str = "") -> None:
    """Remember the live agent session for CLI closeouts and export it to Claude's Bash env (N1)."""
    sid = (session_id or "").strip()
    if not sid or sid == "default":
        return
    try:
        # Re-gate N4: read-modify-write under a short exclusive lock so parallel SessionStarts never drop
        # each other's entry (fail-open after ~2s: a missing entry only disables auto-binding).
        with _registry_lock(session_state_dir(ws) / (_CURRENT_SESSION_FILE + ".lock")):
            live = _read_live_sessions(ws)
            live[sid] = {"at": time.time(), "harness": harness}
            _atomic_write_text(
                session_state_dir(ws) / _CURRENT_SESSION_FILE,
                json.dumps({"live": live}, ensure_ascii=False) + "\n",
            )
    except Exception:
        pass
    # Claude Code >= 2.1.296 also copies plain `export NAME='value'` lines into PowerShell tool commands
    # (only when every line in the env file is a plain assignment and the value has no / or \).
    env_file = os.environ.get("CLAUDE_ENV_FILE", "").strip()
    if env_file and _ENV_SAFE_SID_RE.match(sid):
        try:
            ef = Path(env_file)
            existing = ef.read_text(encoding="utf-8") if ef.is_file() else ""
            line = f"export EXOMIND_SESSION_ID='{sid}'"
            if line not in existing:
                with ef.open("a", encoding="utf-8") as fh:
                    fh.write(("" if not existing or existing.endswith("\n") else "\n") + line + "\n")
        except Exception:
            pass


class _registry_lock:
    """Tiny cross-process lock via O_EXCL lock file (stale after 10s, gives up after ~5s)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.held = False

    def __enter__(self) -> "_registry_lock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # never outlive the hook: Windows hooks get 20s, POSIX 5s -> min(5, timeout - 2)
        deadline = time.monotonic() + min(5.0, float(_platform_hook_timeout("SessionStart")) - 2.0)
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                self.held = True
                return self
            except (FileExistsError, PermissionError):
                # Windows reports a lock file that is being deleted as PermissionError: still contended
                # (v0.7.4: treating it as "no lock possible" let parallel writers drop registry entries)
                try:
                    if time.time() - self.path.stat().st_mtime > 10:
                        self.path.unlink()
                        continue
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    return self
                time.sleep(0.01)
            except OSError:
                return self

    def __exit__(self, *exc: Any) -> None:
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass


def _read_live_sessions(ws: ExoMindWorkspace) -> dict[str, dict[str, Any]]:
    """Registry of started sessions within the TTL (older or malformed entries dropped)."""
    ptr = session_state_dir(ws) / _CURRENT_SESSION_FILE
    data: Any = {}
    for attempt in range(5):  # a concurrent atomic replace can briefly deny the read on Windows
        try:
            data = json.loads(ptr.read_text(encoding="utf-8")) if ptr.is_file() else {}
            break
        except Exception:
            data = {}
            time.sleep(0.02 * (attempt + 1))
    raw = data.get("live") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        # v0.7.3-dev single-pointer format {"session_id":..., "at":...}
        raw = {data["session_id"]: {"at": data.get("at")}} if isinstance(data, dict) and data.get("session_id") else {}
    now = time.time()
    out: dict[str, dict[str, Any]] = {}
    for sid, meta in raw.items():
        at = meta.get("at") if isinstance(meta, dict) else None
        if isinstance(sid, str) and sid.strip() and isinstance(at, (int, float)) and now - float(at) <= _CURRENT_SESSION_MAX_AGE_S:
            out[sid.strip()] = {"at": float(at), "harness": (meta or {}).get("harness", "")}
    return out


def resolve_current_session_id(ws: ExoMindWorkspace) -> str | None:
    """Live session for CLI commands without --session-id (B1: never guess between parallel sessions).

    1. ``EXOMIND_SESSION_ID`` (exported by SessionStart via ``CLAUDE_ENV_FILE``), else
    2. the single started-and-not-ended session within 12 h. With zero or 2+ live sessions this returns
       ``None`` and the caller keeps its pre-0.7.3 behaviour, so session A's receipt can never mark
       session B as receipted.
    """
    env_sid = os.environ.get("EXOMIND_SESSION_ID", "").strip()
    if env_sid:
        return env_sid
    live = [
        sid
        for sid in _read_live_sessions(ws)
        if read_session_state(ws, sid).get("ended_at") is None
    ]
    return live[0] if len(live) == 1 else None


def session_state_path(ws: ExoMindWorkspace, session_id: str) -> Path:
    """Return deterministic hashed path `.exomind/<project>/session-state/<sha256(session_id)[:24]>.json`."""
    sid = (session_id or "default").strip() or "default"
    digest = hashlib.sha256(sid.encode("utf-8", errors="replace")).hexdigest()[:24]
    return session_state_dir(ws) / f"{digest}.json"


def _resolve_session_id(payload: dict[str, Any] | None = None, explicit_sid: str | None = None) -> str:
    if isinstance(explicit_sid, str) and explicit_sid.strip():
        return explicit_sid.strip()
    if payload:
        for key in ("session_id", "conversationId", "sessionID"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool) and str(val).strip():
                return str(val).strip()
    return "default"


_WIN_RETRY_ERRS: frozenset[int] = frozenset({5, 32, 33})


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + retried os.replace (Windows AV/indexer safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        for attempt in range(6):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.015 * (attempt + 1))
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if winerr in _WIN_RETRY_ERRS and attempt < 5:
                    time.sleep(0.015 * (attempt + 1))
                    continue
                raise
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _default_session_state(session_id: str = "default") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "started_at": None,
        "ended_at": None,
        "edited_files": [],
        "dirty_since": None,
        "last_receipt_at": None,
        "reminded_at": None,
        "deferred_receipt_reminder": None,
        "optout": False,
        "delivered_ids": [],
        "last_prompt_hash": None,
        "pending_prompt_hash": None,
        "antigravity_checkpoints": 0,
        "antigravity_checkpoint_step": None,
        "scoped_rules_delivered": [],
        "topic_anchor_ids": [],
        "topic_anchor_at": None,
        "missing_receipts_noticed": False,
        "memory_writes": [],
        "handoff_delivered": False,
        "memory_nudged": False,
    }


def _normalize_session_state(raw: Any, session_id: str) -> dict[str, Any]:
    base = _default_session_state(session_id)
    if not isinstance(raw, dict):
        return base

    def _opt_float(v: Any) -> float | None:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return None

    def _opt_int(v: Any) -> int | None:
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            return int(v)
        return None

    def _opt_str(v: Any) -> str | None:
        if isinstance(v, str) and v.strip():
            return v.strip()
        return None

    def _str_list(v: Any, limit: int) -> list[str]:
        if not isinstance(v, list):
            return []
        out: list[str] = []
        for item in v:
            if isinstance(item, str) and item.strip() and item.strip() not in out:
                out.append(item.strip())
        return out[-limit:]

    sid_val = raw.get("session_id")
    base["session_id"] = str(sid_val).strip() if isinstance(sid_val, str) and sid_val.strip() else session_id
    base["started_at"] = _opt_float(raw.get("started_at"))
    base["ended_at"] = _opt_float(raw.get("ended_at"))
    base["edited_files"] = _str_list(raw.get("edited_files"), _MAX_SESSION_TOUCHED_FILES)
    base["dirty_since"] = _opt_float(raw.get("dirty_since"))
    base["last_receipt_at"] = _opt_float(raw.get("last_receipt_at"))
    base["reminded_at"] = _opt_float(raw.get("reminded_at"))
    base["deferred_receipt_reminder"] = _opt_str(raw.get("deferred_receipt_reminder"))
    base["optout"] = bool(raw.get("optout", False))
    base["delivered_ids"] = _str_list(raw.get("delivered_ids"), _MAX_DELIVERED_IDS)
    base["last_prompt_hash"] = _opt_str(raw.get("last_prompt_hash"))
    base["pending_prompt_hash"] = _opt_str(raw.get("pending_prompt_hash"))
    ag_cp = raw.get("antigravity_checkpoints")
    base["antigravity_checkpoints"] = int(ag_cp) if isinstance(ag_cp, int) and not isinstance(ag_cp, bool) and ag_cp >= 0 else 0
    base["antigravity_checkpoint_step"] = _opt_int(raw.get("antigravity_checkpoint_step"))
    base["scoped_rules_delivered"] = _str_list(raw.get("scoped_rules_delivered"), _MAX_DELIVERED_IDS)
    base["topic_anchor_ids"] = _str_list(raw.get("topic_anchor_ids"), 10)
    base["topic_anchor_at"] = _opt_float(raw.get("topic_anchor_at"))
    base["missing_receipts_noticed"] = bool(raw.get("missing_receipts_noticed", False))
    base["memory_writes"] = _str_list(raw.get("memory_writes"), 10)
    base["handoff_delivered"] = bool(raw.get("handoff_delivered", False))
    base["memory_nudged"] = bool(raw.get("memory_nudged", False))
    return base


def _record_missing_receipt(ws: ExoMindWorkspace, session_id: str, *, now_ts: float | None = None) -> int:
    """Append a bounded timestamp to ``session-state/missing-receipts.json`` (7-day rolling window)."""
    now = time.time() if now_ts is None else now_ts
    cutoff = now - _MISSING_RECEIPTS_WINDOW_SECONDS
    path = session_state_dir(ws) / _MISSING_RECEIPTS_FILE
    entries: list[dict[str, Any]] = []
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, list):
                entries = [
                    e
                    for e in raw
                    if isinstance(e, dict)
                    and isinstance(e.get("at"), (int, float))
                    and float(e["at"]) >= cutoff
                ]
        except Exception:
            entries = []
    entries.append({"at": now, "session": hashlib.sha256(session_id.encode("utf-8", "replace")).hexdigest()[:12]})
    entries = entries[-64:]
    try:
        _atomic_write_text(path, json.dumps(entries, ensure_ascii=False, indent=2) + "\n")
    except Exception:
        pass
    return len(entries)


def read_recent_missing_receipts_count(ws: ExoMindWorkspace, *, now_ts: float | None = None) -> int:
    """Count missing-receipt records in the last 7 days (read-only)."""
    now = time.time() if now_ts is None else now_ts
    cutoff = now - _MISSING_RECEIPTS_WINDOW_SECONDS
    path = session_state_dir(ws) / _MISSING_RECEIPTS_FILE
    if not path.is_file():
        return 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list):
            return 0
        return sum(
            1
            for e in raw
            if isinstance(e, dict)
            and isinstance(e.get("at"), (int, float))
            and float(e["at"]) >= cutoff
        )
    except Exception:
        return 0


def _protected_live_sessions(ws: ExoMindWorkspace) -> set[str]:
    """Sessions an UNBOUND closeout must never touch: all live sessions when 2+ run in parallel.

    (With exactly one live session ``resolve_current_session_id`` already bound the closeout to it; with
    none, the legacy sweep of stale dirty state is harmless.)
    """
    try:
        live = {sid for sid in _read_live_sessions(ws) if read_session_state(ws, sid).get("ended_at") is None}
    except Exception:
        return set()
    return live if len(live) >= 2 else set()


def mark_session_receipt_recorded(ws: ExoMindWorkspace, session_id: str | None = None) -> None:
    """Update ``last_receipt_at`` and clear ``dirty_since`` (and deferred reminder) after a receipt is written.

    With a session id only that session is marked. Without one, ``default`` is marked and stale dirty state
    is swept, EXCEPT live parallel sessions (re-gate F1: A's unbound receipt must never mark B receipted).
    """
    now_ts = time.time()
    bound = isinstance(session_id, str) and bool(session_id.strip())
    protected = set() if bound else _protected_live_sessions(ws)
    # N6: a receipt also settles the transient touched-files list of the same session (or an unowned one),
    # so the next SessionStart does not claim "edited without session-end receipt".
    try:
        t_sid = read_session_touched(ws).get("session_id")
        if (not bound and t_sid not in protected) or not t_sid or (bound and t_sid == session_id.strip()):
            clear_session_touched(ws)
    except Exception:
        pass
    if isinstance(session_id, str) and session_id.strip():
        sid = session_id.strip()
        sstate = read_session_state(ws, sid)
        sstate["last_receipt_at"] = now_ts
        sstate["memory_writes"] = []
        sstate["dirty_since"] = None
        sstate["deferred_receipt_reminder"] = None
        write_session_state(ws, sid, sstate)
        return
    # Clear default + any active dirty session state files
    sstate = read_session_state(ws, "default")
    sstate["last_receipt_at"] = now_ts
    sstate["memory_writes"] = []
    sstate["dirty_since"] = None
    sstate["deferred_receipt_reminder"] = None
    write_session_state(ws, "default", sstate)
    state_dir = session_state_dir(ws)
    if state_dir.is_dir():
        for p in state_dir.glob("*.json"):
            if p.name in (_LAST_INJECTION_FILE, _MISSING_RECEIPTS_FILE):
                continue
            try:
                raw_data = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(raw_data, dict) and raw_data.get("dirty_since") is not None:
                    file_sid = str(raw_data.get("session_id") or "default").strip() or "default"
                    if file_sid in protected:
                        continue
                    norm = _normalize_session_state(raw_data, file_sid)
                    norm["last_receipt_at"] = now_ts
                    norm["memory_writes"] = []
                    norm["dirty_since"] = None
                    norm["deferred_receipt_reminder"] = None
                    _atomic_write_text(p, json.dumps(norm, ensure_ascii=False, indent=2) + "\n")
            except Exception:
                pass


def read_session_state(ws: ExoMindWorkspace, session_id: str) -> dict[str, Any]:
    """Read per-session lifecycle state safely (fail-open on missing or corrupt JSON)."""
    sid = (session_id or "default").strip() or "default"
    path = session_state_path(ws, sid)
    if not path.exists():
        return _default_session_state(sid)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return _default_session_state(sid)
    return _normalize_session_state(data, sid)


def _prune_old_session_states(state_dir: Path, *, exclude: Path | None = None) -> None:
    try:
        cutoff = time.time() - _SESSION_STATE_TTL_SECONDS
        for p in state_dir.glob("*.json"):
            if p.name in (_LAST_INJECTION_FILE, _MISSING_RECEIPTS_FILE):
                continue
            if exclude is not None and p == exclude:
                continue
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
            except Exception:
                pass
    except Exception:
        pass


def write_session_state(ws: ExoMindWorkspace, session_id: str, state: dict[str, Any]) -> dict[str, Any]:
    """Persist per-session lifecycle state atomically (fail-open on read-only FS, prunes >7d stale files)."""
    sid = (session_id or "default").strip() or "default"
    norm = _normalize_session_state(state, sid)
    path = session_state_path(ws, sid)
    try:
        _atomic_write_text(path, json.dumps(norm, ensure_ascii=False, indent=2) + "\n")
        _prune_old_session_states(path.parent, exclude=path)
    except Exception:
        pass
    return norm


def truncate_utf8_bytes(
    text: str,
    max_bytes: int = _CODEX_MAX_CONTEXT_BYTES,
    suffix: str = "\n...[truncated]",
) -> str:
    """Truncate text to at most ``max_bytes`` UTF-8 bytes without splitting multi-byte chars."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    if max_bytes <= 0:
        return ""
    suffix_bytes = suffix.encode("utf-8")
    if len(suffix_bytes) >= max_bytes:
        return suffix_bytes[:max_bytes].decode("utf-8", errors="ignore")
    keep_bytes = max_bytes - len(suffix_bytes)
    truncated = raw[:keep_bytes].decode("utf-8", errors="ignore").rstrip()
    result = truncated + suffix
    while len(result.encode("utf-8")) > max_bytes and truncated:
        truncated = truncated[:-1]
        result = truncated + suffix
    return result


def extract_antigravity_prompt(payload: dict[str, Any] | None) -> str:
    """Extract user prompt text from Antigravity PreInvocation / hook payloads."""
    if not payload:
        return ""
    for key in ("prompt", "lastUserInput", "userMessage", "user_prompt", "query"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


_ANTIGRAVITY_TRANSCRIPT_LIMIT = 2 * 1024 * 1024
_ANTIGRAVITY_TRANSCRIPT_HEAD = 64 * 1024
_ANTIGRAVITY_NOTICE_LIMIT = 2000
_ANTIGRAVITY_NOTICE_FILE_LIMIT = 8192
_ANTIGRAVITY_NOTICE_MAX_AGE = 3600


def _is_link_or_reparse(info: os.stat_result) -> bool:
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & reparse)


def _norm_ag_kind(kind: Any) -> str:
    if not isinstance(kind, str):
        return ""
    if kind.startswith("CORTEX_STEP_TYPE_"):
        return kind[len("CORTEX_STEP_TYPE_") :]
    return kind


def _parse_antigravity_steps(raw: bytes, *, start_at_zero: bool = False) -> dict[int, str] | None:
    steps: dict[int, str] = {}
    expected: int | None = 0 if start_at_zero else None
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            return None
        if not isinstance(row, dict):
            return None
        index = row.get("step_index")
        kind = _norm_ag_kind(row.get("type"))
        if type(index) is not int or index < 0 or not kind:
            return None
        if expected is not None and index != expected:
            return None
        steps[index] = kind
        expected = index + 1
    return steps


def _antigravity_transcript_steps(value: Any) -> tuple[dict[int, str], dict[int, str]] | None:
    """Bounded head (64 KB) + tail (2 MB) step-index parser for Antigravity JSONL transcripts."""
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        return None
    path = Path(value.strip())
    if not path.is_absolute() or path.suffix.lower() != ".jsonl" or path.drive.startswith(("\\", "//")):
        return None
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or _is_link_or_reparse(info):
            return None
        flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(os.open(path, flags), "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened):
                return None
            if opened.st_size <= _ANTIGRAVITY_TRANSCRIPT_LIMIT:
                raw = handle.read(_ANTIGRAVITY_TRANSCRIPT_LIMIT + 1)
                if len(raw) > _ANTIGRAVITY_TRANSCRIPT_LIMIT:
                    return None
                steps = _parse_antigravity_steps(raw, start_at_zero=True)
                return (steps, steps) if steps is not None else None
            head_raw = handle.read(_ANTIGRAVITY_TRANSCRIPT_HEAD)
            tail_offset = opened.st_size - _ANTIGRAVITY_TRANSCRIPT_LIMIT
            handle.seek(tail_offset - 1)
            prev = handle.read(1)
            tail_raw = handle.read(_ANTIGRAVITY_TRANSCRIPT_LIMIT + 1)
        if len(tail_raw) > _ANTIGRAVITY_TRANSCRIPT_LIMIT:
            return None
        nl = head_raw.rfind(b"\n")
        head_raw = head_raw[: nl + 1] if nl >= 0 else b""
        if prev != b"\n":
            nl = tail_raw.find(b"\n")
            tail_raw = tail_raw[nl + 1 :] if nl >= 0 else b""
        head = _parse_antigravity_steps(head_raw, start_at_zero=True)
        tail = _parse_antigravity_steps(tail_raw, start_at_zero=False)
        if head is None or tail is None:
            return None
        if head and tail:
            if max(head) > max(tail):
                return None
            for idx, kind in head.items():
                if idx in tail and tail[idx] != kind:
                    return None
        return head, tail
    except (OSError, RuntimeError, ValueError):
        return None


def _read_transcript_tail(payload: dict[str, Any] | None, max_bytes: int = 131_072) -> str:
    """Read the tail of an Antigravity/agent transcript file safely (fail-open)."""
    if not payload:
        return ""
    raw_tp = payload.get("transcriptPath") or payload.get("transcript_path")
    if not isinstance(raw_tp, str) or not raw_tp.strip():
        return ""
    tp = Path(raw_tp.strip())
    if not tp.exists() or not tp.is_file():
        return ""
    try:
        size = tp.stat().st_size
        with tp.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            return fh.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def is_antigravity_nonhuman_turn(payload: dict[str, Any] | None, *, event: str = "PreInvocation") -> bool:
    """Return True for Antigravity subagent/non-human turns (step-indexed head+tail check with legacy fallback)."""
    if not payload:
        return False
    initial = payload.get("initialNumSteps")
    last_input = payload.get("lastUserInput")
    if type(initial) is int and initial >= 0 and isinstance(last_input, str):
        if event == "PreInvocation" and initial == 0:
            return last_input.strip() == ""
        if event == "Stop" and last_input.strip() != "":
            return False
        parsed = _antigravity_transcript_steps(payload.get("transcriptPath"))
        if parsed is not None:
            head, tail = parsed
            if tail and initial <= max(tail) + 1:
                if event == "PreInvocation":
                    step_type = tail.get(initial - 1)
                    if step_type is None:
                        step_type = head.get(initial - 1)
                    return step_type == "PLANNER_RESPONSE"
                if 0 in head and (head is tail or min(tail) <= max(head) + 1):
                    kinds = set(head.values()) | set(tail.values())
                    return "USER_INPUT" not in kinds and "PLANNER_RESPONSE" in kinds
                return False

    # Legacy fallback when initialNumSteps or step_index is absent
    if "lastUserInput" in payload:
        raw_input = payload.get("lastUserInput")
        if isinstance(raw_input, str) and raw_input.strip() == "":
            return True
    tail_str = _read_transcript_tail(payload)
    if tail_str and "PLANNER_RESPONSE" in tail_str and "USER_INPUT" not in tail_str:
        return True
    return False


def detect_antigravity_checkpoint_count(payload: dict[str, Any] | None) -> int:
    """Count Antigravity CHECKPOINT compaction markers in transcriptPath (0 when absent/unreadable)."""
    tail = _read_transcript_tail(payload)
    if not tail:
        return 0
    return len(re.findall(r'"(?:CORTEX_STEP_TYPE_)?CHECKPOINT"', tail))


def detect_antigravity_latest_checkpoint_step(payload: dict[str, Any] | None) -> int | None:
    """Return the highest ``step_index`` of a CHECKPOINT step with ``source in (None, 'SYSTEM')``, or None."""
    if not payload:
        return None
    tail = _read_transcript_tail(payload, max_bytes=_ANTIGRAVITY_TRANSCRIPT_LIMIT)
    if not tail:
        return None
    latest: int | None = None
    for line in reversed(tail.splitlines()):
        if "CHECKPOINT" not in line or not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        if _norm_ag_kind(row.get("type")) != "CHECKPOINT":
            continue
        if row.get("source") not in (None, "SYSTEM"):
            continue
        step = row.get("step_index")
        if type(step) is int and step >= 0 and (latest is None or step > latest):
            latest = step
    return latest


def _antigravity_notice_path_for_dir(state_dir: Path, conversation_id: str) -> Path:
    digest = hashlib.sha256(conversation_id.encode("utf-8", errors="replace")).hexdigest()[:24]
    return state_dir / "antigravity-notices" / f"{digest}.json"


def _antigravity_notice_waiting_fast(
    base_dir: Path | str,
    project_slug: str | None,
    conversation_id: Any,
) -> bool:
    """Stdlib-only ``lstat()`` check for a pending Antigravity post-edit notice BEFORE loading workspace."""
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        return False
    conv = conversation_id.strip()
    digest = hashlib.sha256(conv.encode("utf-8", errors="replace")).hexdigest()[:24]
    try:
        cur = Path(base_dir).resolve()
    except OSError:
        return False
    exomind_dir: Path | None = None
    for parent in (cur, *cur.parents):
        cand = parent / ".exomind"
        if cand.is_dir():
            exomind_dir = cand
            break
    if exomind_dir is None:
        return False
    slug = project_slug
    if not slug:
        active_file = exomind_dir / "active.json"
        if active_file.is_file():
            try:
                active = json.loads(active_file.read_text(encoding="utf-8-sig"))
                if isinstance(active, dict) and isinstance(active.get("active_project"), str):
                    slug = active["active_project"].strip()
            except Exception:
                pass
    if slug:
        p = exomind_dir / slug / "session-state" / "antigravity-notices" / f"{digest}.json"
        try:
            p.lstat()
            return True
        except OSError:
            return False
    # Fallback: check immediate project subdirs if active.json absent
    try:
        for child in exomind_dir.iterdir():
            if child.is_dir():
                p = child / "session-state" / "antigravity-notices" / f"{digest}.json"
                try:
                    p.lstat()
                    return True
                except OSError:
                    continue
    except OSError:
        pass
    return False


def _read_antigravity_notice_file(path: Path, info: os.stat_result) -> str | None:
    if not stat.S_ISREG(info.st_mode) or _is_link_or_reparse(info) or info.st_size > _ANTIGRAVITY_NOTICE_FILE_LIMIT:
        return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened):
            return None
        raw = handle.read(_ANTIGRAVITY_NOTICE_FILE_LIMIT + 1)
    if len(raw) > _ANTIGRAVITY_NOTICE_FILE_LIMIT:
        return None
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    text = data.get("text")
    at = data.get("at")
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(at, (int, float))
        or isinstance(at, bool)
        or not math.isfinite(at)
    ):
        return ""
    now = time.time()
    if now - float(at) > _ANTIGRAVITY_NOTICE_MAX_AGE or float(at) > now + 300:
        return ""
    if len(text) > _ANTIGRAVITY_NOTICE_LIMIT:
        text = text[: _ANTIGRAVITY_NOTICE_LIMIT - 1].rstrip() + "\n"
    elif not text.endswith("\n"):
        text += "\n"
    return text


def queue_antigravity_notice(ws: ExoMindWorkspace, conversation_id: str, text: str) -> None:
    """Queue a bounded, deduplicated post-edit notice for the conversation's next PreInvocation (no-symlink guard)."""
    if not isinstance(conversation_id, str) or not conversation_id.strip() or not isinstance(text, str) or not text.strip():
        return
    path = _antigravity_notice_path_for_dir(session_state_dir(ws), conversation_id.strip())
    folder = path.parent
    try:
        try:
            folder_info = folder.lstat()
        except FileNotFoundError:
            folder.mkdir(parents=True, exist_ok=True)
            folder_info = folder.lstat()
        if _is_link_or_reparse(folder_info) or not stat.S_ISDIR(folder_info.st_mode):
            return
        existing = ""
        try:
            info = path.lstat()
        except FileNotFoundError:
            info = None
        if info is not None:
            if not stat.S_ISREG(info.st_mode) or _is_link_or_reparse(info):
                return
            if info.st_size <= _ANTIGRAVITY_NOTICE_FILE_LIMIT:
                prior = _read_antigravity_notice_file(path, info)
                if prior is None:
                    return
                existing = prior
        lines: list[str] = []
        seen: set[str] = set()
        for chunk in (existing, text):
            for line in chunk.splitlines():
                cleaned = line.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    lines.append(cleaned)
        if not lines:
            return
        combined = "\n".join(lines) + "\n"
        if len(combined) > _ANTIGRAVITY_NOTICE_LIMIT:
            combined = combined[: _ANTIGRAVITY_NOTICE_LIMIT - 1].rstrip() + "\n"
        _atomic_write_text(path, json.dumps({"at": time.time(), "text": combined}, ensure_ascii=False) + "\n")
    except (OSError, ValueError, RuntimeError):
        return


def consume_antigravity_notice(ws: ExoMindWorkspace, conversation_id: str) -> str:
    """Consume and unlink a pending Antigravity post-edit notice at most once (fail-open)."""
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        return ""
    path = _antigravity_notice_path_for_dir(session_state_dir(ws), conversation_id.strip())
    folder = path.parent
    try:
        folder_info = folder.lstat()
        if _is_link_or_reparse(folder_info) or not stat.S_ISDIR(folder_info.st_mode):
            return ""
        info = path.lstat()
        text = _read_antigravity_notice_file(path, info)
        if text is None:
            return ""
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return text
    except (OSError, ValueError, RuntimeError):
        return ""


def hash_prompt_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def is_optout_prompt(text: str) -> bool:
    """Return True when prompt contains `[kaydetme]` or `[no-memory]`."""
    return bool(_OPTOUT_RE.search(text))


def session_touched_path(ws: ExoMindWorkspace) -> Path:
    """Return path to transient per-workspace edited-file tracker (`.exomind/<project>/session-touched.json`)."""
    return ws.workspace_dir / "session-touched.json"


def antigravity_sessions_path(ws: ExoMindWorkspace) -> Path:
    """Return path to transient Antigravity seen-conversation tracker (`.exomind/<project>/.antigravity_sessions.json`)."""
    return ws.workspace_dir / ".antigravity_sessions.json"


def read_antigravity_sessions(ws: ExoMindWorkspace) -> list[str]:
    """Read seen Antigravity conversationIds safely (fail-open on missing/corrupt JSON)."""
    path = antigravity_sessions_path(ws)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    raw_ids: Any = None
    if isinstance(data, list):
        raw_ids = data
    elif isinstance(data, dict):
        raw_ids = data.get("conversation_ids")
        if raw_ids is None:
            raw_ids = data.get("seen")
    if not isinstance(raw_ids, list):
        return []
    seen: list[str] = []
    for item in raw_ids:
        if isinstance(item, str) and item.strip() and item.strip() not in seen:
            seen.append(item.strip())
    return seen[-_MAX_ANTIGRAVITY_SESSIONS:]


def record_antigravity_session(ws: ExoMindWorkspace, conversation_id: str) -> list[str]:
    """Record a seen Antigravity conversationId (bounded to last 100 IDs, fail-open on write errors)."""
    conv_id = conversation_id.strip()
    seen = read_antigravity_sessions(ws)
    if not conv_id:
        return seen
    if conv_id not in seen:
        seen.append(conv_id)
    seen = seen[-_MAX_ANTIGRAVITY_SESSIONS:]
    path = antigravity_sessions_path(ws)
    try:
        payload = {
            "conversation_ids": seen,
            "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    except Exception:
        pass
    return seen


def _normalize_touched_file(ws: ExoMindWorkspace, raw_path: str) -> str | None:
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    p = Path(cleaned)
    root = ws.project_root.resolve()
    try:
        resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
        if not resolved.is_relative_to(root):
            return None
        rel = resolved.relative_to(root).as_posix()
    except Exception:
        return None

    while rel.startswith("./"):
        rel = rel[2:]
    if not rel or rel == ".":
        return None
    parts = [part for part in rel.split("/") if part]
    if ".exomind" in parts:
        return None
    return rel


def read_session_touched(ws: ExoMindWorkspace) -> dict[str, Any]:
    """Read transient touched-files state safely (never raises on missing/corrupt JSON)."""
    path = session_touched_path(ws)
    default = {"session_id": None, "updated_at_utc": None, "files": []}
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default
    if not isinstance(data, dict):
        return default
    raw_files = data.get("files")
    files = [str(f) for f in raw_files if isinstance(f, str) and f.strip()] if isinstance(raw_files, list) else []
    return {
        "session_id": str(data.get("session_id")).strip() if data.get("session_id") else None,
        "updated_at_utc": str(data.get("updated_at_utc")).strip() if data.get("updated_at_utc") else None,
        "files": files[:_MAX_SESSION_TOUCHED_FILES],
    }


def record_session_touched(
    ws: ExoMindWorkspace,
    files: Sequence[str],
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Append repo-relative POSIX file paths (excluding `.exomind/`, deduped, max 50) to `session-touched.json`."""
    state = read_session_touched(ws)
    merged: list[str] = list(state["files"])
    for raw in files:
        if not isinstance(raw, str):
            continue
        norm = _normalize_touched_file(ws, raw)
        if norm and norm not in merged:
            merged.append(norm)
    merged = merged[-_MAX_SESSION_TOUCHED_FILES:]
    new_state = {
        "session_id": (session_id.strip() if isinstance(session_id, str) and session_id.strip() else state["session_id"]),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": merged,
    }
    if merged:
        path = session_touched_path(ws)
        try:
            _atomic_write_text(path, json.dumps(new_state, ensure_ascii=False, indent=2) + "\n")
        except Exception:
            pass
    return new_state


def clear_session_touched(ws: ExoMindWorkspace) -> bool:
    """Remove transient `session-touched.json` after session-end handoff completes."""
    path = session_touched_path(ws)
    if path.exists():
        path.unlink()
        return True
    return False


def resolve_exomind_command(
    *,
    force_python_module: bool = False,
    base_dir: Path | str | None = None,
) -> tuple[str, str, list[str]]:
    """Resolve a portable CLI command string plus structured ``(exe, args)`` for MCP/plugins.

    When ``exomind`` is on PATH (including ``uv tool`` / ``pipx`` shims where
    ``sys.prefix != sys.base_prefix``), returns portable ``"exomind"`` unless the
    active Python environment is strictly a project-local venv inside ``base_dir``.
    """
    exe_path = Path(sys.executable)
    py_exe = str(exe_path.parent.resolve() / exe_path.name) if exe_path.name else str(exe_path.resolve())
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    in_project_venv = False
    if in_venv and base_dir is not None:
        try:
            prefix_path = Path(sys.prefix).resolve()
            root_path = Path(base_dir).resolve()
            in_project_venv = prefix_path.is_relative_to(root_path)
        except Exception:
            in_project_venv = False
    global_bin = shutil.which("exomind")

    if not force_python_module and not in_project_venv and global_bin is not None:
        return "exomind", py_exe, ["-m", "exomind"]

    cli_cmd = f'"{py_exe}" -m exomind'
    return cli_cmd, py_exe, ["-m", "exomind"]


def _strip_md_for_prompt(text: str, *, strip_superseded: bool = False) -> str:
    """Strip Obsidian YAML frontmatter, navigation link footers, and redundant top-level H1."""
    cleaned = _FRONTMATTER_RE.sub("", text).strip()
    if strip_superseded:
        cleaned = _SUPERSEDED_SECTION_RE.sub("", cleaned).strip()
    cleaned = _LINKS_TAIL_RE.sub("", cleaned).strip()
    # Drop redundant top-level H1 heading because session-start adds `### <Section Title>`
    # Drop ExoMind's own Rules.md metadata comments (`<!-- exomind: expires_at=...; paths=... -->`)
    lines = [ln for ln in cleaned.splitlines() if not is_rule_meta_comment(ln)]
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def _truncate_at_boundary(tok: TiktokenCounter, text: str, max_tokens: int) -> str:
    """Truncate text to ``max_tokens`` without slicing mid-word at a BPE boundary."""
    if max_tokens <= 0 or not text:
        return ""
    snippet = tok.truncate(text, max_tokens)
    if len(snippet) >= len(text):
        return snippet
    # Snap back to the last newline or whitespace so we never leave truncated half-words like `## Bağl`
    cut_nl = snippet.rfind("\n")
    cut_ws = max(snippet.rfind(" "), snippet.rfind("\t"))
    best_cut = cut_nl if cut_nl >= int(len(snippet) * 0.5) else cut_ws
    if best_cut >= int(len(snippet) * 0.4):
        return snippet[:best_cut].rstrip()
    return snippet.rstrip()


def _upsert_marked_block(path: Path, block: str) -> str:
    """Idempotently insert or replace a marked block inside a text/markdown file without clobbering user content."""
    marked = f"{_MARKER_START}\n{block.strip()}\n{_MARKER_END}"
    if path.exists():
        content = path.read_text(encoding="utf-8")
        pattern = re.compile(rf"(?ms){re.escape(_MARKER_START)}.*?{re.escape(_MARKER_END)}")
        if pattern.search(content):
            new_content = pattern.sub(lambda _m: marked, content, count=1)
            status = "updated"
        else:
            new_content = content.rstrip() + "\n\n" + marked + "\n"
            status = "appended"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        new_content = marked + "\n"
        status = "created"
    path.write_text(new_content, encoding="utf-8")
    return status


def _remove_marked_block(path: Path) -> str:
    """Remove only the ExoMind marked block from a file, preserving all other user content."""
    if not path.exists():
        return "not_found"
    content = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"(?ms)\n*{re.escape(_MARKER_START)}.*?{re.escape(_MARKER_END)}\n*")
    if not pattern.search(content):
        return "unchanged"
    remaining = pattern.sub("\n\n", content).strip()
    if remaining:
        path.write_text(remaining + "\n", encoding="utf-8")
        return "cleaned"
    path.unlink()
    return "removed"


def parse_hook_stdin(raw_stdin: str | None) -> dict[str, Any]:
    """Safely parse Claude Code / Codex / Cursor JSON hook payloads from stdin (UTF-8 BOM tolerant).

    Returns an empty dict on empty or malformed input (never crashes).
    """
    if not raw_stdin:
        return {}
    cleaned = raw_stdin.lstrip("\ufeff").strip()
    if not cleaned:
        return {}
    try:
        data = json.loads(cleaned)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def extract_from_transcript(transcript_path: Path | str, *, redact: bool = False) -> dict[str, Any]:
    """Extract a concise summary and touched file paths from a Claude Code / Codex JSONL or JSON transcript."""
    path = Path(transcript_path)
    if not path.exists() or not path.is_file():
        return {"summary": "", "files": []}

    raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_text:
        return {"summary": "", "files": []}

    records: list[dict[str, Any]] = []
    if raw_text.startswith("["):
        try:
            loaded = json.loads(raw_text)
            if isinstance(loaded, list):
                records = [r for r in loaded if isinstance(r, dict)]
        except Exception:
            records = []
    else:
        for line in raw_text.splitlines()[-80:]:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except Exception:
                continue

    last_assistant_text = ""
    last_user_text = ""
    touched_files: list[str] = []
    memory_writes: list[str] = []
    user_topics: list[str] = []
    assistant_texts: list[str] = []

    def redact_text(text: str) -> str:
        if redact:
            from exomind.portable import redact_secrets

            return redact_secrets(text)[0]
        return text

    def _extract_text_and_files(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block.strip())
                elif isinstance(block, dict):
                    btype = block.get("type", "")
                    if btype == "text" and isinstance(block.get("text"), str):
                        parts.append(block["text"].strip())
                    elif btype == "tool_use" and isinstance(block.get("input"), dict):
                        inp = block["input"]
                        mem = detect_memory_write({"tool_name": block.get("name") or "", "tool_input": inp})
                        if mem is not None:
                            memory_writes.append(redact_text(mem)[:100] or "memory card")
                        tname = str(block.get("name") or "").strip().lower()
                        if tname and tname not in _EDIT_TOOL_NAMES:
                            continue  # N6: Read/Grep/Glob paths are not edits and never become Refs
                        for key in ("file_path", "path", "TargetFile", "filename"):
                            val = inp.get(key)
                            if isinstance(val, str) and val.strip() and val.strip() not in touched_files:
                                touched_files.append(val.strip())
            return " ".join(p for p in parts if p)
        return ""

    substantive_assistant = ""
    substantive_user = ""
    for rec in records:
        # B3: Claude writes non-conversation records (api-request-blob, attachment, system ...) whose inner
        # message still says role=user; only real user/assistant turns are conversation.
        rtype = str(rec.get("type") or "").strip().lower()
        if rtype and rtype not in _TRANSCRIPT_TURN_TYPES:
            continue
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        role = str(msg.get("role") or rec.get("type") or "").lower()
        content = msg.get("content") or rec.get("text") or rec.get("summary") or ""
        if isinstance(content, list) and any(isinstance(b_, dict) and b_.get("type") == "tool_result" for b_ in content):
            # text next to a tool_result ("Tool loaded.") is harness plumbing, not the user speaking
            _extract_text_and_files([b_ for b_ in content if isinstance(b_, dict) and b_.get("type") == "tool_use"])
            continue
        txt = _extract_text_and_files(content)
        if not txt:
            continue
        txt = redact_text(_SYSTEM_REMINDER_BLOCK_RE.sub(" ", txt))
        compact = re.sub(r"\s+", " ", txt).strip()
        if not compact or _TOOL_LOADED_RE.match(compact):
            continue
        if role in ("assistant", "model"):
            last_assistant_text = compact
            # G1: only an assistant turn that ANSWERS a substantive user turn counts (no small talk)
            if substantive_user and _is_substantive_turn_text(compact, min_tokens=4):
                substantive_assistant = compact
                assistant_texts.append(compact)
        elif role == "user":
            last_user_text = compact
            if _is_substantive_turn_text(compact, min_tokens=2) and not _is_recap_text(compact):
                substantive_user = compact
                user_topics.append(compact)

    def _clip(s: str) -> str:
        return s[:237].rstrip() + "..." if len(s) > 240 else s

    chosen = _clip(last_assistant_text or last_user_text)
    # Passive SessionEnd capture: the last *meaningful* assistant turn of a session that had a real user turn
    substantive = _clip(substantive_assistant) if substantive_user and substantive_assistant else ""
    if substantive and user_topics:
        # N2: summarise the ask AND the answer, not just the tail of the last reply
        ask = user_topics[0] if len(user_topics[0]) <= 90 else user_topics[0][:87].rstrip() + "..."
        ans = substantive_assistant if len(substantive_assistant) <= 150 else substantive_assistant[:147].rstrip() + "..."
        substantive = f"{ask} → {ans}"
    return {
        "summary": chosen,
        "files": touched_files[:20],
        "substantive_summary": substantive,
        "memory_writes": list(dict.fromkeys(memory_writes))[-10:],
        "user_topics": user_topics[-6:] if substantive else [],
        "user_turns": len(user_topics),
        "decisions": _extract_decision_sentences([*user_topics, *assistant_texts]) if substantive else [],
    }


_TRANSCRIPT_TURN_TYPES: frozenset[str] = frozenset({"user", "assistant", "model", "message", "human", "ai"})
_SYSTEM_REMINDER_BLOCK_RE = re.compile(r"<system-reminder>.*?(?:</system-reminder>|\Z)", re.IGNORECASE | re.DOTALL)
_TOOL_LOADED_RE = re.compile(r"^\s*(?:tool\s+loaded\.?|\[request interrupted by user[^\]]*\])\s*$", re.IGNORECASE)

_EDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "edit", "write", "multiedit", "notebookedit", "write_file", "edit_file", "replace_file_content",
        "multi_replace_file_content", "write_to_file", "apply_patch", "code_action", "str_replace_editor",
        "create_file",
    }
)
_RECAP_FOLDED_RE = re.compile(
    r"\b(?:acik\s+(?:konu|konular|konulari|is|isler|isleri)|ozet(?:le|ler)?|recap|status|durum(?:u|umuz)?|"
    r"open\s+(?:threads|topics|items)|what'?s\s+open|neler\s+var|ne\s+durumda(?:yiz)?)\b",
    re.IGNORECASE,
)
_DECISION_FOLDED_RE = re.compile(
    r"(?:\bkarar\s*(?::|verdik|verildi|kesinlesti|aldik)|\bsectik\b|\bsecildi\b|\bkullanacagiz\b|"
    r"\bkullaniyoruz\b|\bgidecegiz\b|\bgecildi\b|\bgecilecek\b|\bertelendi\b|\bdecided\b|"
    r"\bwe(?:'ll|\s+will)\s+use\b|\bgoing\s+with\b|\bwe\s+chose\b|\bswitch(?:ed)?\s+to\b)",
    re.IGNORECASE,
)


_SUGGESTION_FOLDED_RE = re.compile(
    r"\boner(?:ildi|ilir|iyorum|iyoruz|ebilirim|isi|eririm|ilen)\b|\bsuggest(?:ed|s)?\b|\brecommend(?:ed|s)?\b"
    r"|\bcould\s+use\b|\bmight\s+use\b",
    re.IGNORECASE,
)


def _is_recap_text(text: str) -> bool:
    """True when a user turn only asks for a recap / continuity ("nerede kalmıştık, açık konular neler?")."""
    if not text:
        return False
    folded = _fold_tr(strip_voice_note(text))
    if not (_CONTINUITY_FOLDED_RE.search(folded) or _RECAP_FOLDED_RE.search(folded)):
        return False
    residual = _RECAP_FOLDED_RE.sub(" ", _CONTINUITY_FOLDED_RE.sub(" ", folded))
    rest = [
        t
        for t in extract_substantive_topic_tokens(residual)
        if t not in _CONTINUITY_META_WORDS and t not in _SMALL_TALK_WORDS and t not in {"neler", "ne", "var"}
    ]
    return not rest


def _extract_decision_sentences(texts: Sequence[str], *, limit: int = 3) -> list[str]:
    """Sentences that state a decision ("HiveMQ Cloud kullanacağız", "we decided ...")."""
    out: list[str] = []
    for txt in texts:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", txt or ""):
            s = sent.strip()
            fs = _fold_tr(s)
            if _SUGGESTION_FOLDED_RE.search(fs) and not re.search(r"\bkarar\b|\bdecided\b", fs):
                continue  # re-gate N5: "önerildi / önerilir / öneriyorum" is a suggestion, not a decision
            if 12 <= len(s) and _DECISION_FOLDED_RE.search(fs):
                s = s if len(s) <= 160 else s[:157].rstrip() + "..."
                if s not in out:
                    out.append(s)
            if len(out) >= limit:
                return out
    return out


def _topic_title(user_texts: Sequence[str], names: Sequence[str] = (), *, max_words: int = 4) -> str:
    """Handoff title from the user's substantive topic words (no greetings, no addressing by name)."""
    name_tokens = {t for n in names for t in _WORD_ASCII_RE.findall(_fold_tr(str(n or ""))) if len(t) >= 2}
    for txt in user_texts:
        topics = set(extract_substantive_topic_tokens(txt))
        picked: list[str] = []
        for w in re.findall(r"[^\s,.;:!?()\[\]\"'`]+", txt):
            f = _fold_tr(w)
            fw = "".join(_WORD_ASCII_RE.findall(f))
            if fw in topics and fw not in _SMALL_TALK_WORDS and fw not in name_tokens:
                picked.append(w)
            if len(picked) >= max_words:
                break
        if picked:
            return " ".join(picked)[:44]
    return ""


def _is_substantive_turn_text(text: str, *, min_tokens: int) -> bool:
    """True for real conversation content (not synthetic envelopes, slash commands, acks or greetings)."""
    if not text or _SYNTHETIC_PROMPT_RE.search(text) or text.lstrip().startswith("/"):
        return False
    if _TRIVIAL_PROMPT_RE.match(text.strip()):
        return False
    if len(text.strip()) < (40 if min_tokens >= 4 else 8):
        return False
    toks = [t for t in extract_substantive_topic_tokens(text) if t not in _SMALL_TALK_WORDS]
    return len(toks) >= min_tokens


# G1: greetings / pleasantries (TR + EN, ASCII-folded) never make a session "meaningful"
_SMALL_TALK_WORDS: frozenset[str] = frozenset(
    {
        "selam", "selamlar", "merhaba", "merhabalar", "nasilsin", "nasilsiniz", "naber", "nbr", "iyiyim",
        "iyi", "iyidir", "sagol", "sagolun", "sagolasin", "tesekkur", "tesekkurler", "tesekkurederim",
        "ederim", "gorusuruz", "gorusmek", "uzere", "gunaydin", "geceler", "gunler", "aksamlar", "kendine",
        "dilerim", "sevindim", "guzel", "harika", "super", "olabilirim", "yardimci", "hos", "geldin",
        "bugun", "nasil", "sen", "siz", "senin", "bende", "fena", "degilim", "keyifler", "rica",
        "hello", "hi", "hey", "how", "doing", "today", "thanks", "thank", "great", "good", "fine",
        "wonderful", "day", "see", "later", "bye", "goodbye", "asking", "morning", "night", "nice",
        "welcome", "help", "glad", "have", "what", "can", "assist", "anything", "else", "doing", "well",
        "too", "hear", "pleasure", "cheers", "soon", "take", "care",
    }
)


RULES_SECTION_TITLE = "Invariant Rules (M_rule, omega=5.0)"
_RULE_INDEX_MAX_CHARS = 600
_MIN_SECTION_CHARS = 120
_LAST_INJECTION_FILE = "last-injection.json"


def _rule_priority_key(card: MemoryCard) -> tuple[float, float, str]:
    """Highest omega first, then newest first (Rules.md itself is rendered oldest-first)."""
    rp = card.rule_prop
    omega = float(rp.omega) if rp is not None else float(card.omega)
    created = float(rp.created_ts_hours) if rp is not None else float(card.created_ts_hours)
    return (-omega, -created, card.card_id)


def collect_live_rules(
    ws: ExoMindWorkspace, *, now_dt: datetime | None = None
) -> tuple[list[MemoryCard], list[MemoryCard]]:
    """Return ``(global_rules, path_scoped_rules)``: active, unexpired RULE cards in priority order."""
    try:
        cards = ws.sqlite_store.get_causal_cards(
            dialogue_id=ws.dialogue_id,
            query_ts_hours=1e12,
            query_turn_index=10**9,
            tiers=[MemoryTier.RULE],
            active_rules_only=True,
        )
    except Exception:
        return [], []
    seen: set[str] = set()
    live: list[MemoryCard] = []
    for c in sorted(cards, key=_rule_priority_key):
        if not _is_card_active(c) or is_card_expired(c, now_dt=now_dt):
            continue
        key = re.sub(r"\s+", " ", _card_raw_rule_text(c)).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        live.append(c)
    scoped = [c for c in live if card_path_globs(c)]
    global_rules = [c for c in live if not card_path_globs(c)]
    return global_rules, scoped


def _reconcile_from_markdown(ws: ExoMindWorkspace) -> dict[str, Any] | None:
    """Fail-open, mtime-gated Markdown -> SQLite reconcile (git-synced vaults: memory.sqlite is per machine)."""
    try:
        from exomind.doctor import reconcile_markdown_if_changed

        return reconcile_markdown_if_changed(ws)
    except Exception as exc:  # pragma: no cover - never block a hook
        return {"skipped": f"error:{type(exc).__name__}"}


def _db_rule_row_count(ws: ExoMindWorkspace) -> int:
    """Number of RULE rows (any state) in SQLite; ``-1`` when the DB cannot be read."""
    try:
        return len(
            ws.sqlite_store.get_causal_cards(
                dialogue_id=ws.dialogue_id, query_ts_hours=1e12, query_turn_index=10**9, tiers=[MemoryTier.RULE]
            )
        )
    except Exception:
        return -1


def _rules_md_bullets(ws: ExoMindWorkspace, *, now_dt: datetime | None = None) -> list[str]:
    """Fallback for an empty/unreadable SQLite: active, unexpired, unscoped `- ` bullets from Rules.md.

    Expiry and path scopes come from the ``<!-- exomind: ... -->`` comment written under each bullet.
    """
    if not ws.rules_path.exists():
        return []
    raw = _FRONTMATTER_RE.sub("", ws.rules_path.read_text(encoding="utf-8", errors="replace"))
    raw = _SUPERSEDED_SECTION_RE.sub("", raw)
    items: list[str] = []
    pending: str | None = None

    def _flush(meta: dict[str, Any] | None) -> None:
        nonlocal pending
        if pending is None:
            return
        if meta is not None:
            exp = meta.get("expires_at")
            stub = MemoryCard(card_id="md", dialogue_id="", tier=MemoryTier.RULE, text="", token_count=0,
                              created_ts_hours=0.0, last_access_ts_hours=0.0, metadata={"expires_at": exp})
            if (exp and is_card_expired(stub, now_dt=now_dt)) or meta.get("paths"):
                pending = None
                return
        items.append(pending)
        pending = None

    for line in raw.splitlines():
        meta = parse_rule_meta_comment(line)
        if meta is not None:
            _flush(meta)
            continue
        s = line.strip()
        if s.startswith("- "):
            _flush(None)
            pending = s[2:].strip() or None
    _flush(None)
    return [i for i in reversed(items) if i]


def _rule_index_label(text: str, max_words: int = 7) -> str:
    words = text.split()
    label = " ".join(words[:max_words])
    return label + ("…" if len(words) > max_words else "")


def render_rule_lane(
    tok: TiktokenCounter,
    rule_texts: Sequence[str],
    *,
    char_budget: int,
    token_lane: int | None = None,
    title: str = RULES_SECTION_TITLE,
) -> dict[str, Any]:
    """Render rules in full (priority order) within ``char_budget`` chars and optional ``token_lane``.

    Overflow rules collapse into one compact index line plus ``[+N more rules: exomind list --tier rule]``.
    """
    lines = ["- " + re.sub(r"\s+", " ", t).strip() for t in rule_texts if t and t.strip()]
    empty = {"block": "", "total": len(lines), "full": 0, "indexed": 0, "tokens": 0, "truncated": False}
    if not lines:
        return empty
    header = f"### {title}\n"
    if char_budget <= len(header) + 40:
        # No room for even one rule: still emit the overflow pointer so the lane never vanishes silently
        more_only = f"[+{len(lines)} more rules: exomind list --tier rule]"
        return {
            "block": more_only,
            "total": len(lines),
            "full": 0,
            "indexed": len(lines),
            "tokens": tok.count_tokens(more_only),
            "truncated": True,
        }

    def _fits(chosen: list[str], reserve: int) -> bool:
        body = "\n".join(chosen)
        if len(header) + len(body) + reserve > char_budget:
            return False
        return token_lane is None or tok.count_tokens(body) <= token_lane

    if _fits(lines, 0):
        block = header + "\n".join(lines)
        return {
            "block": block,
            "total": len(lines),
            "full": len(lines),
            "indexed": 0,
            "tokens": tok.count_tokens(block),
            "truncated": False,
        }

    reserve = min(_RULE_INDEX_MAX_CHARS, max(80, char_budget // 6)) + 60
    full: list[str] = []
    for ln in lines:
        if _fits([*full, ln], reserve):
            full.append(ln)
        else:
            break
    rest = lines[len(full):]
    more = f"[+{len(rest)} more rules: exomind list --tier rule]"
    index_room = max(0, char_budget - len(header) - len("\n".join(full)) - len(more) - 16)
    labels: list[str] = []
    used = 0
    for ln in rest:
        lbl = _rule_index_label(ln[2:])
        add = len(lbl) + (3 if labels else 0)
        if used + add > min(index_room, _RULE_INDEX_MAX_CHARS):
            break
        labels.append(lbl)
        used += add
    tail: list[str] = []
    if labels:
        tail.append("- Index: " + " · ".join(labels))
    tail.append(more)
    block = header + "\n".join([*full, *tail])
    return {
        "block": block,
        "total": len(lines),
        "full": len(full),
        "indexed": len(rest),
        "tokens": tok.count_tokens(block),
        "truncated": True,
    }


def _truncate_with_marker(
    tok: TiktokenCounter, text: str, max_tokens: int, *, hint: str = ""
) -> tuple[str, int]:
    """Token-truncate at a boundary and append a visible ``[+N more lines truncated: hint]`` marker.

    Returns ``(snippet, omitted_lines)``; ``omitted_lines == 0`` means nothing was cut.
    """
    if max_tokens <= 0 or not text:
        return "", (len(text.splitlines()) if text else 0)
    if tok.count_tokens(text) <= max_tokens:
        return text, 0
    marker_probe = f"\n[+999 more lines truncated{': ' + hint if hint else ''}]"
    body_budget = max(1, max_tokens - tok.count_tokens(marker_probe))
    snippet = _truncate_at_boundary(tok, text, body_budget)
    total_lines = len(text.splitlines())
    kept_lines = len(snippet.splitlines()) if snippet else 0
    omitted = max(1, total_lines - kept_lines)
    unit = "line" if omitted == 1 else "lines"
    marker = f"[+{omitted} more {unit} truncated{': ' + hint if hint else ''}]"
    return ((snippet + "\n" + marker) if snippet else marker), omitted


def _truncate_chars_with_marker(text: str, max_chars: int, *, hint: str = "") -> tuple[str, int]:
    """Character-ceiling variant of :func:`_truncate_with_marker` (snaps to a line/word boundary)."""
    if len(text) <= max_chars:
        return text, 0
    marker_room = 48 + len(hint)
    keep = max(0, max_chars - marker_room)
    cut = text[:keep]
    nl = cut.rfind("\n")
    if nl >= int(keep * 0.5):
        cut = cut[:nl]
    else:
        ws_cut = cut.rfind(" ")
        if ws_cut >= int(keep * 0.4):
            cut = cut[:ws_cut]
    cut = cut.rstrip()
    omitted = max(1, len(text.splitlines()) - len(cut.splitlines()))
    unit = "line" if omitted == 1 else "lines"
    marker = f"[+{omitted} more {unit} truncated{': ' + hint if hint else ''}]"
    return ((cut + "\n" + marker) if cut else marker), omitted


def render_open_threads_compact(ws: ExoMindWorkspace, *, state_chars: int = 110) -> tuple[str, int]:
    """Render open threads as one compact line each (title + state), newest first."""
    if not ws.threads_path.exists():
        return "", 0
    items = [t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8", errors="replace")) if t.section == "open"]
    if not items:
        return "", 0
    items.sort(key=lambda t: (t.updated or ""), reverse=True)
    lines: list[str] = []
    for t in items:
        state = re.sub(r"\s+", " ", t.state or t.next_step or "").strip()
        if len(state) > state_chars:
            state = state[: state_chars - 1].rstrip() + "…"
        date_part = f" ({t.updated})" if t.updated else ""
        lines.append(f"- **{t.title}**{date_part}" + (f": {state}" if state else ""))
    return "\n".join(lines), len(items)


def _write_last_injection(ws: ExoMindWorkspace, report: dict[str, Any]) -> None:
    try:
        _atomic_write_text(
            session_state_dir(ws) / _LAST_INJECTION_FILE,
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        )
    except Exception:
        pass


def read_last_injection(ws: ExoMindWorkspace) -> dict[str, Any] | None:
    """Return the last session-start/pre-compact injection report (rules shown, truncated sections)."""
    path = session_state_dir(ws) / _LAST_INJECTION_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


class _ContextAssembler:
    """Assemble hook context: header + uncapped rule lane + token-budgeted dynamic sections under a char ceiling."""

    def __init__(self, tok: TiktokenCounter, *, budget: int, char_ceiling: int, header_chars: int) -> None:
        self.tok = tok
        self.budget = budget
        self.char_ceiling = char_ceiling
        self.sections: list[str] = []
        self.used_tokens = 0
        self.rule_tokens = 0
        self.chars = header_chars + 2
        self.truncated: list[dict[str, Any]] = []

    def remaining_chars(self) -> int:
        return self.char_ceiling - self.chars - 2

    def add_rules(self, lane: dict[str, Any]) -> None:
        if lane["block"]:
            self.sections.append(lane["block"])
            self.rule_tokens = int(lane["tokens"])
            self.chars += len(lane["block"]) + 2
        if lane["truncated"]:
            self.truncated.append(
                {"section": "rules", "reason": "char_ceiling_or_rule_lane", "omitted": int(lane["indexed"])}
            )

    def add(self, key: str, title: str, body: str, max_section_tokens: int, *, hint: str = "") -> None:
        cleaned = body.strip()
        if not cleaned:
            return
        remaining = self.budget - self.used_tokens
        if remaining <= 16:
            self.truncated.append({"section": key, "reason": "token_budget", "omitted": len(cleaned.splitlines())})
            return
        cap = min(remaining, max_section_tokens)
        header = f"### {title}\n"
        body_budget = max(0, cap - self.tok.count_tokens(header))
        if body_budget <= 0:
            return
        snippet, omitted = _truncate_with_marker(self.tok, cleaned, body_budget, hint=hint)
        reason = "token_budget" if omitted else ""
        room = self.remaining_chars() - len(header)
        if room < _MIN_SECTION_CHARS:
            self.truncated.append({"section": key, "reason": "char_ceiling", "omitted": len(cleaned.splitlines())})
            return
        if len(snippet) > room:
            snippet, extra = _truncate_chars_with_marker(snippet, room, hint=hint)
            omitted = max(omitted, extra)
            reason = "char_ceiling"
        if not snippet:
            return
        block = header + snippet
        self.sections.append(block)
        self.used_tokens += self.tok.count_tokens(block)
        self.chars += len(block) + 2
        if omitted:
            self.truncated.append({"section": key, "reason": reason, "omitted": omitted})


def run_session_start(
    ws: ExoMindWorkspace,
    *,
    query: str = "",
    budget: int = 1000,
    stdin_payload: dict[str, Any] | None = None,
    char_ceiling: int | None = None,
) -> dict[str, Any]:
    """Emit the session-start context block.

    The active rule lane (unscoped, unexpired RULE cards, highest-priority/newest first) is emitted IN FULL
    on top of the dynamic ``budget`` (Core, latest handoff, open threads, MCDM recall share ``budget``).
    ``profile.rule_lane_tokens`` (default ``None`` = unlimited) optionally caps the lane. The whole output
    stays under ``char_ceiling`` (default :data:`HOOK_CONTEXT_CHAR_CEILING`); overflow rules collapse into a
    compact index line and cut sections carry a visible ``[+N more … truncated]`` marker.
    ``budget=0`` disables injection entirely.
    """
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")

    payload = stdin_payload or {}
    effective_query = strip_private(
        strip_voice_note(query.strip() or str(payload.get("query") or payload.get("prompt") or "").strip())
    )
    ceiling = int(char_ceiling) if char_ceiling is not None else HOOK_CONTEXT_CHAR_CEILING

    tok = TiktokenCounter("cl100k_base")
    started_mono = time.monotonic()

    explicit_sid = _resolve_session_id(payload) if any(
        payload.get(k) is not None and not isinstance(payload.get(k), bool) and str(payload.get(k)).strip()
        for k in ("session_id", "conversationId", "sessionID")
    ) else None

    # Passive advisory signals (header-only; never steal from M_rule or Core Identity budgets)
    hygiene_info = measure_continuity_hygiene(ws)
    update_info = get_cached_update_status(ws.project_root)

    is_compact = str(payload.get("source") or "").strip().lower() == "compact"
    hygiene_notice: str | None = hygiene_info["notice"] if budget > 0 else None
    update_notice: str | None = update_info.get("notice") if budget > 0 else None
    compact_notice: str | None = (
        "[Compacted session: re-injected ExoMind Rules & Active Threads]"
        if (budget > 0 and is_compact)
        else None
    )
    prior_state = read_session_touched(ws)
    prior_touched = prior_state.get("files", [])
    prior_sid = prior_state.get("session_id")
    if prior_touched and prior_sid:
        p_state = read_session_state(ws, prior_sid)
        if p_state.get("dirty_since") is None and p_state.get("last_receipt_at") is not None:
            prior_touched = []  # N6: that session did record a receipt
    prior_touched_notice: str | None = (
        f"[Notice] Prior session edited {len(prior_touched)} file(s) without session-end receipt."
        if (budget > 0 and prior_touched)
        else None
    )
    missing_receipts_notice: str | None = None
    if budget > 0:
        recent_missing = read_recent_missing_receipts_count(ws)
        if recent_missing > 0:
            sstate_chk = read_session_state(ws, explicit_sid or "default")
            if not sstate_chk.get("missing_receipts_noticed"):
                missing_receipts_notice = (
                    f"[Notice] {recent_missing} prior session(s) in the last 7 days ended after edits without a receipt; "
                    "check Last-Session.md/Threads.md for unfinished work."
                )
                sstate_chk["missing_receipts_noticed"] = True
                write_session_state(ws, explicit_sid or "default", sstate_chk)

    notice_lines = [
        n
        for n in (compact_notice, prior_touched_notice, missing_receipts_notice, hygiene_notice, update_notice)
        if n
    ]
    header_reserve = 160 + sum(len(n) + 1 for n in notice_lines)

    asm = _ContextAssembler(tok, budget=budget, char_ceiling=ceiling, header_chars=header_reserve)
    lane_info: dict[str, Any] = {"total": 0, "full": 0, "indexed": 0, "tokens": 0, "truncated": False}
    scoped_count = 0
    recalled_items: list[dict[str, Any]] = []
    handoff_injected = False
    reconciled = _reconcile_from_markdown(ws) if budget > 0 else None

    raw_cwd = payload.get("cwd")
    if not raw_cwd and isinstance(payload.get("workspacePaths"), list) and payload["workspacePaths"]:
        raw_cwd = payload["workspacePaths"][0]
    active_project = resolve_active_project_name(
        ws,
        cwd=raw_cwd if isinstance(raw_cwd, str) and raw_cwd.strip() else None,
        query=effective_query,
        explicit_project=payload.get("project") if isinstance(payload.get("project"), str) else None,
    )

    if budget > 0:
        # 1. Rule lane (uncapped by default, additive on top of the dynamic budget; project-scoped filtered)
        global_rules, scoped_rules = collect_live_rules(ws)
        scoped_count = len(scoped_rules)
        filtered_rules = filter_rules_for_project(global_rules, active_project)
        rule_texts = [_card_raw_rule_text(c) for c in filtered_rules]
        if not rule_texts and _db_rule_row_count(ws) <= 0:
            rule_texts = _rules_md_bullets(ws)
        lane_info = render_rule_lane(
            tok,
            rule_texts,
            char_budget=asm.remaining_chars(),
            token_lane=resolve_rule_lane_tokens(ws.profile),
        )
        asm.add_rules(lane_info)

        # 2. Core Identity Anchor (frontmatter & Obsidian links stripped so nothing truncates mid-word)
        if ws.core_path.exists():
            core_body = _strip_md_for_prompt(ws.core_path.read_text(encoding="utf-8-sig"))
            asm.add("core", "Core Identity", core_body, 220, hint="read Core.md")

        # 2b. Active Goals (E4: wizard goals were collected but never injected); open items only
        goals_body = _render_open_goals(ws)
        if goals_body:
            asm.add("goals", "Active Goals", goals_body, _GOALS_TOKEN_BUDGET, hint="read Goals.md")

        # 3. Latest Last-Session Handoff Card (+ post-compaction own handoff card recovery)
        if ws.last_session_path.exists():
            _, cards = _split_session_cards(ws.last_session_path.read_text(encoding="utf-8-sig"))
            if cards:
                if not is_compact and len(cards) > 1 and _is_memory_only_handoff(cards[0][1]):
                    # G6: an auto "Session stored N memory item(s)" card stays compact and never displaces
                    # the last meaningful handoff, which keeps the full handoff budget.
                    asm.add(
                        "handoff", "Latest Session Handoff (memory writes only)",
                        _live_handoff_body(ws, cards[0][1]), 60, hint="read Last-Session.md",
                    )
                    asm.add(
                        "prev_handoff", "Latest Meaningful Handoff", _live_handoff_body(ws, cards[1][1]), 220,
                        hint="read Last-Session.md",
                    )
                else:
                    asm.add(
                        "handoff", "Latest Session Handoff", _live_handoff_body(ws, cards[0][1]), 220,
                        hint="read Last-Session.md",
                    )
                    # E7: one trivial closeout must not hide the previous meaningful handoff
                    if not is_compact and len(cards) > 1:
                        asm.add(
                            "prev_handoff", "Previous Session Handoff", _live_handoff_body(ws, cards[1][1]), 90,
                            hint="read Last-Session.md",
                        )
                handoff_injected = True
                if is_compact and explicit_sid and len(cards) > 1:
                    sid_tag = _normalize_session_id(explicit_sid, explicit_sid)[:8]
                    for _hdr, card_body in cards[1:]:
                        first_ln = card_body.splitlines()[0] if card_body.splitlines() else ""
                        if f"· {sid_tag}" in first_ln or sid_tag in first_ln:
                            asm.add(
                                "own_handoff",
                                "This session's own handoff card",
                                card_body,
                                180,
                                hint="read Last-Session.md",
                            )
                            break

        # 4. Active Open Threads: one compact line each, newest first
        threads_body, _n_open = render_open_threads_compact(ws)
        if threads_body:
            asm.add("threads", "Active Threads", threads_body, 320, hint="exomind threads")

        # 5. Top MCDM-recalled dynamic facts: ONLY when effective_query is non-empty AND passes topic gate
        rem_budget = max(0, budget - asm.used_tokens)
        if (
            effective_query
            and not is_topicless_prompt(effective_query)
            and not is_continuity_only_query(effective_query, names=_profile_names(ws))
            and rem_budget >= 32
            and asm.remaining_chars() >= _MIN_SECTION_CHARS + 40
            and (time.monotonic() - started_mono) < HOOK_BUDGET
        ):
            # "Docker konusunda ne yaptık?" -> handoff above AND topic recall gated on "docker" only
            mixed_continuity = is_continuity_query(effective_query)
            gate_query = (
                " ".join(continuity_topic_tokens(effective_query, names=_profile_names(ws)))
                if mixed_continuity
                else effective_query
            )
            dec = ws.recall(effective_query, arm_id="arm5", budget_total=rem_budget, max_rule_tokens=0)
            b_map = {b.card_id: b for b in dec.ranked_breakdowns}
            mem_lines: list[str] = []
            for c in dec.selected_cards:
                if not _passes_lexical_overlap_gate(
                    gate_query,
                    c.text,
                    card_id=c.card_id,
                    recall_matched=mixed_continuity,
                    concept_roots=c.concept_roots,
                ):
                    continue
                b = b_map.get(c.card_id)
                if b:
                    mem_lines.append(
                        f"- [{c.tier.value} | score={b.score:.2f} "
                        f"eta=({b.eta_sem:.2f},{b.eta_temp:.2f},{b.eta_graph:.2f})] {c.text}"
                    )
                else:
                    mem_lines.append(f"- [{c.tier.value}] {c.text}")
                recalled_items.append({"card_id": c.card_id, "tier": c.tier.value, "text": c.text})
            if mem_lines:
                asm.add("recall", "Top MCDM-Recalled Memory", "\n".join(mem_lines), rem_budget, hint="exomind recall")

    sections = asm.sections
    used_tokens = asm.used_tokens
    rules_label = f" | rules={lane_info['full']}/{lane_info['total']}" if lane_info["total"] else ""
    sess_label = f" | session={explicit_sid}" if explicit_sid else ""
    header_lines = [
        f"<!-- ExoMind Session-Start | project={ws.dialogue_id}{sess_label} | budget={used_tokens}/{budget}{rules_label} -->"
    ]
    header_lines.extend(notice_lines)

    header_block = "\n".join(header_lines)
    if sections:
        sep = "\n\n" if len(header_lines) > 1 else "\n"
        context_block = header_block + sep + "\n\n".join(sections)
    else:
        context_block = header_block + "\n"
    context_block = sanitize_hook_output(context_block)
    if len(context_block) > ceiling:
        # Defensive: should not happen (assembler reserves header room), but never exceed the ceiling
        context_block, _ = _truncate_chars_with_marker(context_block, ceiling, hint="exomind status")
        asm.truncated.append({"section": "context", "reason": "char_ceiling", "omitted": 1})

    if explicit_sid:
        write_current_session_pointer(ws, explicit_sid)
        sstate = read_session_state(ws, explicit_sid)
        changed = False
        if sstate.get("started_at") is None:
            sstate["started_at"] = time.time()
            changed = True
        if handoff_injected and not sstate.get("handoff_delivered"):
            # E6: a continuity first prompt in the same session must not re-inject the same handoff
            sstate["handoff_delivered"] = True
            changed = True
        if changed:
            write_session_state(ws, explicit_sid, sstate)

    rules_report = {
        "total": int(lane_info["total"]),
        "shown_in_full": int(lane_info["full"]),
        "indexed": int(lane_info["indexed"]),
        "tokens": int(lane_info["tokens"]),
        "path_scoped_deferred": scoped_count,
        "lane_tokens": resolve_rule_lane_tokens(ws.profile),
    }
    if budget > 0:
        _write_last_injection(
            ws,
            {
                "hook": "session-start",
                "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "chars": len(context_block),
                "char_ceiling": ceiling,
                "rules": rules_report,
                "truncated_sections": asm.truncated,
            },
        )

    return {
        "project": ws.dialogue_id,
        "session_id": explicit_sid or (str(payload.get("session_id", "")).strip() or None),
        "budget_total": budget,
        "tokens_used": used_tokens,
        "rule_tokens": asm.rule_tokens,
        "rules": rules_report,
        "markdown_reconcile": reconciled,
        "truncated_sections": asm.truncated,
        "char_ceiling": ceiling,
        "context_chars": len(context_block),
        "recalled_count": len(recalled_items),
        "hygiene_notice": hygiene_notice,
        "hygiene": {
            "last_session_cards": hygiene_info["last_session_cards"],
            "last_session_chars": hygiene_info["last_session_chars"],
            "threads_chars": hygiene_info["threads_chars"],
            "open_threads_count": hygiene_info["open_threads_count"],
            "over_limit": hygiene_info["over_limit"],
        },
        "update_notice": update_notice,
        "context_block": context_block,
    }


def run_session_end(
    ws: ExoMindWorkspace,
    *,
    summary: str | None = None,
    tag: str = "session",
    rules: Sequence[str] = (),
    threads: Sequence[str] = (),
    facts: Sequence[str] = (),
    decisions: Sequence[str] = (),
    files: Sequence[str] = (),
    session_id: str | None = None,
    source: str | None = None,
    stdin_payload: dict[str, Any] | None = None,
    harness: str = "default",
) -> dict[str, Any]:
    """Auto-record session end: daily log, Last-Session card, Threads, Rules, Facts (SQLite), and Receipt.

    When invoked passively by a harness (``harness != "default"``) without explicit CLI flags and without a
    user-authored summary, performs quiet lifecycle finalization without polluting ``Last-Session.md``,
    ``daily/``, or ``receipts/``.
    """
    from exomind.portable import redact_secrets

    payload = strip_private_payload(stdin_payload or {})
    if payload.get("stop_hook_active") is True:
        return {
            "project": ws.dialogue_id,
            "skipped": True,
            "reason": "stop_hook_active",
        }
    summary = strip_private(summary) if isinstance(summary, str) else summary
    rules = [strip_private(r) for r in rules]
    threads = [strip_private(t) for t in threads]
    facts = [strip_private(f) for f in facts]
    decisions = [strip_private(d) for d in decisions]

    raw_sid: str | None = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    if not raw_sid:
        for key in ("session_id", "conversationId", "sessionID"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool) and str(val).strip():
                raw_sid = str(val).strip()
                break

    if not raw_sid and harness == "default":
        # N1: CLI closeouts without --session-id bind to the live agent session (EXOMIND_SESSION_ID exported
        # by SessionStart via CLAUDE_ENV_FILE, else the vault's current-session pointer) instead of a
        # summary slug, so the passive SessionEnd for the same session dedupes against this handoff.
        raw_sid = resolve_current_session_id(ws)

    # Passive harness SessionEnd (no explicit summary/flags and no real payload summary): finalize quietly
    has_explicit_cli = bool(
        (isinstance(summary, str) and summary.strip())
        or any(r.strip() for r in rules)
        or any(t.strip() for t in threads)
        or any(f.strip() for f in facts)
        or any(d.strip() for d in decisions)
        or any(f.strip() for f in files)
    )
    payload_summary = redact_secrets(str(payload.get("summary") or "").strip())[0]
    last_assistant_message = redact_secrets(str(payload.get("last_assistant_message") or "").strip())[0]
    is_passive_harness_end = (
        harness != "default"
        and not has_explicit_cli
        and (not payload_summary or payload_summary == "OpenCode session closed")
    )
    passive_auto_summary = ""
    transcript_info: dict[str, Any] = {"summary": "", "files": []}
    tp = payload.get("transcript_path")
    if isinstance(tp, str) and tp.strip():
        transcript_info = strip_private_payload(extract_from_transcript(tp.strip(), redact=True))
    if is_passive_harness_end:
        sid_eff = raw_sid or "default"
        sstate = read_session_state(ws, sid_eff)
        now_ts = time.time()
        dirty_since = sstate.get("dirty_since")
        last_receipt_at = sstate.get("last_receipt_at")
        was_dirty_unreceipted = (
            dirty_since is not None
            and (last_receipt_at is None or float(last_receipt_at) < float(dirty_since))
        )
        platform_val = str(payload.get("platform") or "").strip().lower()
        # v0.7.0 parity: a real conversation/decision session still leaves a trace. Only record when
        # something meaningful is extractable, the session is not opted out / unattended, and the agent
        # has not already written its own (more concrete) handoff for this session.
        already_receipted = last_receipt_at is not None and not was_dirty_unreceipted
        if (
            not sstate.get("optout")
            and platform_val not in _UNATTENDED_PLATFORMS
            and not already_receipted
        ):
            lam = last_assistant_message
            cand = str(transcript_info.get("substantive_summary") or "").strip()
            if (
                cand
                and int(transcript_info.get("user_turns") or 0) <= 1
                and not transcript_info.get("files")
                and not sstate.get("edited_files")
                and not transcript_info.get("decisions")
            ):
                # S2: a single lookup ("src'de ne var?") with no edits/decisions is not worth a handoff;
                # memory writes below can still make it one
                cand = ""
            if not cand and lam and _is_substantive_turn_text(re.sub(r"\s+", " ", lam), min_tokens=4):
                cand = lam if len(lam) <= 240 else lam[:237].rstrip() + "..."
            if cand and is_only_private(cand):
                cand = ""
            cand = strip_private(cand).strip() if cand else ""
            # E3: memory stored this session (MCP via PostToolUse state, shell via transcript) is a trace too
            writes = list(
                dict.fromkeys([*sstate.get("memory_writes", []), *transcript_info.get("memory_writes", [])])
            )
            writes = [redact_secrets(w)[0] for w in writes if w and not is_only_private(w)]
            if writes:
                stored = "; ".join(w[:60] for w in writes[:3]) + (f" (+{len(writes) - 3} more)" if len(writes) > 3 else "")
                cand = (cand + f" | Stored memory: {stored}") if cand else f"{_MEMORY_ONLY_SUMMARY_PREFIX}{len(writes)} memory item(s): {stored}"
            if cand:
                passive_auto_summary = cand
                title = _topic_title(transcript_info.get("user_topics") or [], _profile_names(ws))
                if title and (tag or "session").strip().lower() == "session":
                    tag = title
                if not decisions:
                    decisions = [strip_private(d) for d in transcript_info.get("decisions") or [] if d]
        if passive_auto_summary:
            is_passive_harness_end = False
    if is_passive_harness_end:
        if was_dirty_unreceipted and not sstate.get("optout") and platform_val not in _UNATTENDED_PLATFORMS:
            _record_missing_receipt(ws, sid_eff, now_ts=now_ts)
        sstate["ended_at"] = now_ts
        sstate["delivered_ids"] = []
        sstate["scoped_rules_delivered"] = []
        write_session_state(ws, sid_eff, sstate)
        if was_dirty_unreceipted or read_session_touched(ws).get("files"):
            try:
                from exomind.portable import maybe_auto_export

                maybe_auto_export(ws)
            except Exception:
                pass
        return {
            "project": ws.dialogue_id,
            "session_id": sid_eff,
            "skipped": True,
            "reason": "passive_session_end",
        }

    resolved_summary = (
        (summary.strip() if isinstance(summary, str) else "")
        or passive_auto_summary
        or payload_summary
        or last_assistant_message
        or str(transcript_info.get("summary") or "").strip()
    )
    if not resolved_summary:
        event_name = str(payload.get("hook_event_name") or "").strip()
        if event_name:
            resolved_summary = f"{event_name} checkpoint" + (f" ({raw_sid})" if raw_sid else "")
        else:
            raise ValueError("session-end requires a non-empty --summary or a hook stdin JSON payload.")

    touched_state = read_session_touched(ws)
    touched_files = touched_state.get("files", [])
    touched_sid = touched_state.get("session_id")
    # Explicit closeouts (agent-chosen --session-id) keep the v0.7.0 behaviour; passive auto handoffs
    # must not borrow another session's touched files.
    touched_is_other_session = bool(
        passive_auto_summary
        and raw_sid
        and isinstance(touched_sid, str)
        and touched_sid.strip()
        and touched_sid.strip() != raw_sid
    )
    if raw_sid and passive_auto_summary:
        # G5: Refs come from THIS session only (per-session edited_files); the global session-touched
        # list is used only when it belongs to the same session, so parallel sessions never leak files.
        own_files = list(read_session_state(ws, raw_sid).get("edited_files", []))
        touched_files = own_files + ([] if touched_is_other_session else list(touched_files))
    merged_files = list(
        dict.fromkeys(
            (_normalize_touched_file(ws, f) or f.strip())
            for f in [
                *(f for f in files if f.strip()),
                *transcript_info.get("files", []),
                *touched_files,
            ]
            if isinstance(f, str) and f.strip()
        )
    )

    stored_rules: list[str] = []
    rule_warnings: list[dict[str, Any]] = []
    for r in rules:
        if r.strip() and not is_only_private(r):
            card = ws.remember(r.strip(), speaker="user", force_rule=True, source=source)
            stored_rules.append(card.card_id)
            if card.metadata.get("rule_shape_warning"):
                rule_warnings.append({"card_id": card.card_id, "reasons": list(card.metadata["rule_shape_warning"])})

    stored_facts: list[str] = []
    for f in facts:
        if f.strip() and not is_only_private(f):
            card = ws.remember(f.strip(), speaker="user", force_rule=False, source=source)
            stored_facts.append(card.card_id)

    updated_threads: list[dict[str, Any]] = []
    for t in threads:
        raw = t.strip()
        if not raw:
            continue
        if ":" in raw:
            t_title, t_body = raw.split(":", 1)
        else:
            t_title, t_body = raw, resolved_summary
        updated_threads.append(upsert_thread(ws, t_title.strip(), t_body.strip(), status="open"))

    if decisions and not threads:
        updated_threads.extend(_apply_decisions_to_threads(ws, decisions))

    receipt = record_receipt(
        ws,
        summary=resolved_summary,
        files=merged_files,
        decisions=decisions,
        session_id=raw_sid,
    )

    session_card = upsert_last_session_card(
        ws,
        summary=resolved_summary,
        tag=tag,
        session_id=raw_sid,
        decisions=decisions,
        open_items=[t["title"] for t in updated_threads],
        refs=[*merged_files, f"receipts/{Path(receipt['receipt_path']).name}"],
    )
    sid = session_card["session_id"]
    daily_path = append_daily_log(
        ws,
        summary=resolved_summary,
        tag=tag,
        session_id=sid,
        rules=rules,
        facts=facts,
        threads=[t["title"] for t in updated_threads],
    )
    auto_compact = compact_workspace(ws, keep=HYGIENE_LAST_SESSION_MAX_CARDS)
    touched_is_live_other = bool(
        not raw_sid and isinstance(touched_sid, str) and touched_sid.strip() in _protected_live_sessions(ws)
    )
    if not touched_is_other_session and not touched_is_live_other:
        clear_session_touched(ws)

    # Update per-session receipt timestamp and clear dirty/dedupe state
    now_ts = time.time()
    if raw_sid:
        sstate = read_session_state(ws, raw_sid)
        if harness != "default":
            sstate["ended_at"] = now_ts  # harness SessionEnd: the session is over (live registry ignores it)
        sstate["last_receipt_at"] = now_ts
        sstate["memory_writes"] = []
        sstate["dirty_since"] = None
        sstate["delivered_ids"] = []
        sstate["scoped_rules_delivered"] = []
        write_session_state(ws, raw_sid, sstate)
    else:
        # Unbound closeout (re-gate F1): never mark live parallel sessions receipted
        protected = _protected_live_sessions(ws)
        target_sids = ["default"]
        if isinstance(touched_sid, str) and touched_sid.strip() and touched_sid.strip() not in protected:
            target_sids.append(touched_sid.strip())
        for tsid in dict.fromkeys(target_sids):
            sstate = read_session_state(ws, tsid)
            sstate["last_receipt_at"] = now_ts
            sstate["memory_writes"] = []
            sstate["dirty_since"] = None
            sstate["delivered_ids"] = []
            write_session_state(ws, tsid, sstate)
        state_dir = session_state_dir(ws)
        if state_dir.is_dir():
            for p in state_dir.glob("*.json"):
                try:
                    raw_data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw_data, dict) and raw_data.get("dirty_since") is not None:
                        file_sid = str(raw_data.get("session_id") or "default").strip() or "default"
                        if file_sid in protected:
                            continue
                        norm = _normalize_session_state(raw_data, file_sid)
                        norm["last_receipt_at"] = now_ts
                        norm["memory_writes"] = []
                        norm["dirty_since"] = None
                        norm["delivered_ids"] = []
                        _atomic_write_text(p, json.dumps(norm, ensure_ascii=False, indent=2) + "\n")
                except Exception:
                    pass

    from exomind.portable import maybe_auto_export

    auto_exp = maybe_auto_export(ws)

    return {
        "project": ws.dialogue_id,
        "session_id": sid,
        "summary": resolved_summary,
        "auto_extracted": bool(passive_auto_summary),
        "daily_log": str(daily_path),
        "last_session": session_card,
        "auto_compact": auto_compact,
        "threads_updated": updated_threads,
        "rules_stored": stored_rules,
        "rule_warnings": rule_warnings,
        "facts_stored": stored_facts,
        "receipt": receipt,
        "auto_export": auto_exp,
    }


def _scoped_rules_for_paths(
    ws: ExoMindWorkspace,
    rel_paths: Sequence[str],
    *,
    already: Sequence[str] = (),
) -> list[tuple[MemoryCard, list[str]]]:
    """Return undelivered path-scoped rules whose ``paths`` globs match any of ``rel_paths``."""
    if not rel_paths:
        return []
    _global, scoped = collect_live_rules(ws)
    done = set(already)
    hits: list[tuple[MemoryCard, list[str]]] = []
    for c in scoped:
        if c.card_id in done:
            continue
        globs = card_path_globs(c)
        matched = [rp for rp in rel_paths if path_matches_any(rp, globs)]
        if matched:
            hits.append((c, matched))
    return hits


def _render_scoped_rules(hits: Sequence[tuple[MemoryCard, list[str]]]) -> str:
    lines = ["### Path-Scoped Rules (M_rule)"]
    for c, matched in hits:
        globs = ", ".join(card_path_globs(c))
        lines.append(f"- {_card_raw_rule_text(c)} (paths: {globs}; matched: {', '.join(matched[:3])})")
    return "\n".join(lines)


def deliver_scoped_rules(
    ws: ExoMindWorkspace, session_id: str, rel_paths: Sequence[str]
) -> tuple[str, list[str]]:
    """Inject matching path-scoped rules once per session; returns ``(block, delivered_card_ids)``."""
    sstate = read_session_state(ws, session_id)
    hits = _scoped_rules_for_paths(ws, rel_paths, already=sstate.get("scoped_rules_delivered", []))
    if not hits:
        return "", []
    ids = [c.card_id for c, _ in hits]
    merged = list(sstate.get("scoped_rules_delivered", []))
    for cid in ids:
        if cid not in merged:
            merged.append(cid)
    sstate["scoped_rules_delivered"] = merged[-_MAX_DELIVERED_IDS:]
    write_session_state(ws, session_id, sstate)
    return _render_scoped_rules(hits), ids


_FTS_PREFIX_TOKEN_RE = re.compile(r"^[0-9a-zçğıöşü]{4,40}$")


_PREFIX_MAX_TERMS = 2  # prefix admission is for single-keyword questions ("vize ne zaman?", "vizem ne zaman")


def _fts_prefix_card_ids(ws: ExoMindWorkspace, prompt: str, *, limit: int = 10) -> list[str]:
    return [c.card_id for c in _fts_prefix_card_hits(ws, prompt, limit=limit)]


def _fts_prefix_card_hits(ws: ExoMindWorkspace, prompt: str, *, limit: int = 10) -> list[MemoryCard]:
    """Prefix FTS5 lookup (``"vize"*``) returning only INFLECTION hits: the card has a longer word that
    starts with the query stem and no exact token equal to it. Read-only, never raises."""
    topics = set(extract_substantive_topic_tokens(prompt))
    if not topics:
        return []
    terms: list[str] = []
    stems: set[str] = set()
    for w in re.findall(r"[^\s,.;:!?()\[\]\"'`]+", strip_voice_note(prompt)):
        low = w.casefold()
        folded = "".join(_WORD_ASCII_RE.findall(_fold_tr(w)))
        if folded in topics:
            variants = [low, folded]
            # possessive / short suffix tolerance: "vizem" -> "vize", "vizemi" -> "vize"
            for cut in (1, 2):
                if len(folded) - cut >= 4:
                    variants.append(folded[:-cut])
            # any suffix down to a >= 5-letter stem: "odemelerimizi" -> "odeme" finds "odemeleri"
            for cut in range(3, len(folded) - 4):
                if TR_TAIL_RE.match(folded[-cut:]):
                    variants.append(folded[:-cut])
            for cand in variants:
                if _FTS_PREFIX_TOKEN_RE.match(cand) and cand not in terms:
                    terms.append(cand)
                    stems.add(_fold_tr(cand))
    if not terms:
        return []
    match = " OR ".join(f'"{t}"*' for t in terms[:12])
    try:
        from contextlib import closing

        with closing(ws.sqlite_store._connect()) as conn:
            rows = conn.execute(
                "SELECT c.card_id AS cid, c.card_json AS cj FROM cards_fts JOIN cards c ON c.card_id = cards_fts.card_id "
                "WHERE c.dialogue_id = ? AND cards_fts MATCH ? ORDER BY bm25(cards_fts) LIMIT ?",
                (ws.dialogue_id, match, int(limit)),
            ).fetchall()
    except Exception:
        return []
    from exomind.storage.markdown_cards import card_from_dict

    out: list[MemoryCard] = []
    for r in rows:
        try:
            card = card_from_dict(json.loads(r["cj"]))
        except Exception:
            continue
        if is_card_expired(card) or not _is_card_active(card):
            continue
        words = set(_WORD_ASCII_RE.findall(_fold_tr(card.text)))
        if any(t in words for t in topics):
            continue  # exact token present -> the regular FTS pass already handles this card
        # the shortened stems only widen the FTS lookup; the word itself must be a real inflection of the topic
        if any(
            _inflection_prefix(t, w) or _inflection_prefix(w, t) or _inflection_siblings(t, w) or _tr_vowel_stem_match(t, {w})
            for t in topics
            for w in words
        ):
            out.append(card)
    return out


def _render_topic_anchor(
    ws: ExoMindWorkspace,
    tok: TiktokenCounter,
    anchor_ids: Sequence[str],
    token_budget: int,
    *,
    session_id: str = "",
) -> tuple[str, int]:
    """Render up to ``_ANCHOR_MAX_CARDS`` still-active anchored cards / vault notes as a compact block."""
    if token_budget < 24 or not anchor_ids:
        return "", 0
    # G3: cards still in this session's context (delivered, not yet reset by compaction) are not repeated
    already = set(read_session_state(ws, session_id).get("delivered_ids", [])) if session_id else set()
    lines: list[str] = []
    for item_id in [a for a in anchor_ids if a not in already][:_ANCHOR_MAX_CARDS]:
        if item_id.startswith("card_"):
            try:
                card = ws.sqlite_store.get_card(item_id)
            except Exception:
                card = None
            if card is None or is_card_expired(card) or not _is_card_active(card):
                continue
            lines.append(f"- [{card.tier.value}] {card.text}")
        else:
            lines.append(f"- [vault-note] {item_id}")
    if not lines:
        return "", 0
    snippet, _om = _truncate_with_marker(
        tok, "\n".join(lines), min(_ANCHOR_MAX_TOKENS, token_budget), hint="exomind recall"
    )
    if not snippet:
        return "", 0
    return f"### Topic Anchor (follow-up to the previous turn)\n{snippet}", len(lines)


class _LazyTokenCounter:
    """Defers the cl100k BPE load (~0.45s) until a token count is actually needed."""

    def __init__(self) -> None:
        self._real: TiktokenCounter | None = None

    def __getattr__(self, name: str) -> Any:
        if self._real is None:
            self._real = TiktokenCounter("cl100k_base")
        return getattr(self._real, name)


def run_user_prompt(
    ws: ExoMindWorkspace,
    *,
    prompt: str = "",
    budget: int = 240,
    stdin_payload: dict[str, Any] | None = None,
    char_ceiling: int | None = None,
) -> dict[str, Any]:
    """UserPromptSubmit hook: opt-out, continuity routing, topicless/deictic gating, overlap-gated recall."""
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")

    started_mono = time.monotonic()
    payload = stdin_payload or {}
    raw_prompt = prompt.strip() or extract_antigravity_prompt(payload)
    effective_prompt = strip_private(strip_voice_note(raw_prompt))
    sid = _resolve_session_id(payload)
    ceiling = int(char_ceiling) if char_ceiling is not None else HOOK_CONTEXT_CHAR_CEILING

    def _empty(*, optout: bool = False, reason: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {
            "project": ws.dialogue_id,
            "triggered": False,
            "optout": optout,
            "rule_reminder": False,
            "recalled_count": 0,
            "scoped_rules": [],
            "tokens_used": 0,
            "truncated_sections": [],
            "context_block": "",
        }
        if reason:
            out["abstain_reason"] = reason
        return out

    if not effective_prompt:
        return _empty()

    if _OPTOUT_RE.search(effective_prompt):
        sstate = read_session_state(ws, sid)
        sstate["optout"] = True
        sstate["dirty_since"] = None
        sstate["deferred_receipt_reminder"] = None
        write_session_state(ws, sid, sstate)
        return _empty(optout=True)

    origin = payload.get("origin")
    origin_kind = str(origin.get("kind") or "").strip().lower() if isinstance(origin, dict) else ""
    if _SYNTHETIC_PROMPT_RE.search(effective_prompt) or origin_kind in {
        "task-notification",
        "peer",
        "coordinator",
    }:
        return _empty(reason="synthetic")

    tok = _LazyTokenCounter()  # perf: trivial/opt-out turns never pay the ~0.45s BPE load
    parts: list[str] = []
    used_tokens = 0
    recalled_items: list[dict[str, Any]] = []
    truncated: list[dict[str, Any]] = []
    scoped_ids: list[str] = []

    # Deliver any deferred Claude receipt reminder queued from previous Stop (`EXOMIND_RECEIPT_REMINDER=context`)
    sstate = read_session_state(ws, sid)
    deferred_msg = sstate.get("deferred_receipt_reminder")
    if isinstance(deferred_msg, str) and deferred_msg.strip():
        sstate["deferred_receipt_reminder"] = None
        write_session_state(ws, sid, sstate)
        rem_text = f"Reminder from the previous turn: {deferred_msg.strip()}"
        parts.append(rem_text)
        used_tokens += tok.count_tokens(rem_text)

    stripped = effective_prompt.strip()
    if len(stripped) < 8 or _TRIVIAL_PROMPT_RE.match(stripped):
        if parts:
            ctx = sanitize_hook_output("\n\n".join(parts))
            return {
                "project": ws.dialogue_id,
                "triggered": True,
                "optout": False,
                "rule_reminder": False,
                "recalled_count": 0,
                "scoped_rules": [],
                "tokens_used": used_tokens,
                "truncated_sections": truncated,
                "context_block": ctx,
            }
        return _empty(reason="trivial")

    rule_matched = len(stripped) <= _RULE_PROMPT_MAX_CHARS and bool(_RULE_PROMPT_RE.search(effective_prompt))
    recall_matched = bool(_RECALL_PROMPT_RE.search(effective_prompt))
    continuity_matched = is_continuity_query(effective_prompt)
    names = _profile_names(ws)
    continuity_only = continuity_matched and is_continuity_only_query(effective_prompt, names=names)
    # Gate text for overlap checks: continuity+topic prompts gate on the topic words only
    gate_prompt = (
        " ".join(continuity_topic_tokens(effective_prompt, names=names))
        if continuity_matched and not continuity_only
        else effective_prompt
    )
    reference_only = is_reference_only_prompt(effective_prompt)
    topicless = is_topicless_prompt(effective_prompt)

    if rule_matched:
        if ws.profile.language == "tr":
            reminder = (
                "[ExoMind] Kalıcı davranış kuralı algılandı. Yalnızca kalıcı davranış kısıtlarını "
                '`exomind remember --rule "<kısa kural>"` ile kaydet; olgu, durum ve proje bilgisini '
                'düz `exomind remember "<bilgi>"` ile kaydet.'
            )
        else:
            reminder = (
                "[ExoMind] Durable directive detected. Save only lasting behavioural constraints with "
                '`exomind remember --rule "<short rule>"`; save facts, status and project knowledge with '
                'plain `exomind remember "<fact>"`.'
            )
        parts.append(reminder)
        used_tokens += tok.count_tokens(reminder)

    # Path-scoped rules for files the prompt names explicitly (once per session)
    prompt_paths: list[str] = []
    for raw in extract_prompt_paths(effective_prompt):
        norm = _normalize_touched_file(ws, raw)
        if norm and norm not in prompt_paths:
            prompt_paths.append(norm)
    if prompt_paths:
        try:
            scoped_block, pids = deliver_scoped_rules(ws, sid, prompt_paths)
        except Exception:
            scoped_block, pids = "", []
        if scoped_block:
            parts.append(scoped_block)
            used_tokens += tok.count_tokens(scoped_block)
            scoped_ids.extend(pids)

    # Project-scoped rules ([kapsam: <proje>] + project Kurallar.md/Rules.md) when prompt names a vault project
    mentioned_project = resolve_active_project_name(ws, query=effective_prompt)
    if mentioned_project:
        try:
            proj_block, proj_ids = deliver_project_scoped_rules(ws, sid, mentioned_project)
        except Exception:
            proj_block, proj_ids = "", []
        if proj_block:
            parts.append(proj_block)
            used_tokens += tok.count_tokens(proj_block)
            scoped_ids.extend(proj_ids)

    # Continuity routing: inject compact Last-Session Handoff + compact Active Threads. Pure continuity
    # prompts ("nerede kaldık?") stop here; continuity + topic ("Docker konusunda ne yaptık?") keep a
    # smaller handoff slice and fall through to normal topic recall below.
    if continuity_matched:
        rem_budget = max(0, budget - used_tokens)
        handoff_cap, threads_cap = (140, 140) if continuity_only else (80, 50)
        # E6: SessionStart of this same session already injected the handoff + threads -> do not repeat
        already_in_context = bool(read_session_state(ws, sid).get("handoff_delivered")) and sid != "default"
        if already_in_context:
            note = (
                "[ExoMind] Son oturum devri ve açık konular bu oturumun başında enjekte edildi (yukarıda)."
                if ws.profile.language == "tr"
                else "[ExoMind] The latest session handoff and open threads were injected at session start (above)."
            )
            parts.append(note)
            used_tokens += tok.count_tokens(note)
        if rem_budget >= 24 and not already_in_context:
            cont_parts: list[str] = []
            if ws.last_session_path.exists():
                _, cards = _split_session_cards(ws.last_session_path.read_text(encoding="utf-8-sig"))
                if cards:
                    h_snip, h_om = _truncate_with_marker(
                        tok, _live_handoff_body(ws, cards[0][1]), min(handoff_cap, rem_budget),
                        hint="read Last-Session.md",
                    )
                    if h_om:
                        truncated.append({"section": "handoff", "reason": "token_budget", "omitted": h_om})
                    if h_snip:
                        cont_parts.append(f"### Latest Session Handoff\n{h_snip}")
            threads_body, _n_open = render_open_threads_compact(ws)
            if threads_body:
                t_budget = max(24, rem_budget - tok.count_tokens("\n\n".join(cont_parts)))
                t_snip, t_om = _truncate_with_marker(tok, threads_body, min(threads_cap, t_budget), hint="exomind threads")
                if t_om:
                    truncated.append({"section": "threads", "reason": "token_budget", "omitted": t_om})
                if t_snip:
                    cont_parts.append(f"### Active Threads\n{t_snip}")
            for cp in cont_parts:
                parts.append(cp)
                used_tokens += tok.count_tokens(cp)
    if continuity_only:
        context_block = sanitize_hook_output("\n\n".join(parts))
        if len(context_block) > ceiling:
            context_block, omitted = _truncate_chars_with_marker(context_block, ceiling, hint="read Last-Session.md")
            truncated.append({"section": "context", "reason": "char_ceiling", "omitted": omitted})
        return {
            "project": ws.dialogue_id,
            "triggered": bool(parts),
            "optout": False,
            "continuity_routed": True,
            "rule_reminder": rule_matched,
            "recalled_count": 0,
            "scoped_rules": scoped_ids,
            "tokens_used": used_tokens,
            "truncated_sections": truncated,
            "context_block": context_block,
        }

    # Topicless / reference-only abstention: do not launch a new random topic search
    if reference_only or topicless:
        # No fresh search. A deictic/continuation follow-up ("bunu yap", "devam et") within 20 minutes of
        # a concrete turn re-surfaces that turn's anchored cards so "this" keeps its referent.
        sstate = read_session_state(ws, sid)
        anchor_at = sstate.get("topic_anchor_at")
        anchor_ids = list(sstate.get("topic_anchor_ids") or [])
        anchor_count = 0
        if anchor_at is not None and (time.time() - float(anchor_at)) > _TOPIC_ANCHOR_TTL_SECONDS:
            sstate["topic_anchor_ids"] = []
            sstate["topic_anchor_at"] = None
            write_session_state(ws, sid, sstate)
            anchor_ids = []
        elif anchor_ids and (reference_only or _FOLLOWUP_FOLDED_RE.search(_fold_tr(effective_prompt))):
            anchor_block, anchor_count = _render_topic_anchor(
                ws, tok, anchor_ids, max(0, budget - used_tokens), session_id=sid
            )
            if anchor_block:
                parts.append(anchor_block)
                used_tokens += tok.count_tokens(anchor_block)
        context_block = sanitize_hook_output("\n\n".join(parts))
        if len(context_block) > ceiling:
            context_block, omitted = _truncate_chars_with_marker(context_block, ceiling, hint="exomind recall")
            truncated.append({"section": "context", "reason": "char_ceiling", "omitted": omitted})
        return {
            "project": ws.dialogue_id,
            "triggered": bool(parts),
            "optout": False,
            "abstain_reason": "reference_only" if reference_only else "topicless",
            "anchor_reinjected": anchor_count,
            "rule_reminder": rule_matched,
            "recalled_count": 0,
            "scoped_rules": scoped_ids,
            "tokens_used": used_tokens,
            "truncated_sections": truncated,
            "context_block": context_block,
        }

    anchor_now: list[str] = []
    if continuity_matched:
        # Explicit look-back about a topic: always run recall (no FTS pre-gate), gate on the topic words
        recall_matched = True
    rem_budget = max(0, budget - used_tokens)
    if rem_budget >= 24 and (time.monotonic() - started_mono) < HOOK_BUDGET:
        recall_budget = min(220, rem_budget)
        sstate = read_session_state(ws, sid)
        delivered = set(sstate.get("delivered_ids", []))

        # Cheap gate first: FTS5 card hits (+ vault FTS) decide whether the full MCDM recall is worth running
        fts_ids: set[str] = set()
        fts_top_id = ""
        fts_live: list[MemoryCard] = []
        try:
            # gate text (topic words only on the mixed continuity path) keeps "ne yaptık" out of the query
            fts_hits = ws.sqlite_store.search_fts(
                ws.dialogue_id,
                gate_prompt if recall_matched and gate_prompt != effective_prompt else effective_prompt,
                1e12,
                10**9,
                limit=20,
            )
            fts_live = [c for c, _ in fts_hits if not is_card_expired(c) and _is_card_active(c)]
        except Exception:
            fts_live = []
        if not recall_matched:
            fts_ids = {c.card_id for c in fts_live}
            fts_top_id = fts_live[0].card_id if fts_live else ""
        # N3/B2/S4: FTS5 matches whole tokens only, so "vize" never hits "vizesi". A separate prefix pass
        # finds INFLECTION-ONLY hits; they never feed the exact-FTS agreement rules (no noise) and get
        # their own narrow admission below (short question, overlap gate, top 3 prefix hits only).
        prefix_hits = _fts_prefix_card_hits(ws, gate_prompt) if not recall_matched else []

        new_cards: list[MemoryCard] = []
        vault_hits: list[Any] = []
        if (recall_matched or fts_ids or prefix_hits) and (time.monotonic() - started_mono) < HOOK_BUDGET:
            dec = ws.recall(effective_prompt, arm_id="arm5", budget_total=recall_budget, max_rule_tokens=0)
            b_map = {b.card_id: b for b in dec.ranked_breakdowns}
            raw_candidates = [c for c in dec.selected_cards if c.card_id not in delivered]
            vault_hits = list(dec.vault_hits)
            long_terms = (
                _select_long_paste_terms(
                    effective_prompt,
                    [c.text for c in raw_candidates] + [f"{vh.path} {vh.title} {vh.snippet}" for vh in vault_hits],
                )
                if len(effective_prompt) > LONG_PASTE_CHARS
                else None
            )
            for c in raw_candidates:
                b = b_map.get(c.card_id)
                if not _passes_lexical_overlap_gate(
                    gate_prompt,
                    c.text,
                    card_id=c.card_id,
                    recall_matched=recall_matched,
                    long_paste_terms=long_terms,
                    concept_roots=c.concept_roots,
                    lexical_agree=bool(c.card_id in fts_ids and b is not None and b.score >= 0.5),
                    top_fts_strong=bool(fts_top_id and c.card_id == fts_top_id and b is not None and b.score >= 0.9),
                ):
                    continue
                if recall_matched:
                    new_cards.append(c)
                elif b is not None and b.score >= 0.35 and (
                    (c.card_id in fts_ids) or (not b.zero_seed_fallback and b.c_graph > 0.0)
                ):
                    new_cards.append(c)
            # Re-gate N1: at large vault sizes the top <= 3 EXACT FTS hits can fall outside MCDM's selection;
            # consider them too (overlap gate still applies, same recall_matched semantics).
            admitted = {c.card_id for c in new_cards}
            selected_ids = {c.card_id for c in dec.selected_cards}
            n_fts_added = 0
            for fcard in fts_live[:3]:
                if fcard.card_id in selected_ids or fcard.card_id in admitted or fcard.card_id in delivered:
                    continue
                if fcard.tier == MemoryTier.RULE:
                    continue  # rules ride the rule lane, never the recall block
                if not _passes_lexical_overlap_gate(
                    gate_prompt,
                    fcard.text,
                    card_id=fcard.card_id,
                    recall_matched=recall_matched,
                    concept_roots=fcard.concept_roots,
                ):
                    continue
                new_cards.append(fcard)
                admitted.add(fcard.card_id)
                n_fts_added += 1
                if n_fts_added >= 2:
                    break
            # B2: top prefix (inflection) hits are admitted even when MCDM under-scores them or they fell
            # out of dec.selected_cards at large vault sizes; the plain overlap gate still has to pass.
            n_terms = len(extract_substantive_topic_tokens(gate_prompt))
            if prefix_hits and n_terms <= _PREFIX_MAX_TERMS:
                n_added = 0
                for pcard in prefix_hits[:3]:
                    if pcard.card_id in admitted or pcard.card_id in delivered:
                        continue
                    # one-keyword question: the inflection hit IS the overlap; two terms: the gate decides
                    if n_terms > 1 and not _passes_lexical_overlap_gate(
                        gate_prompt, pcard.text, card_id=pcard.card_id, concept_roots=pcard.concept_roots
                    ):
                        continue
                    new_cards.append(pcard)
                    admitted.add(pcard.card_id)
                    n_added += 1
                    if n_added >= 2:
                        break
        elif (time.monotonic() - started_mono) < HOOK_BUDGET:
            try:
                from exomind.vault_index import search_vault_docs

                vault_hits = search_vault_docs(ws, effective_prompt, limit=4)
            except Exception:
                vault_hits = []
            long_terms = (
                _select_long_paste_terms(
                    effective_prompt,
                    [f"{vh.path} {vh.title} {vh.snippet}" for vh in vault_hits],
                )
                if len(effective_prompt) > LONG_PASTE_CHARS
                else None
            )
        else:
            long_terms = None

        new_vault_hits = []
        for vh in vault_hits:
            if vh.path in delivered or _is_empty_vault_note(vh):
                continue
            # the ".exomind/<project>/knowledge/..." prefix is storage layout, not topic: "exomind" in a
            # prompt used to match EVERY compiled knowledge note through its path (natural-use E2E)
            vh_path = re.sub(r"^\.?exomind[\\/][^\\/]+[\\/]", "", str(vh.path))
            vh_blob = f"{vh_path} {vh.title} {vh.snippet}"
            if not _passes_lexical_overlap_gate(
                gate_prompt,
                vh_blob,
                recall_matched=recall_matched,
                long_paste_terms=long_terms,
            ):
                continue
            new_vault_hits.append(vh)
            if len(new_vault_hits) >= 2:
                break

        lines: list[str] = []
        newly_delivered: list[str] = []
        for c in new_cards:
            lines.append(f"- [{c.tier.value}] {c.text}")
            recalled_items.append({"card_id": c.card_id, "tier": c.tier.value, "text": c.text})
            newly_delivered.append(c.card_id)
        for vh in new_vault_hits:
            lines.append(f"- [vault-note] {vh.path} — {vh.title}")
            recalled_items.append({"path": vh.path, "title": vh.title, "type": "vault-note"})
            newly_delivered.append(vh.path)

        if lines:
            snippet, omitted = _truncate_with_marker(tok, "\n".join(lines), rem_budget, hint="exomind recall")
            if omitted:
                truncated.append({"section": "recall", "reason": "token_budget", "omitted": omitted})
            if snippet:
                block = f"### Recalled Context\n{snippet}"
                parts.append(block)
                used_tokens += tok.count_tokens(block)
                sstate = read_session_state(ws, sid)
                merged_delivered = list(sstate.get("delivered_ids", []))
                for item_id in newly_delivered:
                    if item_id not in merged_delivered:
                        merged_delivered.append(item_id)
                sstate["delivered_ids"] = merged_delivered[-_MAX_DELIVERED_IDS:]
                write_session_state(ws, sid, sstate)
                anchor_now = newly_delivered[:10]

    # G3: every concrete (non-topicless, non-deictic) turn overwrites the 20-minute topic anchor with what
    # THIS turn delivered (cleared when it delivered nothing), so "bunu yap" never resurrects a stale card.
    sstate = read_session_state(ws, sid)
    sstate["topic_anchor_ids"] = list(anchor_now)
    sstate["topic_anchor_at"] = time.time() if anchor_now else None
    write_session_state(ws, sid, sstate)

    context_block = sanitize_hook_output("\n\n".join(parts))
    if len(context_block) > ceiling:
        context_block, omitted = _truncate_chars_with_marker(context_block, ceiling, hint="exomind recall")
        truncated.append({"section": "context", "reason": "char_ceiling", "omitted": omitted})
    return {
        "project": ws.dialogue_id,
        "triggered": bool(parts),
        "optout": False,
        "continuity_routed": continuity_matched,
        "rule_reminder": rule_matched,
        "recalled_count": len(recalled_items),
        "scoped_rules": scoped_ids,
        "tokens_used": used_tokens,
        "truncated_sections": truncated,
        "context_block": context_block,
    }


def run_pre_compact(
    ws: ExoMindWorkspace,
    *,
    budget: int = 600,
    stdin_payload: dict[str, Any] | None = None,
    char_ceiling: int | None = None,
) -> dict[str, Any]:
    """PreCompact hook: emit compact checkpoint (full rule lane + budgeted threads/handoff/files) and reset dedupe."""
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")

    payload = stdin_payload or {}
    tok = TiktokenCounter("cl100k_base")
    ceiling = int(char_ceiling) if char_ceiling is not None else HOOK_CONTEXT_CHAR_CEILING
    asm = _ContextAssembler(tok, budget=budget, char_ceiling=ceiling, header_chars=120)
    lane_info: dict[str, Any] = {"total": 0, "full": 0, "indexed": 0, "tokens": 0, "truncated": False}

    touched = read_session_touched(ws)
    touched_files = list(touched.get("files", []))
    if budget > 0:
        _reconcile_from_markdown(ws)
        # 1. Active M_rule — full lane on top of the dynamic budget
        global_rules, scoped_rules = collect_live_rules(ws)
        rule_texts = [_card_raw_rule_text(c) for c in global_rules]
        if not rule_texts and _db_rule_row_count(ws) <= 0:
            rule_texts = _rules_md_bullets(ws)
        lane_info = render_rule_lane(
            tok,
            rule_texts,
            char_budget=asm.remaining_chars(),
            token_lane=resolve_rule_lane_tokens(ws.profile),
            title="Invariant Rules (M_rule)",
        )
        asm.add_rules(lane_info)

        # 2. Active Open Threads (compact)
        threads_body, _n_open = render_open_threads_compact(ws)
        if threads_body:
            asm.add("threads", "Open Threads", threads_body, 240, hint="exomind threads")

        # 3. Latest Last-Session card (<= 140 tok)
        if ws.last_session_path.exists():
            _, cards = _split_session_cards(ws.last_session_path.read_text(encoding="utf-8"))
            if cards:
                asm.add(
                    "handoff", "Latest Session Handoff", _live_handoff_body(ws, cards[0][1]), 140,
                    hint="read Last-Session.md",
                )

        # 4. Session touched files (<= 60 tok)
        if touched_files:
            asm.add(
                "touched_files",
                "Session Touched Files",
                "\n".join(f"- {f}" for f in touched_files),
                60,
                hint="exomind hook session-end --file",
            )

    # Reset delivered_ids (and path-scoped rule deliveries) so post-compaction context can re-surface
    sid = _resolve_session_id(payload)
    sstate = read_session_state(ws, sid)
    if sstate.get("delivered_ids") or sstate.get("scoped_rules_delivered") or sstate.get("handoff_delivered"):
        sstate["delivered_ids"] = []
        sstate["scoped_rules_delivered"] = []
        sstate["handoff_delivered"] = False
        write_session_state(ws, sid, sstate)
    if sid == "default":
        state_dir = session_state_dir(ws)
        if state_dir.is_dir():
            for p in state_dir.glob("*.json"):
                if p.name == _LAST_INJECTION_FILE:
                    continue
                try:
                    raw_data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw_data, dict) and (
                        raw_data.get("delivered_ids") or raw_data.get("scoped_rules_delivered")
                    ):
                        file_sid = str(raw_data.get("session_id") or "default").strip() or "default"
                        norm = _normalize_session_state(raw_data, file_sid)
                        norm["delivered_ids"] = []
                        norm["scoped_rules_delivered"] = []
                        _atomic_write_text(p, json.dumps(norm, ensure_ascii=False, indent=2) + "\n")
                except Exception:
                    pass

    used_tokens = asm.used_tokens
    sections = asm.sections
    header = f"<!-- ExoMind Pre-Compact | project={ws.dialogue_id} | budget={used_tokens}/{budget} -->"
    context_block = header + ("\n" + "\n\n".join(sections) if sections else "\n")
    if budget > 0:
        _write_last_injection(
            ws,
            {
                "hook": "pre-compact",
                "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "chars": len(context_block),
                "char_ceiling": ceiling,
                "rules": {
                    "total": int(lane_info["total"]),
                    "shown_in_full": int(lane_info["full"]),
                    "indexed": int(lane_info["indexed"]),
                    "tokens": int(lane_info["tokens"]),
                },
                "truncated_sections": asm.truncated,
            },
        )

    return {
        "project": ws.dialogue_id,
        "session_id": str(payload.get("session_id", "")).strip() or touched.get("session_id"),
        "budget_total": budget,
        "tokens_used": used_tokens,
        "rule_tokens": asm.rule_tokens,
        "truncated_sections": asm.truncated,
        "touched_files": touched_files,
        "context_block": context_block,
    }


_MEMORY_ONLY_SUMMARY_PREFIX = "Session stored "


def _is_memory_only_handoff(body: str) -> bool:
    """True for passive auto handoffs that only list stored memory (no conversation summary)."""
    for ln in (body or "").splitlines():
        s = ln.strip()
        if s.startswith("- **Summary:**"):
            return s[len("- **Summary:**") :].strip().startswith(_MEMORY_ONLY_SUMMARY_PREFIX)
    return False


def _live_handoff_body(ws: ExoMindWorkspace, body: str) -> str:
    """Re-render a handoff card's frozen ``- **Open:**`` items against live Threads.md (E5).

    Items whose thread is now closed are marked ``(closed)`` so the agent never reports them as open.
    """
    if "- **Open:**" not in body:
        return body
    try:
        items = parse_threads(ws.threads_path.read_text(encoding="utf-8-sig")) if ws.threads_path.exists() else []
    except Exception:
        return body
    from exomind.continuity import thread_key

    closed = {thread_key(t.title) for t in items if t.section == "closed"}
    open_keys = {thread_key(t.title) for t in items if t.section == "open"}
    out_lines: list[str] = []
    for ln in body.splitlines():
        stripped = ln.strip()
        if stripped.startswith("- **Open:**"):
            prefix = ln[: len(ln) - len(ln.lstrip())]
            parts = [p.strip() for p in stripped[len("- **Open:**") :].split(";") if p.strip()]
            still_open = [p for p in parts if thread_key(p) not in closed or thread_key(p) in open_keys]
            done = [p for p in parts if p not in still_open]
            if still_open:
                out_lines.append(prefix + "- **Open:** " + "; ".join(still_open))
            if done:
                out_lines.append(prefix + "- **Closed since:** " + "; ".join(done))
            continue
        out_lines.append(ln)
    return "\n".join(out_lines)


_GOALS_TOKEN_BUDGET = 260  # N9: three full goals must fit without a truncation marker


def _is_empty_vault_note(vh: Any) -> bool:
    """True for empty / template-only vault notes (frontmatter + headings + links only) (N9)."""
    snippet = str(getattr(vh, "snippet", "") or "")
    body = _FRONTMATTER_RE.sub("", snippet)
    body = re.sub(r"#+", " ", body)  # snippets are whitespace-collapsed: drop heading markers, keep text
    body = re.sub(r"\[\[[^\]]*\]\]|[`*_>\-|]", " ", body)
    title = str(getattr(vh, "title", "") or "")
    body = body.replace(title, " ")
    return len(re.sub(r"[^0-9A-Za-zÇĞİÖŞÜçğıöşü]", "", body)) < 12


def _apply_decisions_to_threads(ws: ExoMindWorkspace, decisions: Sequence[str]) -> list[dict[str, Any]]:
    """N4: a recorded decision updates the open thread it is about (shared >= 5-char topic word)."""
    if not ws.threads_path.exists():
        return []
    try:
        items = [t for t in parse_threads(ws.threads_path.read_text(encoding="utf-8-sig")) if t.section == "open"]
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for dec in decisions:
        d_toks = {t for t in _WORD_ASCII_RE.findall(_fold_tr(dec)) if len(t) >= 5}
        best = None
        best_shared = 0
        for t in items:
            t_toks = {x for x in _WORD_ASCII_RE.findall(_fold_tr(t.title)) if len(x) >= 5}
            shared = sum(1 for x in t_toks if any(y.startswith(x[:5]) for y in d_toks))
            if shared > best_shared:
                best, best_shared = t, shared
        if best is not None and best_shared >= 1:
            try:
                out.append(upsert_thread(ws, best.title, f"Karar: {dec.strip()}", status="open"))
            except Exception:
                pass
    return out


def _render_open_goals(ws: ExoMindWorkspace, *, max_items: int = 8) -> str:
    """Open goals from Goals.md as compact bullets (done ``- [x]`` items and placeholders skipped)."""
    path = getattr(ws, "goals_path", None) or (ws.workspace_dir / "Goals.md")
    try:
        if not path.is_file():
            return ""
        text = _FRONTMATTER_RE.sub("", path.read_text(encoding="utf-8-sig"))
    except OSError:
        return ""
    items: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"^[-*]\s+\[[xX]\]", s):
            continue
        m = re.match(r"^[-*]\s+(?:\[\s\]\s+)?(.+)$", s)
        if m and m.group(1).strip() and not m.group(1).strip().startswith("_"):
            items.append(f"- {m.group(1).strip()}")
        if len(items) >= max_items:
            break
    return "\n".join(items)


def _quote_shell_arg(value: str) -> str:
    """Quote a CLI argument only when it is not a plain token (session ids with spaces stay one arg)."""
    if value and re.fullmatch(r"[A-Za-z0-9_.:/\\@+=-]+", value):
        return value
    return '"' + value.replace('"', '\\"') + '"'


def _should_block_stop(
    ws: ExoMindWorkspace,
    payload: dict[str, Any],
    harness: str,
) -> tuple[bool, str]:
    """Evaluate Stop Receipt Gate for ``claude``, ``codex``, and ``antigravity`` with loop guards."""
    if harness not in {"claude", "codex", "antigravity"}:
        return False, ""
    if os.environ.get("EXOMIND_NO_RECEIPT_REMINDER") == "1":
        return False, ""
    if payload.get("stop_hook_active") is True:
        return False, ""

    if harness == "antigravity":
        if is_antigravity_nonhuman_turn(payload, event="Stop"):
            return False, ""
        if payload.get("fullyIdle") is False:
            return False, ""
        err_val = payload.get("error")
        if isinstance(err_val, str) and err_val.strip():
            return False, ""
        if err_val and not isinstance(err_val, str):
            return False, ""
        term_reason = payload.get("terminationReason")
        if term_reason is not None and str(term_reason) not in ("", "model_stop", "NO_TOOL_CALL", "UNSPECIFIED"):
            return False, ""
        if payload.get("continuationActive") is True:
            return False, ""
        exec_num = payload.get("executionNum")
        if isinstance(exec_num, int) and not isinstance(exec_num, bool) and exec_num > 0:
            return False, ""

    sid = _resolve_session_id(payload)
    sstate = read_session_state(ws, sid)
    if sstate.get("optout"):
        return False, ""

    dirty_since = sstate.get("dirty_since")
    if dirty_since is None and harness in ("claude", "antigravity"):
        from exomind.shell_edits import detect_shell_markdown_edit

        shell_hit = detect_shell_markdown_edit(payload, ws, harness=harness)
        if shell_hit is not None:
            dirty_since = float(shell_hit["at"])
            sstate["dirty_since"] = dirty_since
            merged_edited = list(sstate.get("edited_files", []))
            for rel in shell_hit.get("files", []):
                if rel not in merged_edited:
                    merged_edited.append(rel)
            sstate["edited_files"] = merged_edited[-_MAX_SESSION_TOUCHED_FILES:]
            write_session_state(ws, sid, sstate)

    if dirty_since is None:
        return False, ""

    last_receipt_at = sstate.get("last_receipt_at")
    if last_receipt_at is not None and float(last_receipt_at) >= float(dirty_since):
        return False, ""

    reminded_at = sstate.get("reminded_at")
    if reminded_at is not None and float(reminded_at) >= float(dirty_since):
        return False, ""

    edited = list(sstate.get("edited_files") or read_session_touched(ws).get("files", []))
    mem_writes = list(sstate.get("memory_writes") or [])
    memory_only = bool(mem_writes) and not sstate.get("edited_files")
    if memory_only and sstate.get("memory_nudged"):
        return False, ""  # N8: memory-write nudge fires at most once per session
    if memory_only:
        sstate["memory_nudged"] = True
    files_preview = ", ".join(edited[:5]) if edited else "edited workspace files"
    if len(edited) > 5:
        files_preview += f", +{len(edited) - 5} more"
    sid_arg = f" --session-id {_quote_shell_arg(sid)}" if sid and sid != "default" else ""
    what = (
        f"Files were edited in this session ({files_preview})"
        if edited or not mem_writes
        else f"Memory was written in this session ({len(mem_writes)} item(s))"
    )
    reason = (
        f"ExoMind Stop Gate: {what} without a recorded "
        "handoff receipt. Before finishing, run "
        f'`exomind hook session-end{sid_arg} --summary "<what changed and why>" --decision "<key decision>" '
        f'--thread "<Topic>: <current state>" --file <path>` '
        "(it updates Last-Session.md, Threads.md and the receipt in one step; ignore if trivial). "
        # v0.7.5 natural-use E2E: after this block the agent's LAST message became "Devir kaydı yazıldı." in
        # place of its real answer, and test users wrote a rule just to stop it. The handoff is bookkeeping.
        "This is silent background bookkeeping: do NOT mention the handoff, receipt or this gate to the user, "
        "and do not send a new message about it. Your previous reply stays the final answer; if you must output "
        "text, repeat only its last sentence (the next step for the user)."
    )

    # Deferred context mode on Claude (`EXOMIND_RECEIPT_REMINDER=context`): surface on next UserPromptSubmit
    if harness == "claude" and os.environ.get("EXOMIND_RECEIPT_REMINDER", "").strip().lower() == "context":
        sstate["reminded_at"] = time.time()
        sstate["deferred_receipt_reminder"] = reason
        write_session_state(ws, sid, sstate)
        return False, ""

    # Record one-shot lock BEFORE emitting block
    sstate["reminded_at"] = time.time()
    write_session_state(ws, sid, sstate)
    return True, reason


def run_stop(
    ws: ExoMindWorkspace,
    *,
    stdin_payload: dict[str, Any] | None = None,
    harness: str = "default",
) -> dict[str, Any]:
    """Stop hook: hygiene check plus one-shot receipt gate for supported harnesses (never writes Last-Session cards)."""
    payload = strip_private_payload(stdin_payload or {})
    if payload.get("stop_hook_active") is True:
        return {
            "project": ws.dialogue_id,
            "skipped": True,
            "reason": "stop_hook_active",
            "over_limit": False,
            "notice": "",
            "decision": "allow",
            "gate_reason": "",
        }

    hygiene = measure_continuity_hygiene(ws)
    over_limit = bool(hygiene.get("over_limit", False))
    notice = str(hygiene.get("notice") or "") if over_limit else ""

    blocked, gate_reason = _should_block_stop(ws, payload, harness)
    return {
        "project": ws.dialogue_id,
        "skipped": False,
        "over_limit": over_limit,
        "notice": notice,
        "decision": "block" if blocked else "allow",
        "gate_reason": gate_reason,
    }


def _extract_post_tool_candidates(
    payload: dict[str, Any],
    files: Sequence[str] = (),
) -> list[str]:
    candidates: list[str] = [f for f in files if isinstance(f, str) and f.strip()]

    def _inspect_dict(d: dict[str, Any]) -> None:
        for key in _POST_TOOL_FILE_KEYS:
            val = d.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())
        for patch_key in ("command", "patch", "input", "raw_input"):
            pval = d.get(patch_key)
            if isinstance(pval, str) and "*** " in pval:
                for match in _APPLY_PATCH_FILE_RE.findall(pval):
                    if match.strip():
                        candidates.append(match.strip())

    def _coerce_dict(val: Any) -> dict[str, Any] | None:
        if isinstance(val, dict):
            return val
        if isinstance(val, str) and val.strip().startswith("{"):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
        return None

    def _inspect_value(val: Any) -> None:
        cdict = _coerce_dict(val)
        if cdict is not None:
            _inspect_dict(cdict)
        elif isinstance(val, str) and "*** " in val:
            for match in _APPLY_PATCH_FILE_RE.findall(val):
                if match.strip():
                    candidates.append(match.strip())

    for container_key in ("tool_input", "toolInput", "tool_args", "arguments"):
        _inspect_value(payload.get(container_key))

    tool_call = _coerce_dict(payload.get("toolCall"))
    if tool_call is not None:
        for sub_key in ("args", "arguments", "input"):
            _inspect_value(tool_call.get(sub_key))

    _inspect_dict(payload)
    return candidates


# File edits + ExoMind MCP memory writes (E3: a session that only stored memory still owes a handoff)
CLAUDE_POST_TOOL_MATCHER = (
    "Edit|Write|MultiEdit|NotebookEdit|mcp__.*exomind_(?:remember|supersede|retier|session_end|receipt)"
)
_SHELL_MEMORY_WRITE_RE = re.compile(
    r"\bexomind(?:\.exe)?\b(?:\s+--dir\s+(?:\"[^\"]*\"|'[^']*'|\S+))?\s+(remember|supersede|retier)\b(.*)",
    re.IGNORECASE | re.DOTALL,
)
_QUOTED_ARG_RE = re.compile(r"\"((?:[^\"\\]|\\.)+)\"|'([^']+)'")


_SHELL_RECEIPT_RE = re.compile(
    r"\bexomind(?:\.exe)?\b(?:\s+--dir\s+(?:\"[^\"]*\"|'[^']*'|\S+))?\s+(?:receipt\b|hook\s+session-end\b)",
    re.IGNORECASE,
)


def detect_receipt_write(payload: dict[str, Any]) -> bool:
    """True when a PostToolUse payload recorded a handoff (MCP exomind_session_end/receipt or shell CLI)."""
    if payload.get("hook_event_name") == "PostToolUseFailure":
        return False
    for result in (payload, payload.get("tool_response"), payload.get("toolResponse"), payload.get("tool_result")):
        if isinstance(result, str):
            exit_code = re.search(r"(?mi)^(?:exit code:\s*|process exited with code )(-?\d+)\b", result)
            if exit_code and exit_code[1] != "0":
                return False
        if not isinstance(result, dict):
            continue
        if any(result.get(key) for key in ("error", "isError", "is_error", "interrupted")):
            return False
        if result.get("success") is False or str(result.get("status", "")).lower() in {"failed", "error", "failure"}:
            return False
        if any(result.get(key) not in (None, 0, "0") for key in ("exit_code", "exitCode", "exit_status", "returncode")):
            return False
    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "").lower()
    if "exomind_session_end" in tool_name or "exomind_receipt" in tool_name:
        return True
    tin = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    cmd = tin.get("command")
    return isinstance(cmd, str) and bool(_SHELL_RECEIPT_RE.search(cmd))


def detect_memory_write(payload: dict[str, Any]) -> str | None:
    """Return a short label when a PostToolUse payload is an ExoMind memory write, else ``None``."""
    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "")
    tin = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    low = tool_name.lower()
    if "exomind_remember" in low or "exomind_supersede" in low or "exomind_retier" in low:
        for key in ("text", "new_text", "replacement", "card_id"):
            val = tin.get(key)
            if isinstance(val, str) and val.strip():
                return re.sub(r"\s+", " ", strip_private(val)).strip()
        return ""
    cmd = tin.get("command")
    if isinstance(cmd, str) and "exomind" in cmd.lower():
        m = _SHELL_MEMORY_WRITE_RE.search(cmd)
        if m:
            q = _QUOTED_ARG_RE.search(m.group(2) or "")
            label = (q.group(1) or q.group(2)) if q else m.group(1)
            return re.sub(r"\s+", " ", strip_private(label or "")).strip()
    return None


def run_post_tool(
    ws: ExoMindWorkspace,
    *,
    files: Sequence[str] = (),
    stdin_payload: dict[str, Any] | None = None,
    char_ceiling: int | None = None,
) -> dict[str, Any]:
    """PostToolUse hook: records edited/written file paths and injects matching path-scoped rules once per session."""
    payload = strip_private_payload(stdin_payload or {})
    sid = _resolve_session_id(payload)

    if payload.get("error"):
        touched = read_session_touched(ws)
        return {
            "project": ws.dialogue_id,
            "session_id": touched.get("session_id") or (sid if sid != "default" else None),
            "ignored_error": True,
            "added_count": 0,
            "files": touched["files"],
            "scoped_rules": [],
            "context_block": "",
        }

    candidates = _extract_post_tool_candidates(payload, files=files)
    valid_paths: list[str] = []
    for raw in candidates:
        norm = _normalize_touched_file(ws, raw)
        if norm and norm not in valid_paths:
            valid_paths.append(norm)

    # E3: memory writes (exomind remember/supersede/retier via MCP or shell) mark the session as having
    # durable changes, so Stop nudges once for a receipt and a passive SessionEnd can leave a handoff.
    if detect_receipt_write(payload):
        # N8: exomind_session_end / exomind_receipt (MCP or shell) settle this harness session
        mark_session_receipt_recorded(ws, sid if sid != "default" else None)
    mem_text = detect_memory_write(payload)
    if mem_text is not None:
        from exomind.portable import redact_secrets

        sstate_m = read_session_state(ws, sid)
        writes = list(sstate_m.get("memory_writes", []))
        writes.append(redact_secrets(mem_text)[0][:100] or "memory card")
        sstate_m["memory_writes"] = writes[-10:]
        sstate_m["dirty_since"] = time.time()
        write_session_state(ws, sid, sstate_m)

    explicit_sid = sid if sid != "default" else None
    before = len(read_session_touched(ws)["files"])
    state_touched = (
        record_session_touched(ws, valid_paths, session_id=explicit_sid)
        if valid_paths
        else read_session_touched(ws)
    )
    added = max(0, len(state_touched["files"]) - before)

    if valid_paths:
        sstate = read_session_state(ws, sid)
        merged_edited = list(sstate.get("edited_files", []))
        for vp in valid_paths:
            if vp not in merged_edited:
                merged_edited.append(vp)
        sstate["edited_files"] = merged_edited[-_MAX_SESSION_TOUCHED_FILES:]
        sstate["dirty_since"] = time.time()
        write_session_state(ws, sid, sstate)

    scoped_block, scoped_ids = ("", [])
    if valid_paths:
        try:
            scoped_block, scoped_ids = deliver_scoped_rules(ws, sid, valid_paths)
        except Exception:
            scoped_block, scoped_ids = ("", [])

    # PostToolUse continuity hygiene warning when Last-Session.md or Threads.md was edited directly
    hygiene_warn = ""
    try:
        ls_res = ws.last_session_path.resolve()
        th_res = ws.threads_path.resolve()
        touched_continuity = False
        for raw in candidates:
            p = Path(raw)
            rp = p.resolve() if p.is_absolute() else (ws.project_root / p).resolve()
            if rp == ls_res or rp == th_res:
                touched_continuity = True
                break
        if touched_continuity:
            hyg = measure_continuity_hygiene(ws)
            if hyg.get("over_limit") and hyg.get("notice"):
                hygiene_warn = str(hyg["notice"]).strip()
    except Exception:
        hygiene_warn = ""

    combined_ctx = sanitize_hook_output("\n\n".join(p for p in (scoped_block, hygiene_warn) if p))
    ceiling = int(char_ceiling) if char_ceiling is not None else HOOK_CONTEXT_CHAR_CEILING
    if len(combined_ctx) > ceiling:
        combined_ctx, _om = _truncate_chars_with_marker(combined_ctx, ceiling, hint="exomind list --tier rule")

    return {
        "project": ws.dialogue_id,
        "session_id": state_touched.get("session_id"),
        "ignored_error": False,
        "added_count": added,
        "files": state_touched["files"],
        "scoped_rules": scoped_ids,
        "hygiene_notice": hygiene_warn or None,
        "context_block": combined_ctx,
    }


def _workspace_language(base_dir: Path, project_slug: str | None) -> str:
    try:
        ws = load_active_workspace(base_dir, project_slug=project_slug, search_parents=False, connect_db=False)
        if ws is not None:
            return ws.profile.language
    except Exception:
        pass
    return "en"


def _protocol_markdown(lang: str, cli_cmd: str, proj_flag: str) -> str:
    if lang == "tr":
        return (
            "## ExoMind Yerel Bellek Protokolü\n"
            f"1. **Oturum Başlangıcı:** Bağlam otomatik enjekte edilmediyse `{cli_cmd} hook session-start{proj_flag}` çalıştır. "
            f"Sabit `M_rule` kurallarına uy. `Memory hygiene:` uyarısı görürsen yeni hafıza yazımlarından önce `{cli_cmd} compact` çalıştır.\n"
            f"2. **Kuralları Anında Kaydet:** Kullanıcı kalıcı bir kural söylediğinde veya seni düzelttiğinde hemen kaydet: "
            f"`{cli_cmd} remember --rule \"<kural>\"` (eskiyi değiştirmek için `{cli_cmd} supersede <id> \"<yeni kural>\"`). "
            "Tek seferlik istekleri kalıcı kural yapma.\n"
            "3. **Yaşam Döngüsü Hook'ları (6 Hook):** Desteklenen ajanlarda `session-start`, `user-prompt`, `post-tool`, `pre-compact`, `stop` ve `session-end` otomatik çalışır; "
            "yalnızca anlamlı bir iş bitince (tek satırlık/önemsiz düzenlemeler için değil) son yanıttan önce somut bir devir kaydı yaz (asla genel \"dosyalar güncellendi\" yazma):\n"
            f"   `{cli_cmd} hook session-end{proj_flag} --summary \"<ne değişti ve neden>\" --decision \"<temel karar>\" "
            "--thread \"<Konu>: <güncel durum>\" --file <yol>`\n"
            "   (Oturum kimliği `EXOMIND_SESSION_ID` üzerinden otomatik bağlanır; biliyorsan `--session-id <id>` ekle. "
            "Aynı oturum için ikinci bir devir kaydı yazma.)\n"
            f"4. **Konu Yönetimi:** Biten konuları `{cli_cmd} thread close \"<Konu>\" --note \"<sonuç>\"` ile kapat; "
            f"açık konuları `{cli_cmd} threads` ile gör.\n"
            "5. **Kasa ve Bilgi Notları:** `recall` sonucu `[VAULT & KNOWLEDGE NOTES]` / `vault_notes` döndürdüğünde, "
            "yanıt vermeden önce eşleşen kaynak `.md` dosyasını oku.\n"
            f"6. **Doğrulama:** `memory.sqlite` dosyasını elle düzenleme. Sağlık için `{cli_cmd} doctor`, "
            f"salt-okunur doğruluk denetimi için `{cli_cmd} audit` kullan.\n"
            f"7. **Güncelleme ve Geri Alma:** Kullanıcı ExoMind'ı güncellemeni istediğinde `{cli_cmd} update --yes` çalıştır "
            "(paketi yükseltir, yönetilen ayarları yedekler, kanca/MCP'leri yeniler ve kullanıcı hafızasına dokunmadan şemayı günceller); "
            f"gerekirse `{cli_cmd} rollback` kullan."
        )
    return (
        "## ExoMind Local Memory Protocol\n"
        f"1. **Session Start:** If memory context was not auto-injected, run `{cli_cmd} hook session-start{proj_flag}`. "
        f"Obey all pinned `M_rule` invariants. If a `Memory hygiene:` line appears, run `{cli_cmd} compact` before heavy memory writes.\n"
        f"2. **Capture Rules Immediately:** When the user states a permanent constraint or corrects you, save it right away: "
        f"`{cli_cmd} remember --rule \"<rule>\"` (or `{cli_cmd} supersede <id> \"<new rule>\"` to replace an old one). "
        "Never turn one-off requests into permanent rules.\n"
        "3. **Lifecycle Hooks (6 Hooks) & Closeout:** Supported agents wire `session-start`, `user-prompt`, `post-tool`, `pre-compact`, `stop`, and `session-end` automatically; "
        "before your final reply, only when meaningful work finished (not for one-line/trivial edits), record a concrete handoff (never generic \"updated files\"):\n"
        f"   `{cli_cmd} hook session-end{proj_flag} --summary \"<what changed & why>\" --decision \"<key decision>\" "
        "--thread \"<Topic>: <current state>\" --file <path>`\n"
        "   (The session is bound automatically via `EXOMIND_SESSION_ID`; add `--session-id <id>` when you know it. "
        "Never write a second handoff for the same session.)\n"
        f"4. **Manage Threads:** Close completed topics with `{cli_cmd} thread close \"<Topic>\" --note \"<outcome>\"`. "
        f"Inspect open work with `{cli_cmd} threads`.\n"
        "5. **Vault & Knowledge Notes:** When `recall` returns `[VAULT & KNOWLEDGE NOTES]` / `vault_notes`, "
        "read the matched source `.md` file(s) before answering.\n"
        f"6. **Verify Health:** Never edit `memory.sqlite` directly. Use `{cli_cmd} doctor` for health or "
        f"`{cli_cmd} audit` for read-only truth checks.\n"
        f"7. **Updates & Rollback:** When the user asks to update ExoMind, run `{cli_cmd} update --yes` "
        "(upgrades package, backs up managed configs, re-wires hooks/MCP, and migrates workspace safely without touching memory); "
        f"use `{cli_cmd} rollback` if needed."
    )


def _load_json_dict(path: Path) -> dict[str, Any]:
    """Safely load a JSON object from ``path`` (UTF-8 BOM tolerant), returning ``{}`` on missing/corrupt/non-dict."""
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _read_install_json(path: Path, field: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    if not raw:
        return {}

    def invalid_constant(value: str) -> None:
        raise ValueError(f"unexpected constant {value}")

    try:
        data = json.loads(raw.decode("utf-8-sig"), parse_constant=invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if data.get(field) is None:
        data.pop(field, None)
    if field in data and not isinstance(data[field], dict):
        raise ValueError(f"{path}: expected '{field}' to be an object")
    return data


def _validate_hook_events(path: Path, events: dict[str, Any], managed: set[str]) -> None:
    for event, entries in events.items():
        if event not in managed:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"{path}: expected '{event}' to be an array of hooks")
        for entry in entries:
            handlers = entry.get("hooks", []) if isinstance(entry, dict) else None
            if not isinstance(handlers, list) or not all(isinstance(h, dict) for h in handlers):
                raise ValueError(f"{path}: invalid hook entry in '{event}'")


def _platform_hook_timeout(event_name: str) -> int:
    """Platform-safe hook timeout: 10s for SessionEnd, 20s on Windows / 5s on POSIX for other events.

    Claude Code cancels SessionEnd hooks after 1.5s unless a per-hook ``timeout`` raises the budget; the
    passive handoff capture (transcript parse + Last-Session/receipt write) needs more than 3s on Windows.
    """
    if event_name == "SessionEnd":
        return 10
    return 20 if os.name == "nt" else 5


def _upsert_hooks_json(
    path: Path,
    events: Sequence[tuple[str, ...]],
    *,
    timeout: int | None = None,
    extra_handler_fields: dict[str, dict[str, Any]] | None = None,
    event_timeouts: dict[str, int] | None = None,
) -> str:
    """Idempotently upsert ExoMind hook entries into a Claude/Codex ``hooks`` JSON file.

    ``extra_handler_fields`` maps an event name to extra keys merged into ExoMind's handler for that
    event (e.g. Codex ``additionalContextLimit``); harnesses that do not know a key ignore it.
    """
    existed = path.exists()
    data = _read_install_json(path, "hooks")
    hooks = data.setdefault("hooks", {})
    _validate_hook_events(path, hooks, {event[0] for event in events})

    def _upsert_event(event_name: str, cmd: str, matcher: str = "", handler_if: str | None = None) -> None:
        entries = hooks.setdefault(event_name, [])
        ev_timeout = (event_timeouts or {}).get(event_name, timeout)
        for entry in entries:
            for h in entry.get("hooks", []):
                if "exomind hook" in str(h.get("command", "")) and h.get("if") == handler_if:
                    h["type"] = "command"
                    h["command"] = cmd
                    if ev_timeout is not None:
                        h["timeout"] = ev_timeout
                    h.update((extra_handler_fields or {}).get(event_name, {}))
                    entry["matcher"] = matcher
                    return
        handler: dict[str, Any] = {"type": "command", "command": cmd}
        if handler_if:
            handler["if"] = handler_if
        if ev_timeout is not None:
            handler["timeout"] = ev_timeout
        handler.update((extra_handler_fields or {}).get(event_name, {}))
        entries.append({"matcher": matcher, "hooks": [handler]})

    for ev in events:
        event_name, cmd, matcher = ev[0], ev[1], ev[2]
        _upsert_event(event_name, cmd, matcher, ev[3] if len(ev) > 3 else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return "updated" if existed else "configured"


def _parse_install_toml(path: Path, text: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid TOML ({exc})") from exc


def _read_install_toml(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return "", {}
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: invalid TOML encoding ({exc})") from exc
    return text, _parse_install_toml(path, text)


def _parse_edited_toml(path: Path, text: str, setting: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except ValueError as exc:
        raise ValueError(f"{path}: cannot edit this form of the file; add `{setting}` by hand and run again") from exc


def _upsert_codex_features_hooks_toml(toml_path: Path, *, check_only: bool = False) -> str:
    """Idempotently ensure ``[features]`` has ``hooks = true`` in ``.codex/config.toml`` without clobbering other keys or sections."""
    if not toml_path.exists():
        if check_only:
            return "configured"
        toml_path.parent.mkdir(parents=True, exist_ok=True)
        toml_path.write_text("[features]\nhooks = true\n", encoding="utf-8")
        return "configured"

    existing, parsed = _read_install_toml(toml_path)
    features = parsed.get("features")
    if isinstance(features, dict) and features.get("hooks") is True:
        if not check_only:
            toml_path.write_bytes(existing.encode("utf-8"))
        return "updated"
    feat_match = re.search(r"""(?m)^[ \t]*\[[ \t]*(?:features|"features"|'features')[ \t]*\][ \t]*(?:#[^\r\n]*)?(?=\r?$)""", existing)
    if not feat_match:
        if not existing.strip():
            if check_only:
                return "updated"
            toml_path.write_text("[features]\nhooks = true\n", encoding="utf-8")
            return "updated"
        nl = "\r\n" if "\r\n" in existing else "\n"
        sep = nl if existing.endswith(("\n", "\r\n")) else f"{nl}{nl}"
        updated = f"{existing}{sep}[features]{nl}hooks = true{nl}"
        _parse_edited_toml(toml_path, updated, "features.hooks = true")
        if not check_only:
            toml_path.write_bytes(updated.encode("utf-8"))
        return "updated"

    body_start = feat_match.end()
    next_tbl = re.search(r"(?m)^[ \t]*\[", existing[body_start:])
    body_end = body_start + next_tbl.start() if next_tbl else len(existing)
    section_body = existing[body_start:body_end]

    hooks_re = re.compile(r"""(?m)^([ \t]*(?:hooks|"hooks"|'hooks')[ \t]*=[ \t]*)([^\r\n#]*?)([ \t]*(?:#[^\r\n]*)?)(\r?)$""")
    if hooks_re.search(section_body):
        new_body = hooks_re.sub(r"\g<1>true\3\4", section_body, count=1)
    elif section_body.startswith("\r\n"):
        new_body = "\r\nhooks = true" + section_body
    elif section_body.startswith("\n"):
        new_body = "\nhooks = true" + section_body
    elif section_body:
        nl = "\r\n" if "\r\n" in existing else "\n"
        new_body = f"{nl}hooks = true{nl}" + section_body
    else:
        nl = "\r\n" if "\r\n" in existing else "\n"
        new_body = f"{nl}hooks = true{nl}"

    updated = existing[:body_start] + new_body + existing[body_end:]
    if not updated.endswith(("\n", "\r\n")):
        updated += "\r\n" if "\r\n" in existing else "\n"
    new_features = _parse_edited_toml(toml_path, updated, "features.hooks = true").get("features")
    if not isinstance(new_features, dict) or new_features.get("hooks") is not True:
        raise ValueError(f"{toml_path}: could not set features.hooks")
    if not check_only:
        toml_path.write_bytes(updated.encode("utf-8"))
    return "updated"


def _shell_cli_prefixes(cli_cmd: str) -> list[str]:
    """Command prefixes an agent may type for ExoMind: always ``exomind`` plus the resolved CLI form."""
    out = ["exomind"]
    raw = (cli_cmd or "").strip()
    unquoted = raw.replace('"', "").strip()
    # Re-gate N3: an agent may type a spaced path quoted or not -> emit both forms
    for cand in (raw, unquoted):
        if cand and cand not in out:
            out.append(cand)
    return out


def _install_claude_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    settings_path = base_dir / ".claude" / "settings.json"
    claude_events = [
        ("SessionStart", f"{cli_cmd} hook session-start{proj_flag} --harness claude", ""),
        ("UserPromptSubmit", f"{cli_cmd} hook user-prompt{proj_flag} --harness claude", ""),
        (
            "PostToolUse",
            f"{cli_cmd} hook post-tool{proj_flag} --harness claude",
            CLAUDE_POST_TOOL_MATCHER,
        ),
        # Shell `exomind remember|receipt|hook session-end` (N8): `if` keeps every other command hook-free.
        # S5: patterns follow the resolved CLI too (absolute path, `uvx exomind`, `python -m exomind`).
        *(
            ("PostToolUse", f"{cli_cmd} hook post-tool{proj_flag} --harness claude", shell, f"{shell}({prefix} *)")
            for prefix in _shell_cli_prefixes(cli_cmd)
            for shell in ("Bash", "PowerShell")
        ),
        ("PreCompact", f"{cli_cmd} hook pre-compact{proj_flag} --harness claude", ""),
        ("Stop", f"{cli_cmd} hook stop{proj_flag} --harness claude", ""),
        ("SessionEnd", f"{cli_cmd} hook session-end{proj_flag} --harness claude", ""),
    ]
    _upsert_hooks_json(
        settings_path,
        claude_events,
        event_timeouts={ev[0]: _platform_hook_timeout(ev[0]) for ev in claude_events},
    )

    claude_md = base_dir / "CLAUDE.md"
    md_status = _upsert_marked_block(claude_md, _protocol_markdown(lang, "exomind", proj_flag))
    return [
        {"agent": "claude", "file": str(settings_path), "status": "configured"},
        {"agent": "claude", "file": str(claude_md), "status": md_status},
    ]


def _install_codex_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    hooks_path = base_dir / ".codex" / "hooks.json"
    codex_events = [
        ("SessionStart", f"{cli_cmd} hook session-start{proj_flag} --harness codex", ""),
        ("UserPromptSubmit", f"{cli_cmd} hook user-prompt{proj_flag} --harness codex", ""),
        (
            "PostToolUse",
            f"{cli_cmd} hook post-tool{proj_flag} --harness codex",
            "Edit|Write|apply_patch|MultiEdit|NotebookEdit",
        ),
        ("PreCompact", f"{cli_cmd} hook pre-compact{proj_flag} --harness codex", ""),
        ("Stop", f"{cli_cmd} hook stop{proj_flag} --harness codex", ""),
        ("SessionEnd", f"{cli_cmd} hook session-end{proj_flag} --harness codex", ""),
    ]
    has_path_cmd = ("/" in cli_cmd) or ("\\" in cli_cmd)
    extra_fields: dict[str, dict[str, Any]] = {}
    for ev, cmd, _matcher in codex_events:
        ef: dict[str, Any] = {}
        if ev in ("SessionStart", "UserPromptSubmit", "PostToolUse", "PreCompact"):
            ef["additionalContextLimit"] = 0
        if os.name == "nt" and has_path_cmd:
            ef["commandWindows"] = cmd
        if ef:
            extra_fields[ev] = ef

    hooks_status = _upsert_hooks_json(
        hooks_path,
        codex_events,
        event_timeouts={ev: _platform_hook_timeout(ev) for ev, _, _ in codex_events},
        # Codex clips hook context at ~2,500 tokens by default; 0 = deliver in full. ExoMind already
        # bounds its own output (memory_policy.HARNESS_CONTEXT_CHAR_CEILINGS["codex"]).
        extra_handler_fields=extra_fields,
    )

    agents_md = base_dir / "AGENTS.md"
    md_status = _upsert_marked_block(agents_md, _protocol_markdown(lang, "exomind", proj_flag))
    config_toml = base_dir / ".codex" / "config.toml"
    toml_status = _upsert_codex_features_hooks_toml(config_toml)

    return [
        {"agent": "codex", "file": str(agents_md), "status": md_status},
        {"agent": "codex", "file": str(hooks_path), "status": hooks_status},
        {"agent": "codex", "file": str(config_toml), "status": toml_status},
    ]


def _install_cursor_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    mdc_path = base_dir / ".cursor" / "rules" / "exomind.mdc"
    mdc_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "---\n"
        "description: ExoMind local-first memory continuity & invariant rule enforcement\n"
        "alwaysApply: true\n"
        "---\n\n"
        + _protocol_markdown(lang, "exomind", proj_flag)
        + "\n"
    )
    mdc_path.write_text(content, encoding="utf-8")
    return [{"agent": "cursor", "file": str(mdc_path), "status": "configured"}]


def _install_opencode_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    del lang
    extra_args = proj_flag.split() if proj_flag.strip() else []
    python_bin = json.dumps(_extract_executable_from_cmd(cli_cmd)) if cli_cmd != "exomind" else "null"
    js_path = base_dir / ".opencode" / "plugins" / "exomind.js"
    js_path.parent.mkdir(parents=True, exist_ok=True)
    extra_args_json = json.dumps(extra_args)
    content = f"""// ExoMind OpenCode lifecycle plugin (executable ESM, OpenCode 1.x + 2.x compatible, cross-OS portable)
import {{ execFileSync }} from "node:child_process";

const EXOMIND_BIN = process.env.EXOMIND_BIN || "exomind";
const EXOMIND_PYTHON = {python_bin};
const PROJECT_ARGS = {extra_args_json};

function runExoMind(subArgs, cwd, stdinPayload) {{
  const input = stdinPayload ? JSON.stringify(stdinPayload) : undefined;
  const opts = {{
    cwd,
    input,
    encoding: "utf8",
    stdio: ["pipe", "pipe", "pipe"],
    timeout: 5000,
  }};
  const candidates = [
    [EXOMIND_BIN, [...subArgs, ...PROJECT_ARGS]],
    ...(EXOMIND_PYTHON ? [[EXOMIND_PYTHON, ["-m", "exomind", ...subArgs, ...PROJECT_ARGS]]] : []),
    ["python3", ["-m", "exomind", ...subArgs, ...PROJECT_ARGS]],
    ["python", ["-m", "exomind", ...subArgs, ...PROJECT_ARGS]],
  ];
  for (const [bin, args] of candidates) {{
    try {{
      return execFileSync(bin, args, opts);
    }} catch (err) {{
      if (err && (err.code === "ENOENT" || err.code === "EACCES")) {{
        continue;
      }}
      return "";
    }}
  }}
  return "";
}}

function runExoMindJson(subArgs, cwd, stdinPayload) {{
  const raw = runExoMind(subArgs, cwd, stdinPayload);
  if (!raw || !raw.trim()) return null;
  try {{
    return JSON.parse(raw);
  }} catch (_err) {{
    return null;
  }}
}}

function extractAdditionalContext(payload) {{
  const ctx = payload?.hookSpecificOutput?.additionalContext;
  return typeof ctx === "string" && ctx.trim() ? ctx.trim() : "";
}}

function extractPromptText(input, output) {{
  if (typeof input?.prompt === "string" && input.prompt.trim()) return input.prompt.trim();
  const parts = output?.parts;
  if (Array.isArray(parts)) {{
    const texts = parts
      .filter((p) => p && p.type === "text" && typeof p.text === "string")
      .map((p) => p.text.trim())
      .filter(Boolean);
    if (texts.length) return texts.join(" ");
  }}
  const msgContent = output?.message?.content;
  if (typeof msgContent === "string" && msgContent.trim()) return msgContent.trim();
  return "";
}}

export const ExoMindPlugin = async ({{ directory }}) => {{
  const workDir = directory || process.cwd();
  const childSessions = new Set();
  const startedSessions = new Set();
  const pendingSystemInjects = new Map();

  function getSessionId(obj, fallback = "default") {{
    const sid = obj?.sessionID || obj?.session_id || obj?.properties?.info?.id || obj?.properties?.id || obj?.id;
    return typeof sid === "string" && sid.trim() ? sid.trim() : fallback;
  }}

  function isChildSession(obj, sid) {{
    const parentID = obj?.parentID || obj?.properties?.info?.parentID || obj?.properties?.parentID;
    if (parentID) {{
      if (sid) childSessions.add(sid);
      return true;
    }}
    return Boolean(sid && childSessions.has(sid));
  }}

  function queueSystemInject(sid, text) {{
    if (!text) return;
    const prev = pendingSystemInjects.get(sid) || [];
    prev.push(text);
    pendingSystemInjects.set(sid, prev);
  }}

  return {{
    event: async ({{ event }}) => {{
      if (!event || !event.type) return;
      const info = event.properties?.info || event.properties || {{}};
      const sid = getSessionId(event);
      if (isChildSession(event, sid) || info.parentID) {{
        childSessions.add(sid);
        return;
      }}
      if (event.type === "session.created") {{
        startedSessions.add(sid);
        const res = runExoMindJson(["hook", "session-start", "--harness", "opencode"], workDir, {{
          session_id: sid,
          cwd: workDir,
          hook_event_name: "SessionStart",
        }});
        queueSystemInject(sid, extractAdditionalContext(res));
      }} else if (event.type === "session.compacted") {{
        const res = runExoMindJson(["hook", "pre-compact", "--harness", "opencode"], workDir, {{
          session_id: sid,
          cwd: workDir,
          hook_event_name: "PreCompact",
        }});
        queueSystemInject(sid, extractAdditionalContext(res));
      }} else if (event.type === "session.deleted") {{
        pendingSystemInjects.delete(sid);
        startedSessions.delete(sid);
        childSessions.delete(sid);
        runExoMindJson(["hook", "session-end", "--harness", "opencode"], workDir, {{
          session_id: sid,
          cwd: workDir,
          hook_event_name: "SessionEnd",
          summary: info.title || "OpenCode session closed",
        }});
      }}
    }},

    "chat.message": async (input, output) => {{
      const sid = getSessionId(input);
      if (isChildSession(input, sid)) return;
      const promptText = extractPromptText(input, output);
      if (!promptText) return;
      const res = runExoMindJson(["hook", "user-prompt", "--harness", "opencode"], workDir, {{
        session_id: sid,
        prompt: promptText,
        cwd: workDir,
        hook_event_name: "UserPromptSubmit",
      }});
      const ctx = extractAdditionalContext(res);
      if (ctx) {{
        if (output && Array.isArray(output.system)) {{
          output.system.push(ctx);
        }} else {{
          queueSystemInject(sid, ctx);
        }}
      }}
    }},

    "experimental.chat.system.transform": async (input, output) => {{
      const sid = getSessionId(input);
      if (isChildSession(input, sid)) return;
      if (!output) return;
      if (!Array.isArray(output.system)) output.system = [];
      if (!startedSessions.has(sid)) {{
        startedSessions.add(sid);
        const startRes = runExoMindJson(["hook", "session-start", "--harness", "opencode"], workDir, {{
          session_id: sid,
          cwd: workDir,
          hook_event_name: "SessionStart",
        }});
        const startCtx = extractAdditionalContext(startRes);
        if (startCtx) output.system.push(startCtx);
      }}
      const queued = pendingSystemInjects.get(sid);
      if (queued && queued.length) {{
        for (const chunk of queued) {{
          output.system.push(chunk);
        }}
        pendingSystemInjects.delete(sid);
      }}
      const promptText = extractPromptText(input, output);
      if (promptText) {{
        const upRes = runExoMindJson(["hook", "user-prompt", "--harness", "opencode"], workDir, {{
          session_id: sid,
          prompt: promptText,
          cwd: workDir,
          hook_event_name: "UserPromptSubmit",
        }});
        const upCtx = extractAdditionalContext(upRes);
        if (upCtx) output.system.push(upCtx);
      }}
    }},

    "experimental.session.compacting": async (input, output) => {{
      const sid = getSessionId(input);
      if (isChildSession(input, sid)) return;
      const res = runExoMindJson(["hook", "pre-compact", "--harness", "opencode"], workDir, {{
        session_id: sid,
        cwd: workDir,
        hook_event_name: "PreCompact",
      }});
      const ctx = extractAdditionalContext(res);
      if (!ctx) return;
      if (output && Array.isArray(output.context)) {{
        output.context.push(ctx);
      }} else if (output && Array.isArray(output.system)) {{
        output.system.push(ctx);
      }} else {{
        queueSystemInject(sid, ctx);
      }}
    }},

    "tool.execute.after": async (input, output) => {{
      const sid = getSessionId(input);
      if (isChildSession(input, sid)) return;
      const toolName = String(input?.tool || input?.name || "");
      if (!/edit|write|patch/i.test(toolName)) return;
      const toolInput = input?.args || output?.args || input?.input || {{}};
      const res = runExoMindJson(["hook", "post-tool", "--harness", "opencode"], workDir, {{
        session_id: sid,
        tool_name: toolName,
        tool_input: toolInput,
        error: output?.error || undefined,
        cwd: workDir,
        hook_event_name: "PostToolUse",
      }});
      const ctx = extractAdditionalContext(res);
      if (ctx) queueSystemInject(sid, ctx);
    }},
  }};
}};

// OpenCode 2.x setup(ctx) API alongside 1.x server export
async function setup(ctx) {{
  const workDir = ctx?.location?.directory || ctx?.directory || process.cwd();
  const childSessions = new Set();
  const startedSessions = new Set();
  const pendingSystemInjects = new Map();

  function queueSystemInject(sid, text) {{
    if (!text) return;
    const prev = pendingSystemInjects.get(sid) || [];
    prev.push(text);
    pendingSystemInjects.set(sid, prev);
  }}

  async function isChild(sid) {{
    if (!sid) return false;
    if (childSessions.has(sid)) return true;
    try {{
      const session = await ctx?.session?.get?.({{ sessionID: sid }});
      if (session?.parentID) {{
        childSessions.add(sid);
        return true;
      }}
    }} catch (_err) {{}}
    return false;
  }}

  const hook = async (reg) => {{
    try {{
      await reg();
    }} catch (_err) {{}}
  }};

  await hook(() =>
    ctx.session.hook("prompt", async (event) => {{
      const sid = event?.sessionID;
      if (!sid || (await isChild(sid))) return;
      const text = typeof event?.prompt?.text === "string" ? event.prompt.text.trim() : "";
      if (!startedSessions.has(sid)) {{
        startedSessions.add(sid);
        const startRes = runExoMindJson(["hook", "session-start", "--harness", "opencode"], workDir, {{
          session_id: sid,
          prompt: text,
          cwd: workDir,
          hook_event_name: "SessionStart",
        }});
        queueSystemInject(sid, extractAdditionalContext(startRes));
        return;
      }}
      if (text) {{
        const upRes = runExoMindJson(["hook", "user-prompt", "--harness", "opencode"], workDir, {{
          session_id: sid,
          prompt: text,
          cwd: workDir,
          hook_event_name: "UserPromptSubmit",
        }});
        queueSystemInject(sid, extractAdditionalContext(upRes));
      }}
    }})
  );

  await hook(() =>
    ctx.session.hook("context", async (event) => {{
      const sid = event?.sessionID;
      if (!sid || (await isChild(sid)) || !Array.isArray(event?.system)) return;
      const queued = pendingSystemInjects.get(sid);
      if (queued && queued.length) {{
        for (const chunk of queued) event.system.push({{ type: "text", text: chunk }});
        pendingSystemInjects.delete(sid);
      }}
    }})
  );

  await hook(() =>
    ctx.tool.hook("execute.after", async (event) => {{
      const sid = event?.sessionID;
      if (!sid || (await isChild(sid)) || event?.status === "error") return;
      const toolName = String(event?.tool || "");
      if (!/edit|write|patch/i.test(toolName)) return;
      const res = runExoMindJson(["hook", "post-tool", "--harness", "opencode"], workDir, {{
        session_id: sid,
        tool_name: toolName,
        tool_input: event?.args || {{}},
        cwd: workDir,
        hook_event_name: "PostToolUse",
      }});
      const ctxText = extractAdditionalContext(res);
      if (ctxText) queueSystemInject(sid, ctxText);
    }})
  );

  await hook(() =>
    ctx.session.hook("compaction", async (event) => {{
      const sid = event?.sessionID;
      if (!sid || (await isChild(sid))) return;
      const res = runExoMindJson(["hook", "pre-compact", "--harness", "opencode"], workDir, {{
        session_id: sid,
        cwd: workDir,
        hook_event_name: "PreCompact",
      }});
      queueSystemInject(sid, extractAdditionalContext(res));
    }})
  );

  const controller = new AbortController();
  (async () => {{
    try {{
      for await (const event of ctx.event.subscribe({{ signal: controller.signal }})) {{
        const sid = event?.data?.sessionID;
        if (!sid) continue;
        if (event?.type === "session.deleted") {{
          pendingSystemInjects.delete(sid);
          startedSessions.delete(sid);
          childSessions.delete(sid);
          runExoMindJson(["hook", "session-end", "--harness", "opencode"], workDir, {{
            session_id: sid,
            cwd: workDir,
            hook_event_name: "SessionEnd",
          }});
        }}
      }}
    }} catch (_err) {{}}
  }})();

  return async () => {{
    controller.abort();
    for (const sid of [...startedSessions]) {{
      runExoMindJson(["hook", "session-end", "--harness", "opencode"], workDir, {{
        session_id: sid,
        cwd: workDir,
        hook_event_name: "SessionEnd",
      }});
    }}
    startedSessions.clear();
    pendingSystemInjects.clear();
  }};
}}

export default {{ id: "exomind", server: ExoMindPlugin, setup }};
"""
    js_path.write_text(content, encoding="utf-8")
    return [{"agent": "opencode", "file": str(js_path), "status": "configured"}]


def _hermes_plugin_files(project_slug: str | None) -> tuple[str, str]:
    """Build portable NousResearch hermes-agent plugin.yaml and __init__.py content."""
    from exomind import __version__

    plugin_yaml = (
        "name: exomind\n"
        f"version: {__version__}\n"
        "description: ExoMind local-first memory continuity, invariant rule enforcement, and budgeted MCDM recall for Hermes.\n"
        "provides_hooks:\n"
        "  - pre_llm_call\n"
        "  - on_session_finalize\n"
    )
    proj_args_lit = json.dumps(["--project", project_slug] if project_slug else [])
    plugin_init = f'''"""ExoMind plugin for Hermes Agent (NousResearch/hermes-agent)."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys

LOGGER = logging.getLogger(__name__)
HOOK_TIMEOUT = 20 if os.name == "nt" else 6
PROJECT_ARGS = {proj_args_lit}
UNATTENDED_PLATFORMS = frozenset({{
    "a2a", "cron", "telegram", "discord", "slack", "whatsapp", "signal", "matrix", "email", "sms", "webhook"
}})
REMINDER_EVERY = 15
_SESSION_TURNS: dict[str, dict[str, object]] = {{}}


def _resolve_exomind_argv(action: str) -> list[str]:
    env_bin = os.environ.get("EXOMIND_BIN", "").strip()
    if env_bin:
        return [env_bin, "hook", action, *PROJECT_ARGS, "--harness", "hermes"]
    path_bin = shutil.which("exomind")
    if path_bin:
        return [path_bin, "hook", action, *PROJECT_ARGS, "--harness", "hermes"]
    return [sys.executable, "-m", "exomind", "hook", action, *PROJECT_ARGS, "--harness", "hermes"]


def _run_exomind_hook(action: str, payload: dict, cwd: str | None = None) -> str:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    try:
        completed = subprocess.run(
            _resolve_exomind_argv(action),
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=HOOK_TIMEOUT,
            cwd=cwd or None,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("ExoMind Hermes hook transport failed (%s)", type(exc).__name__)
        return ""
    if completed.returncode != 0:
        LOGGER.warning("ExoMind Hermes hook exited with status %s", completed.returncode)
        return ""
    try:
        data = json.loads((completed.stdout or "{{}}").lstrip("\\ufeff"))
    except ValueError:
        LOGGER.warning("ExoMind Hermes hook returned invalid JSON")
        return ""
    specific = data.get("hookSpecificOutput") if isinstance(data, dict) else None
    text = specific.get("additionalContext") if isinstance(specific, dict) else None
    return text.strip() if isinstance(text, str) and text.strip() else ""


def _resolve_cwd(ctx: object, kw: dict) -> str:
    raw = kw.get("cwd")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    cwd_fn = getattr(ctx, "session_cwd", None)
    if callable(cwd_fn):
        try:
            val = cwd_fn()
            if isinstance(val, str) and val.strip():
                return val.strip()
        except Exception:
            pass
    env_dir = os.environ.get("EXOMIND_DIR", "").strip()
    if env_dir:
        return env_dir
    return os.getcwd()


def register(ctx) -> None:
    """Hermes plugin entry point registering pre_llm_call and on_session_finalize."""

    def pre_llm_call(**kw):
        session_id = kw.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            return None
        sid = session_id.strip()
        is_first = bool(kw.get("is_first_turn"))
        prompt = kw.get("user_message") if isinstance(kw.get("user_message"), str) else ""
        platform = str(kw.get("platform") or getattr(ctx, "platform", "") or "").strip().lower()
        info = _SESSION_TURNS.setdefault(sid, {{"turns": 0, "platform": platform}})
        if platform and not info.get("platform"):
            info["platform"] = platform
        turns = int(info.get("turns") or 0) + 1
        info["turns"] = turns
        eff_platform = str(info.get("platform") or platform)
        cwd = _resolve_cwd(ctx, kw)
        action = "session-start" if is_first else "user-prompt"
        event_name = "SessionStart" if is_first else "UserPromptSubmit"
        payload = {{
            "hook_event_name": event_name,
            "session_id": sid,
            "prompt": prompt,
            "cwd": cwd,
        }}
        if eff_platform:
            payload["platform"] = eff_platform
        text = _run_exomind_hook(action, payload, cwd=cwd)
        if turns % REMINDER_EVERY == 0 and eff_platform not in UNATTENDED_PLATFORMS:
            nudge = (
                "[ExoMind] Turn " + str(turns) + ". If meaningful work finished, record a handoff receipt with "
                '`exomind receipt --session-id ' + sid + ' --summary "<what changed and why>"`.'
            )
            text = (text + "\\n\\n" + nudge) if text else nudge
        return {{"context": text}} if text else None

    def on_session_finalize(**kw):
        session_id = kw.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            return None
        sid = session_id.strip()
        info = _SESSION_TURNS.pop(sid, {{}})
        platform = str(kw.get("platform") or info.get("platform") or "").strip().lower()
        cwd = _resolve_cwd(ctx, kw)
        payload = {{
            "hook_event_name": "SessionEnd",
            "session_id": sid,
            "cwd": cwd,
        }}
        if platform:
            payload["platform"] = platform
        _run_exomind_hook("session-end", payload, cwd=cwd)
        return None

    ctx.register_hook("pre_llm_call", pre_llm_call)
    ctx.register_hook("on_session_finalize", on_session_finalize)
'''
    return plugin_yaml, plugin_init


def _install_hermes_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
    *,
    project_slug: str | None = None,
    hermes_home: Path | str | None = None,
) -> list[dict[str, str]]:
    del lang
    yaml_path = base_dir / ".hermes" / "exomind-hooks.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    start_lit = json.dumps(f"{cli_cmd} hook session-start{proj_flag} --harness hermes")
    prompt_lit = json.dumps(f"{cli_cmd} hook user-prompt{proj_flag} --harness hermes")
    post_tool_lit = json.dumps(f"{cli_cmd} hook post-tool{proj_flag} --harness hermes")
    pre_compact_lit = json.dumps(f"{cli_cmd} hook pre-compact{proj_flag} --harness hermes")
    stop_lit = json.dumps(f"{cli_cmd} hook stop{proj_flag} --harness hermes")
    end_lit = json.dumps(f"{cli_cmd} hook session-end{proj_flag} --harness hermes")
    content = (
        "name: exomind-memory\n"
        "hooks:\n"
        f"  session_start: {start_lit}\n"
        f"  user_prompt: {prompt_lit}\n"
        f"  post_tool: {post_tool_lit}\n"
        f"  pre_compact: {pre_compact_lit}\n"
        f"  stop: {stop_lit}\n"
        f"  session_end: {end_lit}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    installed: list[dict[str, str]] = [{"agent": "hermes", "file": str(yaml_path), "status": "configured"}]

    resolved_home: Path | None = None
    if hermes_home is not None:
        resolved_home = Path(hermes_home).expanduser()
    else:
        env_home = os.environ.get("HERMES_HOME", "").strip()
        if env_home:
            resolved_home = Path(env_home).expanduser()
        else:
            default_home = Path.home() / ".hermes"
            if default_home.exists():
                resolved_home = default_home

    if resolved_home is not None:
        plugin_dir = resolved_home / "plugins" / "exomind"
        plugin_dir.mkdir(parents=True, exist_ok=True)
        plugin_yaml, plugin_init = _hermes_plugin_files(project_slug)
        manifest_path = plugin_dir / "plugin.yaml"
        init_path = plugin_dir / "__init__.py"
        manifest_status = "updated" if manifest_path.exists() else "configured"
        init_status = "updated" if init_path.exists() else "configured"
        manifest_path.write_text(plugin_yaml, encoding="utf-8")
        init_path.write_text(plugin_init, encoding="utf-8")
        installed.append({"agent": "hermes-plugin", "file": str(manifest_path), "status": manifest_status})
        installed.append({"agent": "hermes-plugin", "file": str(init_path), "status": init_status})

    return installed


def _install_antigravity_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    hooks_path = base_dir / ".agents" / "hooks.json"
    data = _read_install_json(hooks_path, "exomind")
    _validate_hook_events(hooks_path, data.get("exomind", {}), {"SessionStart", "PreInvocation", "PostToolUse", "Stop"})

    skill_path = base_dir / ".agents" / "skills" / "exomind" / "SKILL.md"
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "---\n"
        "name: exomind\n"
        "description: ExoMind local-first memory continuity, invariant rule enforcement, and budgeted MCDM recall.\n"
        "---\n\n"
        "# ExoMind Skill\n\n"
        + _protocol_markdown(lang, "exomind", proj_flag)
        + "\n"
    )
    skill_path.write_text(content, encoding="utf-8")

    ag_timeout = _platform_hook_timeout("PreInvocation")
    existed = "exomind" in data
    data["exomind"] = {
        **data.get("exomind", {}),
        "SessionStart": [
            {
                "type": "command",
                "command": f"{cli_cmd} hook session-start{proj_flag} --harness antigravity",
                "timeout": ag_timeout,
            }
        ],
        "PreInvocation": [
            {
                "type": "command",
                "command": f"{cli_cmd} hook pre-invocation{proj_flag} --harness antigravity",
                "timeout": ag_timeout,
            }
        ],
        "PostToolUse": [
            {
                "matcher": "^(?:write_to_file|replace_file_content|multi_replace_file_content|edit_file|write_file|code_action)$",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{cli_cmd} hook post-tool{proj_flag} --harness antigravity",
                        "timeout": ag_timeout,
                    }
                ],
            }
        ],
        "Stop": [
            {
                "type": "command",
                "command": f"{cli_cmd} hook stop{proj_flag} --harness antigravity",
                "timeout": ag_timeout,
            }
        ],
    }
    hooks_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return [
        {"agent": "antigravity", "file": str(skill_path), "status": "configured"},
        {"agent": "antigravity", "file": str(hooks_path), "status": "updated" if existed else "configured"},
    ]


def detect_workspace_agents(base_dir: Path | str, *, include_path_clis: bool = True) -> list[str]:
    """Detect coding agents present in ``base_dir`` (and optionally installed on PATH)."""
    root = Path(base_dir)
    found: list[str] = []

    checks = {
        "claude": (root / ".claude").exists() or (root / "CLAUDE.md").exists(),
        "codex": (root / "AGENTS.md").exists() or (root / ".codex").exists(),
        "cursor": (root / ".cursor").exists(),
        "opencode": (root / ".opencode").exists(),
        "hermes": (root / ".hermes").exists(),
        "antigravity": (root / ".agents").exists(),
    }
    for agent_name, present in checks.items():
        if present:
            found.append(agent_name)

    if include_path_clis:
        cli_map = {
            "claude": "claude",
            "codex": "codex",
            "cursor": "cursor",
            "opencode": "opencode",
            "antigravity": "agy",
        }
        for agent_name, binary in cli_map.items():
            if agent_name not in found and shutil.which(binary) is not None:
                found.append(agent_name)

    return found


def _upsert_codex_mcp_toml(toml_path: Path, command: str, args: Sequence[str], *, check_only: bool = False) -> str:
    """Idempotently write `[mcp_servers.exomind]` into `.codex/config.toml` without clobbering other settings."""
    cmd_lit = json.dumps(command, ensure_ascii=False)
    args_lit = json.dumps(list(args), ensure_ascii=False)
    block = (
        "# exomind:mcp:start\n"
        "[mcp_servers.exomind]\n"
        f"command = {cmd_lit}\n"
        f"args = {args_lit}\n"
        "# exomind:mcp:end\n"
    )
    if toml_path.exists():
        existing, parsed = _read_install_toml(toml_path)
        pattern = re.compile(r"(?ms)^# exomind:mcp:start[ \t]*\r?\n.*?^# exomind:mcp:end[ \t]*(?:\r?\n|$)")
        if pattern.search(existing):
            updated = pattern.sub(lambda _: block, existing, count=1)
        else:
            servers = parsed.get("mcp_servers")
            if isinstance(servers, dict) and "exomind" in servers:
                return "unchanged"
            sep = "\n" if existing.endswith("\n") or not existing else "\n\n"
            updated = existing + sep + block
        servers = _parse_edited_toml(toml_path, updated, "[mcp_servers.exomind]").get("mcp_servers")
        server = servers.get("exomind") if isinstance(servers, dict) else None
        if not isinstance(server, dict) or server.get("command") != command or server.get("args") != list(args):
            raise ValueError(f"{toml_path}: could not set mcp_servers.exomind")
        if not check_only:
            toml_path.write_bytes(updated.encode("utf-8"))
        return "updated"
    _parse_install_toml(toml_path, block)
    if check_only:
        return "configured"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(block, encoding="utf-8")
    return "configured"


def _remove_codex_mcp_toml(toml_path: Path) -> str:
    if not toml_path.exists():
        return "not_found"
    existing = toml_path.read_text(encoding="utf-8")
    pattern = re.compile(r"\n?# exomind:mcp:start.*?# exomind:mcp:end\n?", re.DOTALL)
    if not pattern.search(existing):
        return "not_found"
    cleaned = pattern.sub("", existing).strip()
    if cleaned:
        toml_path.write_text(cleaned + "\n", encoding="utf-8")
        return "cleaned"
    toml_path.unlink()
    return "removed"


# Files that hold the ExoMind command of each agent (Cursor rules and the OpenCode plugin contain no such path)
_HOOK_COMMAND_FILES: dict[str, str] = {
    "claude": ".claude/settings.json",
    "codex": ".codex/hooks.json",
    "hermes": ".hermes/exomind-hooks.yaml",
    "antigravity": ".agents/hooks.json",
}


def _uses_portable_command(path: Path) -> bool:
    """True when an installed hook or MCP config calls plain ``exomind`` instead of an absolute path."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return False
    return re.search(r'"exomind hook |"?command"?\s*[:=]\s*"exomind"', text) is not None


def install_mcp_config(
    base_dir: Path | str,
    *,
    targets: Sequence[str] = ("claude",),
    project_slug: str | None = None,
    keep_portable: bool = False,
) -> list[dict[str, str]]:
    """Idempotently wire ``exomind mcp`` into `.mcp.json`, `.cursor/mcp.json` (Cursor), and `.codex/config.toml` (Codex).

    ``keep_portable`` leaves a config that already calls plain ``exomind`` portable, even when ``exomind`` is not
    on the PATH of this process: the file may be synced to other machines.
    """
    root = Path(base_dir).resolve()
    cli_cmd, py_exe, py_args = resolve_exomind_command(base_dir=root)
    if cli_cmd == "exomind":
        mcp_cmd = "exomind"
        mcp_args = ["mcp"]
        if project_slug:
            mcp_args.extend(["--project", project_slug])
    else:
        mcp_cmd = py_exe
        mcp_args = [*py_args, "mcp", "--dir", str(root)]
        if project_slug:
            mcp_args.extend(["--project", project_slug])
    portable_args = ["mcp", *(["--project", project_slug] if project_slug else [])]

    def command_for(path: Path) -> tuple[str, list[str]]:
        if keep_portable and _uses_portable_command(path):
            return "exomind", portable_args
        return mcp_cmd, mcp_args

    config_paths = [root / ".mcp.json"]
    if "cursor" in targets or "all" in targets:
        config_paths.append(root / ".cursor" / "mcp.json")

    configs = [(path, _read_install_json(path, "mcpServers")) for path in config_paths]
    for path, data in configs:
        if not all(isinstance(server, dict) for server in data.get("mcpServers", {}).values()):
            raise ValueError(f"{path}: expected MCP server entries to be objects")

    installed: list[dict[str, str]] = []
    codex_config = None
    if "codex" in targets or "all" in targets:
        codex_toml = root / ".codex" / "config.toml"
        st = _upsert_codex_mcp_toml(codex_toml, *command_for(codex_toml))
        codex_config = {"agent": "codex-mcp", "file": str(codex_toml), "status": st}
    for cfg_path, data in configs:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        servers = data.setdefault("mcpServers", {})
        existed = "exomind" in servers
        command, args = command_for(cfg_path)
        servers["exomind"] = {"command": command, "args": args}
        cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        installed.append(
            {
                "agent": "mcp",
                "file": str(cfg_path),
                "status": "updated" if existed else "configured",
            }
        )

    if codex_config is not None:
        installed.append(codex_config)

    return installed


def install_agent_hooks(
    base_dir: Path | str,
    *,
    agent: AgentTarget = "all",
    project_slug: str | None = None,
    auto: bool = False,
    mcp: bool = False,
    hermes_home: Path | str | None = None,
    keep_portable: bool = False,
) -> dict[str, Any]:
    """Idempotently install native automatic ExoMind hook configs for one, detected (`--auto`), or all agents.

    ``keep_portable``: see :func:`install_mcp_config`.
    """
    root = Path(base_dir)
    proj_flag = f" --project {project_slug}" if project_slug else ""
    cli_cmd, _, _ = resolve_exomind_command(base_dir=root)
    lang = _workspace_language(root, project_slug)

    if auto or agent == "auto":
        targets = detect_workspace_agents(root)
        effective_agent = "auto"
    elif agent == "all":
        targets = list(ALL_AGENTS)
        effective_agent = "all"
    else:
        targets = [agent]
        effective_agent = agent

    if "codex" in targets:
        # Check both edits before any file is written.
        codex_toml = root / ".codex" / "config.toml"
        _upsert_codex_features_hooks_toml(codex_toml, check_only=True)
        if mcp:
            _upsert_codex_mcp_toml(codex_toml, "exomind", ["mcp"], check_only=True)

    installers = {
        "claude": _install_claude_hooks,
        "codex": _install_codex_hooks,
        "cursor": _install_cursor_hooks,
        "opencode": _install_opencode_hooks,
        "hermes": lambda b, pf, cmd, lg: _install_hermes_hooks(
            b, pf, cmd, lg, project_slug=project_slug, hermes_home=hermes_home
        ),
        "antigravity": _install_antigravity_hooks,
    }
    installed: list[dict[str, str]] = []
    for t in targets:
        if t not in installers:
            raise ValueError(f"Unsupported agent target: {t}")
        command_file = _HOOK_COMMAND_FILES.get(t)
        stay_portable = keep_portable and command_file is not None and _uses_portable_command(root / command_file)
        installed.extend(installers[t](root, proj_flag, "exomind" if stay_portable else cli_cmd, lang))

    if mcp:
        installed.extend(
            install_mcp_config(
                root, targets=targets or ("claude",), project_slug=project_slug, keep_portable=keep_portable
            )
        )

    return {
        "base_dir": str(root),
        "agent": effective_agent,
        "targets": targets,
        "command": cli_cmd,
        "mcp_enabled": bool(mcp),
        "installed": installed,
    }


def _remove_exomind_from_hooks_json(path: Path, *, delete_when_empty: bool) -> str | None:
    """Remove ExoMind hook entries from a Claude/Codex ``hooks`` JSON file without clobbering other hooks."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return None

    changed = False
    for ev in list(hooks.keys()):
        entries = hooks[ev]
        if not isinstance(entries, list):
            continue
        filtered = [
            e
            for e in entries
            if not (
                isinstance(e, dict)
                and any(
                    isinstance(h, dict) and "exomind hook" in str(h.get("command", ""))
                    for h in (e.get("hooks") if isinstance(e.get("hooks"), list) else [])
                )
            )
        ]
        if len(filtered) != len(entries):
            changed = True
        if filtered:
            hooks[ev] = filtered
        else:
            del hooks[ev]

    if delete_when_empty and not hooks and len(data) <= 1:
        path.unlink()
        return "removed"
    if changed or not delete_when_empty:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return "cleaned"
    return None


def _has_exomind_hooks_json(path: Path) -> bool:
    """Return True if ``path`` is a valid JSON object containing at least one ``exomind hook`` handler."""
    data = _load_json_dict(path)
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return False
    for ev_entries in hooks.values():
        if not isinstance(ev_entries, list):
            continue
        for entry in ev_entries:
            if not isinstance(entry, dict):
                continue
            sub_hooks = entry.get("hooks")
            if not isinstance(sub_hooks, list):
                continue
            for h in sub_hooks:
                if isinstance(h, dict) and "exomind hook" in str(h.get("command", "")):
                    return True
    return False


def uninstall_agent_hooks(
    base_dir: Path | str,
    *,
    agent: AgentTarget = "all",
    remove_mcp: bool = False,
) -> dict[str, Any]:
    """Cleanly remove ExoMind hook blocks/files without damaging user-authored rules or settings."""
    root = Path(base_dir)
    targets = list(ALL_AGENTS) if agent in ("all", "auto") else [agent]
    removed: list[dict[str, str]] = []

    for t in targets:
        if t not in ALL_AGENTS:
            raise ValueError(f"Unsupported agent target: {t}")
        if t == "claude":
            settings_path = root / ".claude" / "settings.json"
            st_json = _remove_exomind_from_hooks_json(settings_path, delete_when_empty=False)
            if st_json is not None:
                removed.append({"agent": "claude", "file": str(settings_path), "status": st_json})
            st = _remove_marked_block(root / "CLAUDE.md")
            if st != "not_found":
                removed.append({"agent": "claude", "file": str(root / "CLAUDE.md"), "status": st})
        elif t == "codex":
            st = _remove_marked_block(root / "AGENTS.md")
            if st != "not_found":
                removed.append({"agent": "codex", "file": str(root / "AGENTS.md"), "status": st})
            codex_hooks_path = root / ".codex" / "hooks.json"
            st_codex_json = _remove_exomind_from_hooks_json(codex_hooks_path, delete_when_empty=True)
            if st_codex_json is not None:
                removed.append({"agent": "codex", "file": str(codex_hooks_path), "status": st_codex_json})
        elif t == "cursor":
            p = root / ".cursor" / "rules" / "exomind.mdc"
            if p.exists():
                p.unlink()
                removed.append({"agent": "cursor", "file": str(p), "status": "removed"})
        elif t == "opencode":
            p = root / ".opencode" / "plugins" / "exomind.js"
            if p.exists():
                p.unlink()
                removed.append({"agent": "opencode", "file": str(p), "status": "removed"})
        elif t == "hermes":
            p = root / ".hermes" / "exomind-hooks.yaml"
            if p.exists():
                p.unlink()
                removed.append({"agent": "hermes", "file": str(p), "status": "removed"})
        elif t == "antigravity":
            p = root / ".agents" / "skills" / "exomind" / "SKILL.md"
            if p.exists():
                p.unlink()
                removed.append({"agent": "antigravity", "file": str(p), "status": "removed"})
            hooks_path = root / ".agents" / "hooks.json"
            if hooks_path.exists():
                try:
                    ag_data = json.loads(hooks_path.read_text(encoding="utf-8"))
                    if isinstance(ag_data, dict) and "exomind" in ag_data:
                        del ag_data["exomind"]
                        if ag_data:
                            hooks_path.write_text(
                                json.dumps(ag_data, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8",
                            )
                            removed.append({"agent": "antigravity", "file": str(hooks_path), "status": "cleaned"})
                        else:
                            hooks_path.unlink()
                            removed.append({"agent": "antigravity", "file": str(hooks_path), "status": "removed"})
                except Exception:
                    pass

    if remove_mcp:
        for cfg_path in (root / ".mcp.json", root / ".cursor" / "mcp.json"):
            if cfg_path.exists():
                try:
                    data = json.loads(cfg_path.read_text(encoding="utf-8"))
                    servers = data.get("mcpServers", {})
                    if isinstance(servers, dict) and "exomind" in servers:
                        del servers["exomind"]
                        if servers or len(data) > 1:
                            cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                            removed.append({"agent": "mcp", "file": str(cfg_path), "status": "cleaned"})
                        else:
                            cfg_path.unlink()
                            removed.append({"agent": "mcp", "file": str(cfg_path), "status": "removed"})
                except Exception:
                    pass
        codex_st = _remove_codex_mcp_toml(root / ".codex" / "config.toml")
        if codex_st != "not_found":
            removed.append({"agent": "codex-mcp", "file": str(root / ".codex" / "config.toml"), "status": codex_st})

    return {"base_dir": str(root), "agent": agent, "removed": removed}


def detect_installed_hooks(base_dir: Path | str) -> dict[str, bool]:
    """Check which agent hook configurations (and MCP configs) are present under `base_dir`."""
    root = Path(base_dir)
    claude_ok = _has_exomind_hooks_json(root / ".claude" / "settings.json")
    codex_ok = (
        (root / "AGENTS.md").exists()
        and (_MARKER_START in (root / "AGENTS.md").read_text(encoding="utf-8", errors="replace"))
        and _has_exomind_hooks_json(root / ".codex" / "hooks.json")
    )
    cursor_ok = (root / ".cursor" / "rules" / "exomind.mdc").exists()
    opencode_ok = (root / ".opencode" / "plugins" / "exomind.js").exists()
    hermes_ok = (root / ".hermes" / "exomind-hooks.yaml").exists()
    antigravity_skill_ok = (root / ".agents" / "skills" / "exomind" / "SKILL.md").exists()
    antigravity_hooks_ok = False
    antigravity_hooks_path = root / ".agents" / "hooks.json"
    if antigravity_hooks_path.exists():
        try:
            ag_data = json.loads(antigravity_hooks_path.read_text(encoding="utf-8-sig"))
            antigravity_hooks_ok = isinstance(ag_data, dict) and isinstance(ag_data.get("exomind"), dict)
        except Exception:
            antigravity_hooks_ok = False
    antigravity_ok = antigravity_skill_ok and antigravity_hooks_ok
    return {
        "claude": claude_ok,
        "codex": codex_ok,
        "cursor": cursor_ok,
        "opencode": opencode_ok,
        "hermes": hermes_ok,
        "antigravity": antigravity_ok,
    }


def _extract_executable_from_cmd(command_str: str) -> str:
    """Extract the leading executable path or binary name from a shell command string (Windows-safe)."""
    s = command_str.strip()
    if not s:
        return ""
    if s.startswith('"'):
        end = s.find('"', 1)
        if end > 1:
            return s[1:end]
    if s.startswith("'"):
        end = s.find("'", 1)
        if end > 1:
            return s[1:end]
    return s.split(None, 1)[0]


def inspect_configured_hook_and_mcp_commands(base_dir: Path | str) -> list[dict[str, Any]]:
    """Extract configured executables and args from installed MCP and hook config files (read-only)."""
    root = Path(base_dir)
    entries: list[dict[str, Any]] = []

    # 1. MCP JSON configs (.mcp.json, .cursor/mcp.json)
    for rel in (".mcp.json", ".cursor/mcp.json"):
        p = root / rel
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        servers = data.get("mcpServers") if isinstance(data, dict) else None
        if isinstance(servers, dict) and isinstance(servers.get("exomind"), dict):
            srv = servers["exomind"]
            cmd = str(srv.get("command") or "").strip()
            args = srv.get("args", [])
            if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                args = []
            if cmd:
                entries.append(
                    {
                        "kind": "mcp",
                        "target": f"mcp:{rel}",
                        "file": rel,
                        "executable": cmd,
                        "args": args,
                    }
                )

    # 2. Codex TOML MCP config (.codex/config.toml)
    codex_toml = root / ".codex" / "config.toml"
    if codex_toml.exists():
        try:
            servers = tomllib.loads(codex_toml.read_text(encoding="utf-8-sig")).get("mcp_servers")
        except (ValueError, OSError):
            servers = None
        srv = servers.get("exomind") if isinstance(servers, dict) else None
        if isinstance(srv, dict) and isinstance(srv.get("command"), str) and srv["command"]:
            args = srv.get("args", [])
            if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                args = []
            entries.append(
                {
                    "kind": "mcp",
                    "target": "mcp:.codex/config.toml",
                    "file": ".codex/config.toml",
                    "executable": srv["command"],
                    "args": args,
                }
            )

    # 3. Claude Code settings.json and Codex hooks.json hooks
    for rel in (".claude/settings.json", ".codex/hooks.json"):
        cfg_file = root / rel
        if not cfg_file.exists():
            continue
        data = _load_json_dict(cfg_file)
        if isinstance(data.get("hooks"), dict):
            seen_cmds: set[str] = set()
            for ev_entries in data["hooks"].values():
                if not isinstance(ev_entries, list):
                    continue
                for entry in ev_entries:
                    if not isinstance(entry, dict):
                        continue
                    sub_hooks = entry.get("hooks")
                    if not isinstance(sub_hooks, list):
                        continue
                    for h in sub_hooks:
                        if not isinstance(h, dict):
                            continue
                        cmd = str(h.get("command") or "").strip()
                        if re.search(r"""(?i)\bexomind(?:\.exe|\.cmd|\.bat)?["']?\s+hook\b""", cmd) and cmd not in seen_cmds:
                            seen_cmds.add(cmd)
                            exe = _extract_executable_from_cmd(cmd)
                            is_module = " -m exomind" in cmd
                            entries.append(
                                {
                                    "kind": "hook",
                                    "target": f"hook:{rel}",
                                    "file": rel,
                                    "executable": exe,
                                    "args": ["-m", "exomind", "--version"] if is_module else ["--version"],
                                    "command": cmd,
                                }
                            )
                            break
                    if seen_cmds:
                        break
                if seen_cmds:
                    break

    # 4. OpenCode plugin (.opencode/plugins/exomind.js)
    opencode_js = root / ".opencode" / "plugins" / "exomind.js"
    if opencode_js.exists():
        txt = opencode_js.read_text(encoding="utf-8", errors="replace")
        m_exo = re.search(r'const\s+EXOMIND_BIN\s*=\s*process\.env\.EXOMIND_BIN\s*\|\|\s*(".*?")', txt)
        m_py = re.search(r'const\s+PYTHON_BIN\s*=\s*(".*?")', txt)
        if m_exo:
            try:
                exo_bin = str(json.loads(m_exo.group(1)))
            except Exception:
                exo_bin = m_exo.group(1).strip('"')
            fallback = re.search(r'(?m)^const\s+EXOMIND_PYTHON\s*=\s*("(?:[^"\\]|\\.)*");', txt)
            try:
                python_fallback = json.loads(fallback[1]) if fallback else None
            except json.JSONDecodeError:
                python_fallback = None
            entries.append(
                {
                    "kind": "hook",
                    "target": "hook:.opencode/plugins/exomind.js",
                    "file": ".opencode/plugins/exomind.js",
                    "executable": exo_bin,
                    "args": ["--version"],
                    "command": exo_bin,
                    "python_fallback": python_fallback,
                }
            )
        elif m_py:
            try:
                py_bin = str(json.loads(m_py.group(1)))
            except Exception:
                py_bin = m_py.group(1).strip('"')
            entries.append(
                {
                    "kind": "hook",
                    "target": "hook:.opencode/plugins/exomind.js",
                    "file": ".opencode/plugins/exomind.js",
                    "executable": py_bin,
                    "args": ["-m", "exomind", "--version"],
                    "command": f"{py_bin} -m exomind",
                }
            )

    # 5. Hermes hooks (.hermes/exomind-hooks.yaml)
    hermes_yaml = root / ".hermes" / "exomind-hooks.yaml"
    if hermes_yaml.exists():
        try:
            import yaml

            ydata = yaml.safe_load(hermes_yaml.read_text(encoding="utf-8"))
        except Exception:
            ydata = None
        if isinstance(ydata, dict) and isinstance(ydata.get("hooks"), dict):
            cmd = str(ydata["hooks"].get("session_start") or ydata["hooks"].get("session_end") or "").strip()
            if cmd:
                exe = _extract_executable_from_cmd(cmd)
                is_module = " -m exomind" in cmd
                entries.append(
                    {
                        "kind": "hook",
                        "target": "hook:.hermes/exomind-hooks.yaml",
                        "file": ".hermes/exomind-hooks.yaml",
                        "executable": exe,
                        "args": ["-m", "exomind", "--version"] if is_module else ["--version"],
                        "command": cmd,
                    }
                )

    # 6. Antigravity hooks (.agents/hooks.json)
    antigravity_hooks = root / ".agents" / "hooks.json"
    if antigravity_hooks.exists():
        try:
            ag_data = json.loads(antigravity_hooks.read_text(encoding="utf-8-sig"))
        except Exception:
            ag_data = None
        exo_block = ag_data.get("exomind") if isinstance(ag_data, dict) else None
        if isinstance(exo_block, dict):
            seen_ag_cmds: set[str] = set()
            for ev_entries in exo_block.values():
                if not isinstance(ev_entries, list):
                    continue
                for entry in ev_entries:
                    if not isinstance(entry, dict):
                        continue
                    handlers = entry.get("hooks") if isinstance(entry.get("hooks"), list) else [entry]
                    for h in handlers:
                        if not isinstance(h, dict):
                            continue
                        cmd = str(h.get("command") or "").strip()
                        if re.search(r"""(?i)\bexomind(?:\.exe|\.cmd|\.bat)?["']?\s+hook\b""", cmd) and cmd not in seen_ag_cmds:
                            seen_ag_cmds.add(cmd)
                            exe = _extract_executable_from_cmd(cmd)
                            is_module = " -m exomind" in cmd
                            entries.append(
                                {
                                    "kind": "hook",
                                    "target": "hook:.agents/hooks.json",
                                    "file": ".agents/hooks.json",
                                    "executable": exe,
                                    "args": ["-m", "exomind", "--version"] if is_module else ["--version"],
                                    "command": cmd,
                                }
                            )
                            break
                    if seen_ag_cmds:
                        break
                if seen_ag_cmds:
                    break

    return entries
