"""Incremental Vault & Knowledge Markdown FTS5 discovery, indexing, and Turkish-aware search."""

from __future__ import annotations

import hashlib
import os
import re
import time
import unicodedata
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import yaml

from exomind.contracts import VaultDocHit
from exomind.memory_policy import strip_private
from exomind.tokenization import count_tokens

if TYPE_CHECKING:
    from exomind.onboarding import ExoMindWorkspace

_TR_ASCII_FOLD_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "I": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
        "â": "a",
        "Â": "a",
        "î": "i",
        "Î": "i",
        "û": "u",
        "Û": "u",
    }
)

_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".exomind",
        "node_modules",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".next",
        ".nuxt",
        ".turbo",
        "dist",
        "build",
        "out",
        "target",
        "coverage",
        ".obsidian",
        ".trash",
        ".agents",
        ".claude",
        ".codex",
        ".cursor",
        ".hermes",
        ".github",
        "skills",
        "skills-vault",
        "_raw",
        "output",
        "backups",
    }
)

_ROOT_SKIP_FILENAMES: frozenset[str] = frozenset({"AGENTS.MD", "CLAUDE.MD", "GEMINI.MD"})

_VAULT_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "aga",
        "kanka",
        "bana",
        "bizim",
        "bununla",
        "ilgili",
        "hakkında",
        "hakkinda",
        "ne",
        "neler",
        "nasıl",
        "nasil",
        "nedir",
        "yapmıştı",
        "yapmisti",
        "yaptı",
        "yapti",
        "olan",
        "var",
        "mı",
        "mi",
        "mu",
        "mü",
        "ninin",
        "inin",
        "nın",
        "nin",
        "what",
        "how",
        "who",
        "where",
        "when",
        "why",
        "did",
        "does",
        "the",
        "and",
        "for",
        "with",
        "about",
        "from",
        "this",
        "that",
    }
)

_FTS_TOKEN_RE = re.compile(r"[^\w\u00c0-\u024f\u011e\u011f\u0130\u0131\u015e\u015f]+", re.UNICODE)
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
_H1_RE = re.compile(r"(?m)^#\s+(.+?)\s*$")
_SUBHEADING_RE = re.compile(r"(?m)^#{2,3}\s+(.+?)\s*$")
_FM_TITLE_RE = re.compile(r"(?m)^title\s*:\s*(.+?)\s*$")

_MAX_FILE_BYTES = 1_000_000
_MAX_READ_BYTES = 48_000
_MAX_INDEXED_BODY_CHARS = 16_000
_MAX_PREVIEW_CHARS = 2_000
_VAULT_SYNC_TTL_SECONDS = 15.0
#: Max staleness when the directory fingerprint is unchanged (in-place edits do not bump dir mtimes).
_VAULT_FULL_RESCAN_SECONDS = 300.0
_MAX_FINGERPRINT_DIRS = 5000


def _wall_clock() -> float:
    """Wall-clock seconds (indirection so tests can inject a deterministic clock)."""
    return time.time()


def fold_turkish_ascii(text: str) -> str:
    """Fold Turkish characters and Unicode diacritics into lowercase ASCII."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text).translate(_TR_ASCII_FOLD_MAP)
    decomposed = unicodedata.normalize("NFKD", normalized)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def _is_excluded_dir(dir_name: str) -> bool:
    low = dir_name.lower()
    if low in _EXCLUDED_DIRS:
        return True
    if low in ("archive", "arşiv") or fold_turkish_ascii(dir_name) in ("archive", "arsiv"):
        return True
    if "900-archive" in low:
        return True
    return False


def resolve_workspace_path(path: Path, project_root: Path) -> Path | None:
    """Resolve a vault path within the project or its shared .exomind directory."""
    try:
        target = path.resolve()
        if target.is_relative_to(project_root.resolve()) or target.is_relative_to(
            (project_root / ".exomind").resolve()
        ):
            return target
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def resolve_file_in_root(path: Path, root: Path) -> Path | None:
    """Resolve a regular file within an already resolved scan root."""
    try:
        target = path.resolve()
        if target.is_relative_to(root) and target.is_file():
            return target
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def discover_vault_markdown_files(
    project_root: Path,
    workspace_dir: Path,
    max_files: int = 2500,
) -> list[Path]:
    """Discover Markdown notes under ``workspace_dir/knowledge`` and ``project_root`` safely."""
    if max_files <= 0:
        return []

    discovered: list[Path] = []
    seen_resolved: set[Path] = set()

    def _add_path(candidate: Path, scan_root: Path) -> bool:
        key = resolve_file_in_root(candidate, scan_root)
        if key is None or key in seen_resolved:
            return False
        seen_resolved.add(key)
        discovered.append(candidate)
        return len(discovered) >= max_files

    # 1. Always scan workspace_dir/knowledge (*.md) if it exists
    knowledge_dir = Path(workspace_dir) / "knowledge"
    knowledge_root = resolve_workspace_path(knowledge_dir, Path(project_root))
    if knowledge_root is not None and knowledge_root.is_dir():
        for dirpath, dirs, files in os.walk(knowledge_dir):
            dirs[:] = sorted(d for d in dirs if not _is_excluded_dir(d))
            for fname in sorted(files):
                if not fname.lower().endswith(".md"):
                    continue
                if _add_path(Path(dirpath) / fname, knowledge_root):
                    return discovered

    # 2. Scan project_root with in-place directory pruning
    root = Path(project_root)
    if root.is_dir():
        scan_root = root.resolve()
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not _is_excluded_dir(d))
            cur_dir = Path(dirpath)
            try:
                is_root_dir = len(cur_dir.relative_to(root).parts) == 0
            except ValueError:
                is_root_dir = False

            for fname in sorted(files):
                if not fname.lower().endswith(".md"):
                    continue
                if is_root_dir and fname.upper() in _ROOT_SKIP_FILENAMES:
                    continue
                if _add_path(cur_dir / fname, scan_root):
                    return discovered

    return discovered


def _parse_markdown_note(raw_text: str, *, fallback_stem: str) -> tuple[str, str, str, str]:
    """Extract (title, headings, indexed_body, body_preview) from a Markdown file."""
    fm_title = ""
    body_text = raw_text
    fm_match = _FRONTMATTER_RE.match(raw_text)
    if fm_match:
        fm_raw = fm_match.group(1)
        body_text = raw_text[fm_match.end() :]
        try:
            loaded = yaml.safe_load(fm_raw)
            if isinstance(loaded, dict) and loaded.get("title") is not None:
                fm_title = str(loaded["title"]).strip()
        except Exception:
            pass
        if not fm_title:
            m_title = _FM_TITLE_RE.search(fm_raw)
            if m_title:
                fm_title = m_title.group(1).strip().strip("\"'")

    h1_match = _H1_RE.search(body_text)
    h1_title = h1_match.group(1).strip() if h1_match else ""
    title = fm_title or h1_title or fallback_stem

    headings_list = [m.group(1).strip() for m in _SUBHEADING_RE.finditer(body_text)]
    headings = " | ".join(h for h in headings_list if h)

    cleaned_body = body_text.strip()
    indexed_body = cleaned_body[:_MAX_INDEXED_BODY_CHARS]
    body_preview = cleaned_body[:_MAX_PREVIEW_CHARS]
    return title, headings, indexed_body, body_preview


def _relative_posix_path(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        try:
            return path.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()


def sync_vault_docs(ws: ExoMindWorkspace) -> dict[str, int]:
    """Incrementally synchronize vault and knowledge Markdown files into SQLite FTS5."""
    store = ws.sqlite_store
    dialogue_id = ws.dialogue_id
    knowledge_dir = ws.workspace_dir / "knowledge"
    project_root = ws.project_root.resolve()
    knowledge_root = resolve_workspace_path(knowledge_dir, ws.project_root)
    files = discover_vault_markdown_files(ws.project_root, ws.workspace_dir)

    with closing(store._connect()) as conn:
        existing_rows = conn.execute(
            "SELECT doc_path, mtime_ns, size_bytes FROM vault_docs WHERE dialogue_id = ?",
            (dialogue_id,),
        ).fetchall()

    existing: dict[str, tuple[int, int]] = {
        str(r["doc_path"]): (int(r["mtime_ns"]), int(r["size_bytes"]))
        for r in existing_rows
    }

    seen_paths: set[str] = set()
    to_upsert: list[tuple[str, str, str, str, str, str, int, int]] = []
    added = 0
    updated = 0

    for path in files:
        scan_root = knowledge_root if path.is_relative_to(knowledge_dir) else project_root
        target = resolve_file_in_root(path, scan_root) if scan_root is not None else None
        if target is None:
            continue
        try:
            st = target.stat()
        except OSError:
            continue
        if st.st_size > _MAX_FILE_BYTES:
            continue

        rel_path = _relative_posix_path(path, ws.project_root)
        seen_paths.add(rel_path)
        prev = existing.get(rel_path)
        if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
            continue

        try:
            with target.open("rb") as fh:
                raw_bytes = fh.read(_MAX_READ_BYTES)
        except OSError:
            continue
        # User notes may carry <private> spans: never index or preview them
        raw_text = strip_private(raw_bytes.decode("utf-8", errors="replace"))
        title, headings, indexed_body, body_preview = _parse_markdown_note(
            raw_text, fallback_stem=path.stem
        )
        folded_text = fold_turkish_ascii(f"{rel_path} {title} {headings} {indexed_body}")

        to_upsert.append(
            (
                rel_path,
                title,
                headings,
                indexed_body,
                body_preview,
                folded_text,
                int(st.st_mtime_ns),
                int(st.st_size),
            )
        )
        if prev is None:
            added += 1
        else:
            updated += 1

    removed_paths = [p for p in existing if p not in seen_paths]

    if to_upsert or removed_paths:
        with closing(store._connect()) as conn:
            for rem in removed_paths:
                conn.execute(
                    "DELETE FROM vault_docs WHERE doc_path = ? AND dialogue_id = ?",
                    (rem, dialogue_id),
                )
                conn.execute(
                    "DELETE FROM vault_docs_fts WHERE doc_path = ? AND dialogue_id = ?",
                    (rem, dialogue_id),
                )

            for (
                rel_path,
                title,
                headings,
                indexed_body,
                body_preview,
                folded_text,
                mtime_ns,
                size_bytes,
            ) in to_upsert:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO vault_docs (
                        doc_path, dialogue_id, title, headings, body_preview, mtime_ns, size_bytes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rel_path,
                        dialogue_id,
                        title,
                        headings,
                        body_preview,
                        mtime_ns,
                        size_bytes,
                    ),
                )
                if rel_path in existing:  # scans the whole FTS table, so skip it for new notes
                    conn.execute(
                        "DELETE FROM vault_docs_fts WHERE doc_path = ? AND dialogue_id = ?",
                        (rel_path, dialogue_id),
                    )
                conn.execute(
                    """
                    INSERT INTO vault_docs_fts (
                        doc_path, dialogue_id, title, headings, body, folded_text
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (rel_path, dialogue_id, title, headings, indexed_body, folded_text),
                )
            conn.commit()

    return {
        "indexed_total": len(seen_paths),
        "added": added,
        "updated": updated,
        "removed": len(removed_paths),
    }


def _tokenize_vault_query(query_text: str) -> list[str]:
    raw_tokens = [t for t in _FTS_TOKEN_RE.split(query_text.strip()) if len(t) >= 2]
    if not raw_tokens:
        return []
    filtered = [
        t
        for t in raw_tokens
        if t.lower() not in _VAULT_FILLER_WORDS and fold_turkish_ascii(t) not in _VAULT_FILLER_WORDS
    ]
    return filtered or raw_tokens


_TR_STEM_SUFFIXES = tuple(sorted({
    "lerinde", "larinda", "lerine", "larina", "lerini", "larini", "lerin", "larin", "leri", "lari", "ler", "lar",
    "sinde", "sinda", "sini", "sina", "nin", "nun", "dan", "den", "tan", "ten", "si", "su", "in", "un",
    "da", "de", "ta", "te", "yi", "yu", "ya", "ye", "i", "u", "a", "e",
}, key=len, reverse=True))


def _tr_stem(folded: str) -> str:
    """Strip one Turkish inflection suffix, keeping a >= 4-char stem ("saatleri" -> "saat", "notlarini" -> "not" is
    too short so it stays "notlarini"). v0.7.5 natural-use E2E: "akşam çalışma saatleri" missed a note saying
    "Çalışma saati: 21:00-23:00" because the old fallback only dropped the last two characters."""
    for suf in _TR_STEM_SUFFIXES:
        if folded.endswith(suf) and len(folded) - len(suf) >= 4:
            return folded[: -len(suf)]
    return folded


def _build_vault_fts_query(tokens: Sequence[str]) -> str:
    terms: list[str] = []
    for tok in tokens:
        clean = tok.replace('"', "").strip()
        if len(clean) < 2:
            continue
        folded = fold_turkish_ascii(clean)
        terms.append(f'"{clean}"')
        if len(folded) >= 2 and folded != clean.lower():
            terms.append(f'"{folded}"')
        if len(folded) >= 4:
            terms.append(f'"{folded}"*')
        if len(folded) >= 6:
            terms.append(f'"{folded[:-2]}"*')
        stem = _tr_stem(folded)
        if stem != folded:
            terms.append(f'"{stem}"*')
    unique = list(dict.fromkeys(terms))[:48]
    return " OR ".join(unique)


def _extract_snippet(body_preview: str, query_tokens: Sequence[str], max_len: int = 220) -> str:
    clean = re.sub(r"\s+", " ", body_preview).strip()
    if not clean:
        return ""
    if len(clean) <= max_len:
        return clean

    search_terms: list[str] = []
    for tok in query_tokens:
        folded = fold_turkish_ascii(tok)
        if len(folded) >= 2:
            search_terms.append(folded)
        if len(folded) >= 6:
            search_terms.append(folded[:-2])

    match_pos: int | None = None
    for m in re.finditer(r"\S+", clean):
        word_folded = fold_turkish_ascii(m.group(0))
        if any(term in word_folded for term in search_terms):
            match_pos = m.start()
            break

    if match_pos is None:
        cut = clean[:max_len].rfind(" ")
        end = cut if cut > int(max_len * 0.5) else max_len
        return clean[:end].rstrip() + "..."

    start = max(0, match_pos - max_len // 3)
    if start > 0:
        next_ws = clean.find(" ", start)
        if next_ws != -1 and next_ws < match_pos:
            start = next_ws + 1

    end = min(len(clean), start + max_len)
    if end < len(clean):
        prev_ws = clean.rfind(" ", start, end)
        if prev_ws > start + int(max_len * 0.5):
            end = prev_ws

    snippet = clean[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(clean):
        snippet = snippet + "..."
    return snippet


def vault_dir_fingerprint(project_root: Path, workspace_dir: Path) -> str:
    """Cheap fingerprint of directory mtimes (same pruning as discovery; files are never stat-ed).

    ExoMind's own write locations are excluded: ``.exomind/`` is pruned from the project-root walk like
    every other ``_EXCLUDED_DIRS`` entry, so SQLite/WAL, session-state, receipts and cards never bump it.
    """
    digest = hashlib.sha256()
    count = 0
    root = Path(project_root)
    knowledge = Path(workspace_dir) / "knowledge"
    roots = [knowledge, root] if resolve_workspace_path(knowledge, root) is not None else [root]
    for base in roots:
        if not base.is_dir():
            continue
        try:
            digest.update(f"{base}:{os.stat(base).st_mtime_ns}".encode("utf-8", "replace"))
        except OSError:
            continue
        stack = [base]
        while stack and count < _MAX_FINGERPRINT_DIRS:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    entries = sorted(
                        (e for e in it if e.is_dir(follow_symlinks=False) and not _is_excluded_dir(e.name)),
                        key=lambda e: e.name,
                    )
            except OSError:
                continue
            for e in entries:
                try:
                    # Authoritative stat: on Windows DirEntry.stat() returns the parent's NTFS index copy of
                    # the timestamps, which is updated lazily and flips after the first read of a new folder.
                    mt = os.stat(e.path, follow_symlinks=False).st_mtime_ns
                except OSError:
                    continue
                digest.update(f"{e.path}:{mt}".encode("utf-8", "replace"))
                count += 1
                stack.append(Path(e.path))
    return digest.hexdigest()


def ensure_vault_synced(ws: ExoMindWorkspace, *, force: bool = False) -> bool:
    """Sync the vault index only when needed; returns True when a full ``sync_vault_docs`` ran.

    Hooks run as fresh processes, so the TTL is persisted in SQLite (``exomind_meta``) rather than only on
    the in-memory workspace. Beyond the TTL, an unchanged directory-mtime fingerprint skips the walk for up
    to ``_VAULT_FULL_RESCAN_SECONDS``.
    """
    now_mono = time.monotonic()
    last_mono = getattr(ws, "_last_vault_sync_mono", None)
    if not force and last_mono is not None and (now_mono - float(last_mono)) <= _VAULT_SYNC_TTL_SECONDS:
        return False

    store = ws.sqlite_store
    k_check = f"vault_checked_at:{ws.dialogue_id}"
    k_full = f"vault_full_sync_at:{ws.dialogue_id}"
    k_fp = f"vault_dir_fp:{ws.dialogue_id}"
    now_wall = _wall_clock()

    def _as_float(raw: str | None) -> float | None:
        try:
            return float(raw) if raw is not None else None
        except ValueError:
            return None

    if not force:
        checked = _as_float(store.get_meta(k_check))
        if checked is not None and 0 <= (now_wall - checked) <= _VAULT_SYNC_TTL_SECONDS:
            ws._last_vault_sync_mono = now_mono
            return False

    fp = vault_dir_fingerprint(ws.project_root, ws.workspace_dir)
    if not force:
        full_at = _as_float(store.get_meta(k_full))
        if (
            store.get_meta(k_fp) == fp
            and full_at is not None
            and 0 <= (now_wall - full_at) <= _VAULT_FULL_RESCAN_SECONDS
        ):
            store.set_meta({k_check: f"{now_wall:.3f}"})
            ws._last_vault_sync_mono = now_mono
            return False

    sync_vault_docs(ws)
    done = _wall_clock()
    store.set_meta({k_check: f"{done:.3f}", k_full: f"{done:.3f}", k_fp: fp})
    ws._last_vault_sync_mono = time.monotonic()
    return True


def search_vault_docs(
    ws: ExoMindWorkspace,
    query_text: str,
    limit: int = 5,
) -> list[VaultDocHit]:
    """Search indexed vault and knowledge Markdown files with BM25 + Turkish ASCII folding."""
    if limit <= 0 or not query_text or not query_text.strip():
        return []

    ensure_vault_synced(ws)

    tokens = _tokenize_vault_query(query_text)
    fts_query = _build_vault_fts_query(tokens)
    if not fts_query:
        return []

    sql = """
        SELECT
            d.doc_path,
            d.title,
            d.body_preview,
            -bm25(vault_docs_fts, 0.0, 0.0, 10.0, 5.0, 1.0, 2.5) AS score
        FROM vault_docs_fts
        JOIN vault_docs d
          ON d.doc_path = vault_docs_fts.doc_path
         AND d.dialogue_id = vault_docs_fts.dialogue_id
        WHERE d.dialogue_id = ?
          AND vault_docs_fts MATCH ?
        ORDER BY score DESC, d.doc_path ASC
        LIMIT ?
    """
    with closing(ws.sqlite_store._connect()) as conn:
        rows = conn.execute(sql, (ws.dialogue_id, fts_query, int(limit))).fetchall()

    hits: list[VaultDocHit] = []
    for row in rows:
        snippet = _extract_snippet(str(row["body_preview"]), tokens)
        score = max(0.0, float(row["score"]))
        hits.append(
            VaultDocHit(
                path=str(row["doc_path"]),
                title=str(row["title"]),
                snippet=snippet,
                score=round(score, 6),
                token_count=count_tokens(snippet),
            )
        )
    return hits
