"""Automatic agent lifecycle hooks (`session-start`, `session-end`), stdin/transcript parsing, and hook installer."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Literal, Sequence

from cogmem.tokenization import TiktokenCounter
from exomind.continuity import (
    _normalize_session_id,
    _split_session_cards,
    append_daily_log,
    measure_continuity_hygiene,
    record_receipt,
    upsert_last_session_card,
    upsert_thread,
)
from exomind.onboarding import ExoMindWorkspace, load_active_workspace
from exomind.updater import get_cached_update_status

AgentTarget = Literal["claude", "codex", "cursor", "opencode", "hermes", "antigravity", "all", "auto"]
ALL_AGENTS: tuple[str, ...] = ("claude", "codex", "cursor", "opencode", "hermes", "antigravity")

_MARKER_START = "<!-- exomind:hooks:start -->"
_MARKER_END = "<!-- exomind:hooks:end -->"
_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n*", re.DOTALL)
_LINKS_TAIL_RE = re.compile(r"\n+##\s+(?:Bağlantılar|Links)\b.*\Z", re.DOTALL)
_SUPERSEDED_SECTION_RE = re.compile(
    r"\n+##\s+(?:Superseded Rules|Geçersiz Kılınan Kurallar)\b.*\Z", re.DOTALL
)


def resolve_exomind_command(*, force_python_module: bool = False) -> tuple[str, str, list[str]]:
    """Resolve a `.venv`-safe CLI command string plus structured ``(exe, args)`` for MCP/plugins.

    When running inside a virtual environment or when ``exomind`` is not globally on PATH,
    returns a direct ``<sys.executable> -m exomind`` invocation so PowerShell, cmd.exe,
    and bash hooks work out of the box without global PATH activation.
    """
    py_exe = str(Path(sys.executable).resolve())
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    global_bin = shutil.which("exomind")

    if not force_python_module and not in_venv and global_bin is not None:
        return "exomind", py_exe, ["-m", "exomind"]

    if " " in py_exe:
        cli_cmd = f'"{py_exe}" -m exomind'
    else:
        cli_cmd = f"{py_exe} -m exomind"
    return cli_cmd, py_exe, ["-m", "exomind"]


def _strip_md_for_prompt(text: str, *, strip_superseded: bool = False) -> str:
    """Strip Obsidian YAML frontmatter, navigation link footers, and redundant top-level H1."""
    cleaned = _FRONTMATTER_RE.sub("", text).strip()
    if strip_superseded:
        cleaned = _SUPERSEDED_SECTION_RE.sub("", cleaned).strip()
    cleaned = _LINKS_TAIL_RE.sub("", cleaned).strip()
    # Drop redundant top-level H1 heading because session-start adds `### <Section Title>`
    lines = cleaned.splitlines()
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
    """Safely parse Claude Code / Codex / Cursor JSON hook payloads from stdin.

    Returns an empty dict on empty or malformed input (never crashes).
    """
    if not raw_stdin or not raw_stdin.strip():
        return {}
    try:
        data = json.loads(raw_stdin)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def extract_from_transcript(transcript_path: Path | str) -> dict[str, Any]:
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
                        for key in ("file_path", "path", "TargetFile", "filename"):
                            val = inp.get(key)
                            if isinstance(val, str) and val.strip() and val.strip() not in touched_files:
                                touched_files.append(val.strip())
            return " ".join(p for p in parts if p)
        return ""

    for rec in records:
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        role = str(msg.get("role") or rec.get("type") or "").lower()
        txt = _extract_text_and_files(msg.get("content") or rec.get("text") or rec.get("summary") or "")
        if not txt:
            continue
        compact = re.sub(r"\s+", " ", txt).strip()
        if role in ("assistant", "model"):
            last_assistant_text = compact
        elif role == "user":
            last_user_text = compact

    chosen = last_assistant_text or last_user_text
    if len(chosen) > 240:
        chosen = chosen[:237].rstrip() + "..."
    return {"summary": chosen, "files": touched_files[:20]}


def run_session_start(
    ws: ExoMindWorkspace,
    *,
    query: str = "",
    budget: int = 1000,
    stdin_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a token-budgeted context injection block (Rules + Core + latest Last-Session + Threads + MCDM recall)."""
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")

    payload = stdin_payload or {}
    effective_query = query.strip() or str(payload.get("query") or payload.get("prompt") or "").strip()

    tok = TiktokenCounter("cl100k_base")
    sections: list[str] = []
    used_tokens = 0

    def _try_add(title: str, body: str, max_section_tokens: int) -> None:
        nonlocal used_tokens
        cleaned = body.strip()
        if not cleaned:
            return
        remaining = budget - used_tokens
        if remaining <= 16:
            return
        cap = min(remaining, max_section_tokens)
        header = f"### {title}\n"
        header_toks = tok.count_tokens(header)
        body_budget = max(0, cap - header_toks)
        if body_budget <= 0:
            return
        snippet = _truncate_at_boundary(tok, cleaned, body_budget)
        if not snippet:
            return
        block = header + snippet
        sections.append(block)
        used_tokens += tok.count_tokens(block)

    # 1. Hard-pinned Invariant Rules (B_rule <= 250) — active rules only (zero superseded/frontmatter bloat)
    if ws.rules_path.exists():
        rules_body = _strip_md_for_prompt(
            ws.rules_path.read_text(encoding="utf-8"), strip_superseded=True
        )
        _try_add("Invariant Rules (M_rule, omega=5.0)", rules_body, 250)

    # 2. Core Identity Anchor (frontmatter & Obsidian links stripped so nothing truncates mid-word)
    if ws.core_path.exists():
        core_body = _strip_md_for_prompt(ws.core_path.read_text(encoding="utf-8"))
        _try_add("Core Identity", core_body, 220)

    # 3. Latest Last-Session Handoff Card
    if ws.last_session_path.exists():
        _, cards = _split_session_cards(ws.last_session_path.read_text(encoding="utf-8"))
        if cards:
            _try_add("Latest Session Handoff", cards[0][1], 220)

    # 4. Active Open Threads (strip frontmatter and Closed Threads section)
    if ws.threads_path.exists():
        threads_txt = _strip_md_for_prompt(ws.threads_path.read_text(encoding="utf-8"))
        open_part = threads_txt.split("## Closed Threads", 1)[0].strip()
        if "### " in open_part:
            _try_add("Active Threads", open_part, 180)

    # 5. Top MCDM-recalled dynamic facts in remaining budget
    rem_budget = max(0, budget - used_tokens)
    recalled_items: list[dict[str, Any]] = []
    if rem_budget >= 32:
        recall_q = effective_query or ws.profile.project_name
        dec = ws.recall(recall_q, arm_id="arm5", budget_total=rem_budget, max_rule_tokens=0)
        b_map = {b.card_id: b for b in dec.ranked_breakdowns}
        mem_lines: list[str] = []
        for c in dec.selected_cards:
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
            _try_add("Top MCDM-Recalled Memory", "\n".join(mem_lines), rem_budget)

    # Passive advisory signals (header-only; never steal from M_rule or Core Identity budgets)
    hygiene_info = measure_continuity_hygiene(ws)
    update_info = get_cached_update_status(ws.project_root)

    hygiene_notice: str | None = hygiene_info["notice"] if budget > 0 else None
    update_notice: str | None = update_info.get("notice") if budget > 0 else None

    header_lines = [
        f"<!-- ExoMind Session-Start | project={ws.dialogue_id} | budget={used_tokens}/{budget} -->"
    ]
    if hygiene_notice:
        header_lines.append(hygiene_notice)
    if update_notice:
        header_lines.append(update_notice)

    header_block = "\n".join(header_lines)
    if sections:
        sep = "\n\n" if (hygiene_notice or update_notice) else "\n"
        context_block = header_block + sep + "\n\n".join(sections)
    else:
        context_block = header_block + "\n"

    return {
        "project": ws.dialogue_id,
        "session_id": str(payload.get("session_id", "")).strip() or None,
        "budget_total": budget,
        "tokens_used": used_tokens,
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
    stdin_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Auto-record session end: daily log, Last-Session card, Threads, Rules, Facts (SQLite), and Receipt.

    Supports Claude Code / Codex / Cursor hook JSON payloads via ``stdin_payload`` including
    ``session_id``, ``transcript_path``, ``last_assistant_message``, and ``stop_hook_active``.
    """
    payload = stdin_payload or {}
    if payload.get("stop_hook_active") is True:
        return {
            "project": ws.dialogue_id,
            "skipped": True,
            "reason": "stop_hook_active",
        }

    transcript_info: dict[str, Any] = {"summary": "", "files": []}
    tp = payload.get("transcript_path")
    if isinstance(tp, str) and tp.strip():
        transcript_info = extract_from_transcript(tp.strip())

    raw_sid = session_id or (str(payload.get("session_id")).strip() if payload.get("session_id") else None)

    resolved_summary = (
        (summary.strip() if isinstance(summary, str) else "")
        or str(payload.get("summary") or "").strip()
        or str(payload.get("last_assistant_message") or "").strip()
        or str(transcript_info.get("summary") or "").strip()
    )
    if not resolved_summary:
        event_name = str(payload.get("hook_event_name") or "").strip()
        if event_name:
            resolved_summary = f"{event_name} checkpoint" + (f" ({raw_sid})" if raw_sid else "")
        else:
            raise ValueError("session-end requires a non-empty --summary or a hook stdin JSON payload.")

    merged_files = list(dict.fromkeys([*(f.strip() for f in files if f.strip()), *transcript_info.get("files", [])]))

    stored_rules: list[str] = []
    for r in rules:
        if r.strip():
            card = ws.remember(r.strip(), speaker="user", force_rule=True)
            stored_rules.append(card.card_id)

    stored_facts: list[str] = []
    for f in facts:
        if f.strip():
            card = ws.remember(f.strip(), speaker="user", force_rule=False)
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

    return {
        "project": ws.dialogue_id,
        "session_id": sid,
        "summary": resolved_summary,
        "daily_log": str(daily_path),
        "last_session": session_card,
        "threads_updated": updated_threads,
        "rules_stored": stored_rules,
        "facts_stored": stored_facts,
        "receipt": receipt,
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
            "3. **Anlamlı İşi Kapat:** Önemli bir iş bitince son yanıttan önce somut bir devir kaydı yaz "
            "(asla genel \"dosyalar güncellendi\" yazma):\n"
            f"   `{cli_cmd} hook session-end{proj_flag} --summary \"<ne değişti ve neden>\" --decision \"<temel karar>\" "
            "--thread \"<Konu>: <güncel durum>\" --file <yol>`\n"
            f"4. **Konu Yönetimi:** Biten konuları `{cli_cmd} thread close \"<Konu>\" --note \"<sonuç>\"` ile kapat; "
            f"açık konuları `{cli_cmd} threads` ile gör.\n"
            f"5. **Doğrulama:** `memory.sqlite` dosyasını elle düzenleme. Sağlık için `{cli_cmd} doctor`, "
            f"salt-okunur doğruluk denetimi için `{cli_cmd} audit` kullan."
        )
    return (
        "## ExoMind Local Memory Protocol\n"
        f"1. **Session Start:** If memory context was not auto-injected, run `{cli_cmd} hook session-start{proj_flag}`. "
        f"Obey all pinned `M_rule` invariants. If a `Memory hygiene:` line appears, run `{cli_cmd} compact` before heavy memory writes.\n"
        f"2. **Capture Rules Immediately:** When the user states a permanent constraint or corrects you, save it right away: "
        f"`{cli_cmd} remember --rule \"<rule>\"` (or `{cli_cmd} supersede <id> \"<new rule>\"` to replace an old one). "
        "Never turn one-off requests into permanent rules.\n"
        "3. **Close Meaningful Work:** Before your final reply on non-trivial work, record a concrete handoff "
        "(never generic \"updated files\"):\n"
        f"   `{cli_cmd} hook session-end{proj_flag} --summary \"<what changed & why>\" --decision \"<key decision>\" "
        "--thread \"<Topic>: <current state>\" --file <path>`\n"
        f"4. **Manage Threads:** Close completed topics with `{cli_cmd} thread close \"<Topic>\" --note \"<outcome>\"`. "
        f"Inspect open work with `{cli_cmd} threads`.\n"
        f"5. **Verify Health:** Never edit `memory.sqlite` directly. Use `{cli_cmd} doctor` for health or "
        f"`{cli_cmd} audit` for read-only truth checks."
    )


def _install_claude_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    settings_path = base_dir / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    else:
        data = {}

    hooks = data.setdefault("hooks", {})
    start_cmd = f"{cli_cmd} hook session-start{proj_flag}"
    end_cmd = f"{cli_cmd} hook session-end{proj_flag}"

    def _upsert_hook_event(event_name: str, cmd: str) -> None:
        entries = hooks.setdefault(event_name, [])
        # Replace any existing ExoMind hook entry cleanly instead of duplicating
        for entry in entries:
            for h in entry.get("hooks", []):
                if "exomind hook" in str(h.get("command", "")):
                    h["command"] = cmd
                    return
        entries.append({"matcher": "", "hooks": [{"type": "command", "command": cmd}]})

    # Clean up legacy noisy Stop checkpoint hook if present
    if "Stop" in hooks and isinstance(hooks["Stop"], list):
        hooks["Stop"] = [
            e
            for e in hooks["Stop"]
            if not any("exomind hook" in str(h.get("command", "")) for h in e.get("hooks", []))
        ]
        if not hooks["Stop"]:
            del hooks["Stop"]

    _upsert_hook_event("SessionStart", start_cmd)
    _upsert_hook_event("SessionEnd", end_cmd)
    settings_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    claude_md = base_dir / "CLAUDE.md"
    md_status = _upsert_marked_block(claude_md, _protocol_markdown(lang, cli_cmd, proj_flag))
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
    agents_md = base_dir / "AGENTS.md"
    status = _upsert_marked_block(agents_md, _protocol_markdown(lang, cli_cmd, proj_flag))
    return [{"agent": "codex", "file": str(agents_md), "status": status}]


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
        + _protocol_markdown(lang, cli_cmd, proj_flag)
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
    del cli_cmd, lang
    _, py_exe, py_args = resolve_exomind_command(force_python_module=True)
    extra_args = proj_flag.split() if proj_flag.strip() else []
    js_path = base_dir / ".opencode" / "plugins" / "exomind.js"
    js_path.parent.mkdir(parents=True, exist_ok=True)
    py_exe_json = json.dumps(py_exe)
    base_args_json = json.dumps(py_args)
    extra_args_json = json.dumps(extra_args)
    content = f"""// ExoMind OpenCode lifecycle plugin (executable ESM)
import {{ execFileSync }} from "node:child_process";

const PYTHON_BIN = {py_exe_json};
const BASE_ARGS = {base_args_json};
const PROJECT_ARGS = {extra_args_json};

function runExoMind(subArgs, cwd, stdinPayload) {{
  try {{
    return execFileSync(
      PYTHON_BIN,
      [...BASE_ARGS, ...subArgs, ...PROJECT_ARGS],
      {{
        cwd,
        input: stdinPayload ? JSON.stringify(stdinPayload) : undefined,
        encoding: "utf8",
        stdio: ["pipe", "pipe", "pipe"],
      }}
    );
  }} catch (_err) {{
    return "";
  }}
}}

export const ExoMindPlugin = async ({{ directory }}) => {{
  const workDir = directory || process.cwd();
  return {{
    event: async ({{ event }}) => {{
      if (!event || !event.type) return;
      if (event.type === "session.created") {{
        runExoMind(["hook", "session-start"], workDir, {{
          session_id: event.properties?.id || event.sessionID || "",
          cwd: workDir,
          hook_event_name: "SessionStart",
        }});
      }} else if (event.type === "session.idle" || event.type === "session.deleted") {{
        runExoMind(["hook", "session-end"], workDir, {{
          session_id: event.properties?.id || event.sessionID || "",
          cwd: workDir,
          hook_event_name: "SessionEnd",
          summary: event.properties?.title || "OpenCode session checkpoint",
        }});
      }}
    }},
  }};
}};

export default ExoMindPlugin;
"""
    js_path.write_text(content, encoding="utf-8")
    return [{"agent": "opencode", "file": str(js_path), "status": "configured"}]


def _install_hermes_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    del lang
    yaml_path = base_dir / ".hermes" / "exomind-hooks.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    start_lit = json.dumps(f"{cli_cmd} hook session-start{proj_flag}")
    end_lit = json.dumps(f"{cli_cmd} hook session-end{proj_flag}")
    content = (
        "name: exomind-memory\n"
        "hooks:\n"
        f"  session_start: {start_lit}\n"
        f"  session_end: {end_lit}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return [{"agent": "hermes", "file": str(yaml_path), "status": "configured"}]


def _install_antigravity_hooks(
    base_dir: Path,
    proj_flag: str,
    cli_cmd: str,
    lang: str,
) -> list[dict[str, str]]:
    skill_path = base_dir / ".agents" / "skills" / "exomind" / "SKILL.md"
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "---\n"
        "name: exomind\n"
        "description: ExoMind local-first memory continuity, invariant rule enforcement, and budgeted MCDM recall.\n"
        "---\n\n"
        "# ExoMind Skill\n\n"
        + _protocol_markdown(lang, cli_cmd, proj_flag)
        + "\n"
    )
    skill_path.write_text(content, encoding="utf-8")
    return [{"agent": "antigravity", "file": str(skill_path), "status": "configured"}]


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
        cli_map = {"claude": "claude", "codex": "codex", "cursor": "cursor", "opencode": "opencode"}
        for agent_name, binary in cli_map.items():
            if agent_name not in found and shutil.which(binary) is not None:
                found.append(agent_name)

    return found


def _upsert_codex_mcp_toml(toml_path: Path, command: str, args: Sequence[str]) -> str:
    """Idempotently write `[mcp_servers.exomind]` into `.codex/config.toml` without clobbering other settings."""
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_lit = json.dumps(command)
    args_lit = "[" + ", ".join(json.dumps(a) for a in args) + "]"
    block = (
        "# exomind:mcp:start\n"
        "[mcp_servers.exomind]\n"
        f"command = {cmd_lit}\n"
        f"args = {args_lit}\n"
        "# exomind:mcp:end\n"
    )
    if toml_path.exists():
        existing = toml_path.read_text(encoding="utf-8")
        pattern = re.compile(r"# exomind:mcp:start.*?# exomind:mcp:end\n?", re.DOTALL)
        if pattern.search(existing):
            updated = pattern.sub(lambda _: block, existing)
            toml_path.write_text(updated, encoding="utf-8")
            return "updated"
        sep = "\n" if existing.endswith("\n") or not existing else "\n\n"
        toml_path.write_text(existing + sep + block, encoding="utf-8")
        return "updated"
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


def install_mcp_config(
    base_dir: Path | str,
    *,
    targets: Sequence[str] = ("claude",),
    project_slug: str | None = None,
) -> list[dict[str, str]]:
    """Idempotently wire ``exomind mcp`` into `.mcp.json`, `.cursor/mcp.json` (Cursor), and `.codex/config.toml` (Codex)."""
    root = Path(base_dir).resolve()
    _, py_exe, py_args = resolve_exomind_command(force_python_module=True)
    mcp_args = [*py_args, "mcp", "--dir", str(root)]
    if project_slug:
        mcp_args.extend(["--project", project_slug])
    server_entry = {"command": py_exe, "args": mcp_args}

    config_paths = [root / ".mcp.json"]
    if "cursor" in targets or "all" in targets:
        config_paths.append(root / ".cursor" / "mcp.json")

    installed: list[dict[str, str]] = []
    for cfg_path in config_paths:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        if cfg_path.exists():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        else:
            data = {}
        servers = data.setdefault("mcpServers", {})
        existed = "exomind" in servers
        servers["exomind"] = server_entry
        cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        installed.append(
            {
                "agent": "mcp",
                "file": str(cfg_path),
                "status": "updated" if existed else "configured",
            }
        )

    if "codex" in targets or "all" in targets:
        codex_toml = root / ".codex" / "config.toml"
        st = _upsert_codex_mcp_toml(codex_toml, py_exe, mcp_args)
        installed.append({"agent": "codex-mcp", "file": str(codex_toml), "status": st})

    return installed


def install_agent_hooks(
    base_dir: Path | str,
    *,
    agent: AgentTarget = "all",
    project_slug: str | None = None,
    auto: bool = False,
    mcp: bool = False,
) -> dict[str, Any]:
    """Idempotently install native automatic ExoMind hook configs for one, detected (`--auto`), or all agents."""
    root = Path(base_dir)
    proj_flag = f" --project {project_slug}" if project_slug else ""
    cli_cmd, _, _ = resolve_exomind_command()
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

    installers = {
        "claude": _install_claude_hooks,
        "codex": _install_codex_hooks,
        "cursor": _install_cursor_hooks,
        "opencode": _install_opencode_hooks,
        "hermes": _install_hermes_hooks,
        "antigravity": _install_antigravity_hooks,
    }
    installed: list[dict[str, str]] = []
    for t in targets:
        if t not in installers:
            raise ValueError(f"Unsupported agent target: {t}")
        installed.extend(installers[t](root, proj_flag, cli_cmd, lang))

    if mcp:
        installed.extend(install_mcp_config(root, targets=targets or ("claude",), project_slug=project_slug))

    return {
        "base_dir": str(root),
        "agent": effective_agent,
        "targets": targets,
        "command": cli_cmd,
        "mcp_enabled": bool(mcp),
        "installed": installed,
    }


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
            if settings_path.exists():
                try:
                    data = json.loads(settings_path.read_text(encoding="utf-8"))
                    hooks = data.get("hooks", {})
                    if isinstance(hooks, dict):
                        for ev in list(hooks.keys()):
                            entries = hooks[ev]
                            if isinstance(entries, list):
                                hooks[ev] = [
                                    e
                                    for e in entries
                                    if not any("exomind hook" in str(h.get("command", "")) for h in e.get("hooks", []))
                                ]
                                if not hooks[ev]:
                                    del hooks[ev]
                        settings_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        removed.append({"agent": "claude", "file": str(settings_path), "status": "cleaned"})
                except Exception:
                    pass
            st = _remove_marked_block(root / "CLAUDE.md")
            if st != "not_found":
                removed.append({"agent": "claude", "file": str(root / "CLAUDE.md"), "status": st})
        elif t == "codex":
            st = _remove_marked_block(root / "AGENTS.md")
            if st != "not_found":
                removed.append({"agent": "codex", "file": str(root / "AGENTS.md"), "status": st})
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
    claude_ok = (root / ".claude" / "settings.json").exists() and (
        "exomind hook" in (root / ".claude" / "settings.json").read_text(encoding="utf-8", errors="replace")
    )
    codex_ok = (root / "AGENTS.md").exists() and (
        _MARKER_START in (root / "AGENTS.md").read_text(encoding="utf-8", errors="replace")
    )
    cursor_ok = (root / ".cursor" / "rules" / "exomind.mdc").exists()
    opencode_ok = (root / ".opencode" / "plugins" / "exomind.js").exists()
    hermes_ok = (root / ".hermes" / "exomind-hooks.yaml").exists()
    antigravity_ok = (root / ".agents" / "skills" / "exomind" / "SKILL.md").exists()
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
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        servers = data.get("mcpServers") if isinstance(data, dict) else None
        if isinstance(servers, dict) and isinstance(servers.get("exomind"), dict):
            srv = servers["exomind"]
            cmd = str(srv.get("command") or "").strip()
            args = [str(a) for a in srv.get("args", [])] if isinstance(srv.get("args"), list) else []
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
        txt = codex_toml.read_text(encoding="utf-8", errors="replace")
        if "[mcp_servers.exomind]" in txt:
            sec = txt.split("[mcp_servers.exomind]", 1)[1]
            # Stop at next TOML table header
            next_tbl = re.search(r"(?m)^\[", sec)
            if next_tbl:
                sec = sec[: next_tbl.start()]
            cmd_m = re.search(r'(?m)^\s*command\s*=\s*(".*?"|\'.*?\')', sec)
            args_m = re.search(r"(?m)^\s*args\s*=\s*(\[.*?\])", sec, re.DOTALL)
            if cmd_m:
                try:
                    cmd_val = json.loads(cmd_m.group(1))
                except Exception:
                    cmd_val = cmd_m.group(1).strip("\"'")
                args_val: list[str] = []
                if args_m:
                    try:
                        parsed_args = json.loads(args_m.group(1))
                        if isinstance(parsed_args, list):
                            args_val = [str(a) for a in parsed_args]
                    except Exception:
                        args_val = []
                entries.append(
                    {
                        "kind": "mcp",
                        "target": "mcp:.codex/config.toml",
                        "file": ".codex/config.toml",
                        "executable": str(cmd_val),
                        "args": args_val,
                    }
                )

    # 3. Claude Code settings.json hooks
    claude_settings = root / ".claude" / "settings.json"
    if claude_settings.exists():
        try:
            data = json.loads(claude_settings.read_text(encoding="utf-8"))
        except Exception:
            data = None
        if isinstance(data, dict) and isinstance(data.get("hooks"), dict):
            seen_cmds: set[str] = set()
            for ev_entries in data["hooks"].values():
                if not isinstance(ev_entries, list):
                    continue
                for entry in ev_entries:
                    if not isinstance(entry, dict):
                        continue
                    for h in entry.get("hooks", []):
                        if not isinstance(h, dict):
                            continue
                        cmd = str(h.get("command") or "").strip()
                        if "exomind hook" in cmd and cmd not in seen_cmds:
                            seen_cmds.add(cmd)
                            exe = _extract_executable_from_cmd(cmd)
                            is_module = " -m exomind" in cmd
                            entries.append(
                                {
                                    "kind": "hook",
                                    "target": "hook:.claude/settings.json",
                                    "file": ".claude/settings.json",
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
        m = re.search(r'const\s+PYTHON_BIN\s*=\s*(".*?")', txt)
        if m:
            try:
                py_bin = str(json.loads(m.group(1)))
            except Exception:
                py_bin = m.group(1).strip('"')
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

    return entries
