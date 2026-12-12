"""Automatic agent lifecycle hooks (`session-start`, `session-end`) and idempotent hook installer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Sequence

from cogmem.tokenization import TiktokenCounter
from exomind.continuity import (
    _split_session_cards,
    append_daily_log,
    record_receipt,
    upsert_last_session_card,
    upsert_thread,
)
from exomind.onboarding import ExoMindWorkspace

AgentTarget = Literal["claude", "codex", "cursor", "opencode", "hermes", "antigravity", "all"]
ALL_AGENTS: tuple[str, ...] = ("claude", "codex", "cursor", "opencode", "hermes", "antigravity")

_MARKER_START = "<!-- exomind:hooks:start -->"
_MARKER_END = "<!-- exomind:hooks:end -->"


def _upsert_marked_block(path: Path, block: str) -> str:
    """Idempotently insert or replace a marked block inside a text/markdown file without clobbering user content."""
    marked = f"{_MARKER_START}\n{block.strip()}\n{_MARKER_END}"
    if path.exists():
        content = path.read_text(encoding="utf-8")
        pattern = re.compile(rf"(?ms){re.escape(_MARKER_START)}.*?{re.escape(_MARKER_END)}")
        if pattern.search(content):
            new_content = pattern.sub(marked, content, count=1)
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


def run_session_start(
    ws: ExoMindWorkspace,
    *,
    query: str = "",
    budget: int = 1000,
) -> dict[str, Any]:
    """Emit a token-budgeted context injection block (Core + Rules + latest Last-Session + Threads + MCDM recall)."""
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
        snippet = tok.truncate(cleaned, body_budget)
        block = header + snippet
        sections.append(block)
        used_tokens += tok.count_tokens(block)

    # 1. Hard-pinned Invariant Rules (B_rule <= 250)
    if ws.rules_path.exists():
        _try_add("Invariant Rules (M_rule, omega=5.0)", ws.rules_path.read_text(encoding="utf-8"), 250)

    # 2. Core Identity Anchor
    if ws.core_path.exists():
        _try_add("Core Identity", ws.core_path.read_text(encoding="utf-8"), 220)

    # 3. Latest Last-Session Handoff Card
    if ws.last_session_path.exists():
        _, cards = _split_session_cards(ws.last_session_path.read_text(encoding="utf-8"))
        if cards:
            _try_add("Latest Session Handoff", cards[0][1], 220)

    # 4. Active Open Threads
    if ws.threads_path.exists():
        threads_txt = ws.threads_path.read_text(encoding="utf-8")
        if "### " in threads_txt:
            _try_add("Active Threads", threads_txt, 180)

    # 5. Top MCDM-recalled dynamic facts in remaining budget
    rem_budget = max(0, budget - used_tokens)
    recalled_items: list[dict[str, Any]] = []
    if rem_budget >= 32:
        recall_q = query.strip() or ws.profile.project_name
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

    context_block = (
        f"<!-- ExoMind Session-Start | project={ws.dialogue_id} | budget={used_tokens}/{budget} -->\n"
        + "\n\n".join(sections)
    )
    return {
        "project": ws.dialogue_id,
        "budget_total": budget,
        "tokens_used": used_tokens,
        "recalled_count": len(recalled_items),
        "context_block": context_block,
    }


def run_session_end(
    ws: ExoMindWorkspace,
    *,
    summary: str,
    tag: str = "session",
    rules: Sequence[str] = (),
    threads: Sequence[str] = (),
    facts: Sequence[str] = (),
    decisions: Sequence[str] = (),
    files: Sequence[str] = (),
    session_id: str | None = None,
) -> dict[str, Any]:
    """Auto-record session end: daily log, Last-Session card, Threads, Rules, Facts (SQLite), and Receipt."""
    if not summary.strip():
        raise ValueError("session-end requires a non-empty --summary.")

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
            t_title, t_body = raw, summary.strip()
        updated_threads.append(upsert_thread(ws, t_title.strip(), t_body.strip(), status="open"))

    receipt = record_receipt(
        ws,
        summary=summary.strip(),
        files=files,
        decisions=decisions,
        session_id=session_id,
    )
    sid = receipt["session_id"]

    session_card = upsert_last_session_card(
        ws,
        summary=summary.strip(),
        tag=tag,
        session_id=sid,
        decisions=decisions,
        open_items=[t["title"] for t in updated_threads],
        refs=[*files, f"receipts/{Path(receipt['receipt_path']).name}"],
    )
    daily_path = append_daily_log(
        ws,
        summary=summary.strip(),
        tag=tag,
        session_id=sid,
        rules=rules,
        facts=facts,
        threads=[t["title"] for t in updated_threads],
    )

    return {
        "project": ws.dialogue_id,
        "session_id": sid,
        "daily_log": str(daily_path),
        "last_session": session_card,
        "threads_updated": updated_threads,
        "rules_stored": stored_rules,
        "facts_stored": stored_facts,
        "receipt": receipt,
    }


def _install_claude_hooks(base_dir: Path, proj_flag: str) -> list[dict[str, str]]:
    settings_path = base_dir / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    else:
        data = {}

    hooks = data.setdefault("hooks", {})
    start_cmd = f"exomind hook session-start{proj_flag}"
    stop_cmd = f'exomind hook session-end{proj_flag} --summary "Claude session checkpoint"'

    def _ensure_hook_event(event_name: str, cmd: str) -> None:
        entries = hooks.setdefault(event_name, [])
        for entry in entries:
            for h in entry.get("hooks", []):
                if h.get("command") == cmd:
                    return
        entries.append({"matcher": "", "hooks": [{"type": "command", "command": cmd}]})

    _ensure_hook_event("SessionStart", start_cmd)
    _ensure_hook_event("Stop", stop_cmd)
    settings_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    claude_md = base_dir / "CLAUDE.md"
    snippet = (
        "## ExoMind Cognitive Memory\n"
        f"- At session start, run `{start_cmd}` to load pinned `M_rule` invariants, `Core.md`, `Last-Session.md`, and MCDM-recalled facts.\n"
        f"- When a meaningful milestone completes, run `exomind hook session-end{proj_flag} --summary \"...\" --rule \"...\" --fact \"...\"`."
    )
    md_status = _upsert_marked_block(claude_md, snippet)
    return [
        {"agent": "claude", "file": str(settings_path), "status": "configured"},
        {"agent": "claude", "file": str(claude_md), "status": md_status},
    ]


def _install_codex_hooks(base_dir: Path, proj_flag: str) -> list[dict[str, str]]:
    agents_md = base_dir / "AGENTS.md"
    snippet = (
        "## ExoMind Cognitive Memory Protocol\n"
        f"- Session start: run `exomind hook session-start{proj_flag}` for budgeted context (`Rules`, `Core`, `Last-Session`, `Threads`, MCDM recall).\n"
        f"- Session end: run `exomind hook session-end{proj_flag} --summary \"...\"` to update `daily/`, `Last-Session.md`, `Threads.md`, and emit a receipt."
    )
    status = _upsert_marked_block(agents_md, snippet)
    return [{"agent": "codex", "file": str(agents_md), "status": status}]


def _install_cursor_hooks(base_dir: Path, proj_flag: str) -> list[dict[str, str]]:
    mdc_path = base_dir / ".cursor" / "rules" / "exomind.mdc"
    mdc_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "---\n"
        "description: ExoMind cognitive memory continuity & invariant rule enforcement\n"
        "alwaysApply: true\n"
        "---\n\n"
        f"1. Start sessions by running `exomind hook session-start{proj_flag}` and obeying all `M_rule` constraints.\n"
        f"2. End meaningful tasks by running `exomind hook session-end{proj_flag} --summary \"...\"`.\n"
    )
    mdc_path.write_text(content, encoding="utf-8")
    return [{"agent": "cursor", "file": str(mdc_path), "status": "configured"}]


def _install_opencode_hooks(base_dir: Path, proj_flag: str) -> list[dict[str, str]]:
    js_path = base_dir / ".opencode" / "plugins" / "exomind.js"
    js_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "// ExoMind OpenCode lifecycle plugin\n"
        "export const exomindHook = {\n"
        f'  sessionStart: "exomind hook session-start{proj_flag}",\n'
        f'  sessionEnd: "exomind hook session-end{proj_flag} --summary \\"OpenCode session checkpoint\\"",\n'
        "};\n"
    )
    js_path.write_text(content, encoding="utf-8")
    return [{"agent": "opencode", "file": str(js_path), "status": "configured"}]


def _install_hermes_hooks(base_dir: Path, proj_flag: str) -> list[dict[str, str]]:
    yaml_path = base_dir / ".hermes" / "exomind-hooks.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "name: exomind-memory\n"
        "hooks:\n"
        f'  session_start: "exomind hook session-start{proj_flag}"\n'
        f'  session_end: "exomind hook session-end{proj_flag} --summary \\"Hermes session checkpoint\\""\n'
    )
    yaml_path.write_text(content, encoding="utf-8")
    return [{"agent": "hermes", "file": str(yaml_path), "status": "configured"}]


def _install_antigravity_hooks(base_dir: Path, proj_flag: str) -> list[dict[str, str]]:
    skill_path = base_dir / ".agents" / "skills" / "exomind" / "SKILL.md"
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "---\n"
        "name: exomind\n"
        "description: ExoMind cognitive memory continuity, invariant rule enforcement, and budgeted MCDM recall.\n"
        "---\n\n"
        "# ExoMind Skill\n\n"
        f"- At session start, run `exomind hook session-start{proj_flag}`.\n"
        f"- After meaningful work, run `exomind hook session-end{proj_flag} --summary \"...\"`.\n"
    )
    skill_path.write_text(content, encoding="utf-8")
    return [{"agent": "antigravity", "file": str(skill_path), "status": "configured"}]


def install_agent_hooks(
    base_dir: Path | str,
    *,
    agent: AgentTarget = "all",
    project_slug: str | None = None,
) -> dict[str, Any]:
    """Idempotently install native automatic ExoMind hook configs for one or all supported AI agents."""
    root = Path(base_dir)
    proj_flag = f" --project {project_slug}" if project_slug else ""
    targets = list(ALL_AGENTS) if agent == "all" else [agent]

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
        installed.extend(installers[t](root, proj_flag))

    return {"base_dir": str(root), "agent": agent, "installed": installed}


def detect_installed_hooks(base_dir: Path | str) -> dict[str, bool]:
    """Check which agent hook configurations are present under `base_dir`."""
    root = Path(base_dir)
    claude_ok = (root / ".claude" / "settings.json").exists() and (
        "exomind hook" in (root / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    codex_ok = (root / "AGENTS.md").exists() and (_MARKER_START in (root / "AGENTS.md").read_text(encoding="utf-8"))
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
