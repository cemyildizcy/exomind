"""CLI entrypoint for `exomind` v1.0.5 (lazy imports for fast startup, UTF-8 safe on Windows)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from exomind import __version__

_AGENT_CHOICES: tuple[str, ...] = (
    "claude",
    "codex",
    "cursor",
    "opencode",
    "hermes",
    "antigravity",
    "all",
    "auto",
)
_HARNESS_CHOICES: tuple[str, ...] = (
    "default",
    "claude",
    "codex",
    "antigravity",
    "opencode",
    "hermes",
)


def _configure_console_utf8() -> None:
    """Reconfigure stdout/stderr to UTF-8 with replacement so Windows cp857/cp1252 never crash."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _resolve_dir(args: argparse.Namespace, fallback: str | None = None) -> Path:
    val = getattr(args, "dir", None)
    if val is not None:
        return Path(val)
    if fallback:
        return Path(fallback)
    return Path(".")


def _read_piped_stdin(stdin_text: str | None = None, *, timeout_s: float = 0.05) -> str:
    """Read optional piped hook JSON from stdin without EVER blocking on an idle open pipe."""
    if stdin_text is not None:
        return stdin_text
    stream = sys.stdin
    if stream is None:
        return ""
    try:
        if stream.isatty():
            return ""
    except Exception:
        return ""

    # In-memory test streams (e.g. io.StringIO) have no fileno()
    try:
        fd = stream.fileno()
    except Exception:
        try:
            return stream.read()
        except Exception:
            return ""

    if sys.platform == "win32":
        import ctypes
        import msvcrt
        import os
        import time

        FILE_TYPE_DISK = 0x0001
        FILE_TYPE_CHAR = 0x0002
        FILE_TYPE_PIPE = 0x0003
        kernel32 = ctypes.windll.kernel32
        try:
            handle = msvcrt.get_osfhandle(fd)
        except Exception:
            return ""
        ftype = int(kernel32.GetFileType(ctypes.c_void_p(handle))) & 0x7FFF
        if ftype == FILE_TYPE_CHAR:
            return ""
        if ftype == FILE_TYPE_DISK:
            try:
                return stream.read()
            except Exception:
                return ""
        if ftype == FILE_TYPE_PIPE:
            avail = ctypes.c_uint32(0)
            deadline = time.monotonic() + timeout_s
            chunks: list[bytes] = []
            while True:
                avail.value = 0
                ok = kernel32.PeekNamedPipe(
                    ctypes.c_void_p(handle),
                    None,
                    0,
                    None,
                    ctypes.byref(avail),
                    None,
                )
                if not ok:
                    # Pipe closed / EOF reached
                    break
                if avail.value > 0:
                    data = os.read(fd, min(avail.value, 65536))
                    if not data:
                        break
                    chunks.append(data)
                    deadline = time.monotonic() + 0.02
                    continue
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.005)
            return b"".join(chunks).decode("utf-8", errors="replace")
        return ""

    # POSIX non-blocking readiness check via select()
    import select

    try:
        ready, _, _ = select.select([fd], [], [], timeout_s)
    except Exception:
        return ""
    if not ready:
        return ""
    try:
        return stream.read()
    except Exception:
        return ""


def _add_common_dir_arg(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--dir",
        default=argparse.SUPPRESS,
        help="Workspace or project directory (walks parent dirs to find `.exomind/`).",
    )


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except Exception:
        return False


def _render_unicode_box(title: str, rows: Sequence[tuple[str, str]], *, min_width: int = 66) -> str:
    """Render a crisp, aligned Unicode rounded summary card for terminal screenshots."""
    label_w = max((len(lbl) for lbl, _ in rows), default=0)
    content_lines = [f" {lbl:<{label_w}} : {val} " for lbl, val in rows]
    title_line = f" {title} "
    inner_w = max(min_width, len(title_line), *(len(ln) for ln in content_lines))

    top = f"╭{'─' * inner_w}╮"
    hdr = f"│{title_line:<{inner_w}}│"
    sep = f"├{'─' * inner_w}┤"
    body = [f"│{ln:<{inner_w}}│" for ln in content_lines]
    bot = f"╰{'─' * inner_w}╯"
    return "\n".join([top, hdr, sep, *body, bot])


def _format_import_summary_box(res: dict[str, object]) -> str:
    """Format `exomind import` results into a screenshot-worthy Unicode summary box."""
    dry_tag = " [DRY RUN]" if res.get("dry_run") else ""
    files = list(res.get("files_scanned") or [])  # type: ignore[arg-type]
    files_preview = ", ".join(str(f) for f in files[:4])
    if len(files) > 4:
        files_preview += f", +{len(files) - 4} more"
    files_val = f"{len(files)} ({files_preview})" if files else "0 (none found)"

    rules_n = int(res.get("rules_pinned", 0))  # type: ignore[arg-type]
    rule_tok = int(res.get("rule_tokens_used", 0))  # type: ignore[arg-type]
    raw_cap = res.get("rule_token_cap")
    rule_cap = "unlimited" if raw_cap is None else str(int(raw_cap))  # type: ignore[arg-type]
    ctx_n = int(res.get("context_cards_indexed", 0))  # type: ignore[arg-type]
    dup_n = int(res.get("skipped_duplicates", 0))  # type: ignore[arg-type]
    raw_tok = int(res.get("raw_file_tokens", 0))  # type: ignore[arg-type]
    budget_tok = int(res.get("recall_budget_tokens", 1000))  # type: ignore[arg-type]
    savings = float(res.get("estimated_savings_pct", 0.0))  # type: ignore[arg-type]

    rows = [
        ("Files scanned", files_val),
        ("Rules pinned (CR=0.000)", f"{rules_n} ({rule_tok}/{rule_cap} tok rule lane)"),
        ("Context cards indexed", f"{ctx_n} semantic card(s) | skipped={dup_n} dup(s)"),
        (
            "Token savings",
            f"Raw file tokens {raw_tok:,} -> Budgeted recall <={budget_tok:,} tok (est. {savings:.1f}% savings)",
        ),
    ]
    return _render_unicode_box(f"ExoMind v{__version__} · First-60-Second Importer{dry_tag}", rows)


def _format_import_notes(res: dict[str, object]) -> list[str]:
    """Lines below the import box: contradictions left for the user and lines that were already replaced."""
    lines: list[str] = []
    if replaced := int(res.get("skipped_replaced", 0)):  # type: ignore[call-overload]
        lines.append(f"  [skipped] {replaced} line(s) that a newer memory already replaced were not brought back.")
    for c in list(res.get("conflicts") or []):  # type: ignore[call-overload]
        lines.append(
            f"  [possible conflict] Both stay active; `exomind forget <id>` removes the outdated one:\n"
            f"    imported {c['card_id']}: {c['text'][:120]}\n"
            f"    existing {c['existing_card_id']}: {c['existing_text'][:120]}"
        )
    return lines


def _format_init_import_hint(base_dir: Path, lang: str) -> str | None:
    from exomind.importer import discover_instruction_files

    found = discover_instruction_files(base_dir)
    if not found:
        return None
    names = ", ".join(p.name for p in found[:3])
    if len(found) > 3:
        names += f", +{len(found) - 3} more"
    if lang == "tr":
        return f"İpucu: Mevcut talimat dosyası bulundu ({names}) — kuralları hemen içe aktarmak için `exomind import` çalıştır."
    return f"Tip: Found existing instruction file(s) ({names}) — run `exomind import` to pin rules & cut context bloat."


def _cmd_init(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    from exomind.importer import import_existing_rules
    from exomind.onboarding import (
        ExoMindProfile,
        _split_items,
        init_exomind_workspace,
        interactive_onboarding,
    )

    base_dir = _resolve_dir(args)
    force = bool(getattr(args, "force", False))
    import_existing = bool(getattr(args, "import_existing", False))

    def _finish_init(ws: object, lang: str, auto_fallback: bool = False, interactive: bool = False) -> int:
        ws_root: Path = ws.project_root.resolve()  # type: ignore[attr-defined]
        ws_dir: Path = ws.workspace_dir.resolve()  # type: ignore[attr-defined]
        import_res = import_existing_rules(ws, base_dir=ws_root) if import_existing else None  # type: ignore[arg-type]
        if args.json:
            payload = ws.status()  # type: ignore[attr-defined]
            if import_res is not None:
                payload["import"] = import_res
            output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if not interactive:
            if auto_fallback:
                if lang == "tr":
                    output_fn("[bilgi] Etkileşimsiz terminal algılandı; çalışma alanı varsayılanlarla başlatıldı.")
                else:
                    output_fn("[info] Non-interactive terminal detected; initialized workspace with defaults.")
            if lang == "tr":
                obs_str = "obsidian=açık" if ws.profile.obsidian else "obsidian=kapalı"  # type: ignore[attr-defined]
                output_fn(
                    f"ExoMind çalışma alanı başlatıldı: {ws_dir} "
                    f"({len(ws.profile.rules)} değişmez kural, {obs_str})"  # type: ignore[attr-defined]
                )
                output_fn(f"Açacağın ana klasör (kasa / proje kökü): {ws_root}")
                output_fn(f"Bellek dosyalarının tutulduğu yer:       {ws_dir}")
                output_fn(
                    "İlk açılış yönergesi: Ajanında bu klasörü aç, `exomind hooks install --auto --mcp` ile bağla, "
                    "`exomind doctor` ve `exomind audit` ile doğrula."
                )
            else:
                obs_str = "obsidian=on" if ws.profile.obsidian else "obsidian=off"  # type: ignore[attr-defined]
                output_fn(
                    f"Initialized ExoMind workspace: {ws_dir} "
                    f"({len(ws.profile.rules)} invariant rules, {obs_str})"  # type: ignore[attr-defined]
                )
                output_fn(f"Folder to open (vault / project root): {ws_root}")
                output_fn(f"Where memory files are stored:         {ws_dir}")
                output_fn(
                    "First-launch guide: open this folder in your agent, run `exomind hooks install --auto --mcp`, "
                    "then verify with `exomind doctor` and `exomind audit`."
                )

        if import_res is not None:
            output_fn(_format_import_summary_box(import_res))
            for line in _format_import_notes(import_res):
                output_fn(line)
        else:
            hint = _format_init_import_hint(ws_root, lang)
            if hint:
                output_fn(hint)
        return 0

    def _run_non_interactive(auto_fallback: bool = False) -> int:
        lang = args.lang
        default_proj = base_dir.resolve().name or ("Ana Proje" if lang == "tr" else "Main Project")
        profile = ExoMindProfile(
            language=lang,
            user_name=args.user or ("Kullanıcı" if lang == "tr" else "User"),
            user_context=args.context or "",
            agent_name=args.agent or "ExoMind",
            agent_role=args.role or ("Bilişsel Düşünme Ortağı" if lang == "tr" else "Cognitive Thinking Partner"),
            agent_tone=args.tone or ("doğrudan, yüksek sinyal" if lang == "tr" else "direct, concise, high-signal"),
            project_name=args.project or default_proj,
            goals=_split_items(args.goal or ""),
            rules=[*_split_items(args.rules or ""), *(r.strip() for r in (getattr(args, "rule_items", None) or []) if r.strip())],
            obsidian=bool(args.obsidian),
        )
        ws = init_exomind_workspace(base_dir, profile, force=force)
        return _finish_init(ws, lang=lang, auto_fallback=auto_fallback, interactive=False)

    auto_non_interactive = (not args.non_interactive) and (input_fn is input) and (not _stdin_is_tty())
    try:
        if args.non_interactive or auto_non_interactive:
            return _run_non_interactive(auto_fallback=auto_non_interactive)

        try:
            ws = interactive_onboarding(
                base_dir,
                force=force,
                default_lang=args.lang,
                default_obsidian=bool(args.obsidian),
                default_project=args.project or None,
                default_user=args.user or None,
                default_agent=args.agent or None,
                input_fn=input_fn,
                output_fn=output_fn,
            )
        except EOFError:
            return _run_non_interactive(auto_fallback=True)
        return _finish_init(ws, lang=ws.profile.language, auto_fallback=False, interactive=True)
    except FileExistsError as exc:
        output_fn(f"Error: {exc}")
        return 1


def _cmd_import(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.importer import import_existing_rules
    from exomind.onboarding import load_active_workspace

    base_dir = _resolve_dir(args)
    ws = load_active_workspace(base_dir, project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1

    res = import_existing_rules(
        ws,
        base_dir=base_dir,
        files=args.files or None,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        output_fn(_format_import_summary_box(res))
        for line in _format_import_notes(res):
            output_fn(line)
        if res["missing_files"]:
            output_fn(f"Warning: Missing file(s) skipped: {', '.join(res['missing_files'])}")
    return 0


def _cmd_status(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.continuity import parse_threads
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    st = ws.status()
    if args.json:
        output_fn(json.dumps(st, ensure_ascii=False, indent=2))
    else:
        tc = st["tier_counts"]
        jev_state = (st.get("jev") or {}).get("state", "disabled")
        obs_str = "on" if st["obsidian"] else "off"
        threads_text = ws.threads_path.read_text(encoding="utf-8", errors="replace") if ws.threads_path.exists() else ""
        open_threads = sum(1 for t in parse_threads(threads_text) if t.section == "open")
        from exomind.hooks import read_last_injection
        from exomind.mcp_server import MCP_TOOLS
        from exomind.memory_policy import describe_rule_lane

        lane_str = describe_rule_lane(st.get("rule_lane_tokens"))
        rows = [
            ("Workspace", f"{st['project_name']} ({st['project_slug']})"),
            ("Profile", f"user={st['user_name']} | agent={st['agent_name']} | lang={st['language']}"),
            ("Pinned Rules", f"{tc['rule']} active (CR=0.000)"),
            ("Memory Cards", f"{st['total_cards']} (rule={tc['rule']}, semantic={tc['semantic']}, episodic={tc['episodic']})"),
            ("Open Threads", f"{open_threads} open | Goals: {st['goals_count']}"),
            ("Budget / MCP", f"1,000 tok + rule lane ({lane_str}) | {len(MCP_TOOLS)} MCP tools"),
            ("Integrations", f"obsidian={obs_str} | jev={jev_state}"),
            ("Path", str(st["workspace_dir"])),
        ]
        last_inj = read_last_injection(ws)
        if last_inj:
            r_info = last_inj.get("rules") or {}
            cut = [str(t.get("section")) for t in (last_inj.get("truncated_sections") or []) if isinstance(t, dict)]
            rows.insert(
                6,
                (
                    "Last Injection",
                    f"{last_inj.get('hook', '?')} | rules {r_info.get('shown_in_full', 0)}/{r_info.get('total', 0)} full"
                    f" | {last_inj.get('chars', 0):,}/{last_inj.get('char_ceiling', 0):,} chars"
                    f" | truncated: {', '.join(dict.fromkeys(cut)) or 'none'}",
                ),
            )
        if st.get("expired_cards"):
            rows.insert(5, ("Expired", f"{st['expired_cards']} card(s) hidden from recall (`exomind compact --expired`)"))
        output_fn(_render_unicode_box(f"ExoMind v{__version__} · Local Second Brain", rows))
    return 0


def _cmd_remember(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    if not args.text or not args.text.strip():
        output_fn("Error: Cannot remember empty text.")
        return 2
    from exomind.memory_policy import parse_path_globs, resolve_expiry

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    expires_at = resolve_expiry(expires=getattr(args, "expires", None), ttl=getattr(args, "ttl", None))
    path_globs = parse_path_globs(getattr(args, "paths", None))
    force_rule = bool(args.rule) or bool(path_globs)
    card = ws.remember(
        args.text,
        speaker=args.speaker,
        force_rule=force_rule,
        force_semantic=bool(getattr(args, "semantic", False)) and not force_rule,
        expires_at=expires_at,
        paths=path_globs or None,
    )
    lint_warning = list(card.metadata.get("rule_shape_warning", []))
    superseded_ids = list(card.metadata.get("superseded_card_ids", []))
    superseded_texts = list(card.metadata.get("superseded_texts", []))
    payload = {
        "card_id": card.card_id,
        "rule_id": card.rule_prop.rule_id if card.rule_prop else None,
        "tier": card.tier.value,
        "omega": card.omega,
        "token_count": card.token_count,
        "entities": list(card.entities),
        "concept_roots": list(card.concept_roots),
        "superseded_card_ids": superseded_ids,
        "superseded_texts": superseded_texts,
        "possible_conflict_card_ids": list(card.metadata.get("possible_conflict_card_ids", [])),
        "importance_reason": card.metadata.get("importance_reason"),
        "expires_at": card.metadata.get("expires_at"),
        "paths": list(card.metadata.get("paths", [])),
        "warnings": [] if getattr(args, "force", False) else lint_warning,
        "text": card.text,
    }
    if args.json:
        output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"[stored] {card.card_id} | tier={card.tier.value} | omega={card.omega:.1f} | "
            f"tokens={card.token_count}\n  {card.text}"
        )
        reason = str(card.metadata.get("importance_reason") or "")
        if card.tier.value == "rule":
            output_fn(f"  Tier: rule (pinned every session). Not a rule? `exomind demote {card.card_id}`")
        else:
            why = " (rule-shaped lint: looks like status/knowledge)" if reason == "rule_shape_demoted" else ""
            output_fn(
                f"  Tier: {card.tier.value}{why}. Make it a pinned rule: `exomind retier {card.card_id} --to rule`"
            )
        if payload["expires_at"]:
            output_fn(f"  Expires: {payload['expires_at']}")
        if payload["paths"]:
            output_fn(f"  Path-scoped: injected only when touching {', '.join(payload['paths'])}")
        if lint_warning and not getattr(args, "force", False):
            output_fn(
                f"  [warning] This rule looks like project status/knowledge ({', '.join(lint_warning)}). "
                f"Rules should be short durable constraints; consider `exomind demote {card.card_id}` "
                "(pass --force to silence this warning)."
            )
        what = "rule(s)" if card.tier.value == "rule" else "memory card(s)"
        if superseded_ids:
            output_fn(
                f"  [conflict] Superseded {len(superseded_ids)} conflicting {what}: {', '.join(superseded_ids)}"
            )
        kind = "rule" if card.tier.value == "rule" else "memory"
        for pid, ptxt in zip(
            card.metadata.get("possible_conflict_card_ids", []), card.metadata.get("possible_conflict_texts", [])
        ):
            output_fn(
                f"  [possible conflict] {pid} stays active: {ptxt[:120]}\n"
                f"    If the new {kind} replaces it, run `exomind supersede {pid} \"<new {kind}>\"`."
            )
    return 0


def _cmd_retier(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    target = "semantic" if args.command == "demote" else args.to
    res = ws.retier_card(args.id, target)
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"[retiered] {res['old_card_id']} ({res['old_tier']}) -> {res['new_card_id']} ({res['new_tier']})\n"
            f"  {res['text']}"
        )
        for w in res.get("warnings") or []:
            output_fn(f"  [warning] rule-shape lint: {w}")
    return 0


def _cmd_rules(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    if getattr(args, "rules_action", None) != "lint":
        output_fn("Usage: exomind rules lint")
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    flagged = ws.lint_rules()
    total = len(ws.list_cards(tier="rule"))
    if args.json:
        output_fn(
            json.dumps(
                {"project": ws.dialogue_id, "rules_total": total, "flagged_count": len(flagged), "flagged": flagged},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if not flagged:
        output_fn(f"[rules lint] {total} active rule(s); all look like short durable rules.")
        return 0
    output_fn(f"[rules lint] {len(flagged)}/{total} rule(s) look like project status/knowledge:")
    for item in flagged:
        preview = item["text"] if len(item["text"]) <= 90 else item["text"][:87].rstrip() + "..."
        output_fn(f"  - {item['card_id']} | {item['tokens']} tok | {', '.join(item['reasons'])}")
        output_fn(f"      {preview}")
        output_fn(f"      fix: {item['command']}")
    return 0


def _cmd_recall(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    if not args.query or not args.query.strip():
        output_fn("Error: Recall query cannot be empty.")
        return 2
    if args.budget < 0:
        output_fn(f"Error: --budget must be >= 0, got {args.budget}.")
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    dec = ws.recall(
        args.query,
        arm_id=args.arm,
        budget_total=args.budget,
        use_jev=getattr(args, "jev", None),
        show_expired=bool(getattr(args, "show_expired", False)),
    )
    b_map = {b.card_id: b for b in dec.ranked_breakdowns}
    selected_out = []
    for c in dec.selected_cards:
        b = b_map.get(c.card_id)
        selected_out.append(
            {
                "card_id": c.card_id,
                "tier": c.tier.value,
                "text": c.text,
                "score": round(b.score, 4) if b else 0.0,
                "eta_sem": round(b.eta_sem, 4) if b else 0.0,
                "eta_temp": round(b.eta_temp, 4) if b else 0.0,
                "eta_graph": round(b.eta_graph, 4) if b else 0.0,
                "zero_seed": b.zero_seed_fallback if b else False,
            }
        )
    vault_notes_out = [
        {
            "path": h.path,
            "title": h.title,
            "snippet": h.snippet,
            "score": h.score,
        }
        for h in dec.vault_hits
    ]
    payload = {
        "arm_id": dec.arm_id,
        "budget_total": dec.budget_total,
        "budget_rule_used": dec.budget_rule_used,
        "budget_dyn_used": dec.budget_dyn_used,
        "raw_history_tokens": dec.raw_history_tokens,
        "pinned_rules": [{"card_id": r.card_id, "omega": r.omega, "text": r.text} for r in dec.pinned_rules],
        "selected_cards": selected_out,
        "vault_notes": vault_notes_out,
    }
    if dec.jev_report is not None:
        payload["jev"] = dec.jev_report
    if args.json:
        output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"=== ExoMind recall ({dec.arm_id}) | "
            f"dyn={dec.budget_dyn_used}/{dec.budget_total} + rule lane={dec.budget_rule_used} ==="
        )
        if dec.jev_report is not None:
            jr = dec.jev_report
            output_fn(
                f"[JEV]: status={jr.get('status')} | screening={jr.get('screening')}"
                + (f" | reason={jr.get('reason')}" if jr.get("reason") else "")
            )
            quarantined = jr.get("quarantined_cards") or []
            if quarantined:
                q_ids = ", ".join(str(q.get("card_id")) for q in quarantined)
                output_fn(
                    f"[SECURITY WARNING] Quarantined {len(quarantined)} prompt-injection card(s): {q_ids}"
                )
        if dec.pinned_rules:
            output_fn("[PINNED RULES (M_rule)]:")
            for r in dec.pinned_rules:
                output_fn(f"  - (omega={r.omega:.1f}) {r.text}")
        if selected_out:
            output_fn("[SELECTED MEMORY (Explainable MCDM)]:")
            for item in selected_out:
                output_fn(
                    f"  - [{item['tier']}] score={item['score']:.3f} "
                    f"(eta_sem={item['eta_sem']:.2f}, eta_temp={item['eta_temp']:.2f}, eta_graph={item['eta_graph']:.2f}) "
                    f"{item['text']}"
                )
        if dec.vault_hits:
            output_fn("[VAULT & KNOWLEDGE NOTES (read source file for full details)]:")
            for vh in dec.vault_hits:
                output_fn(f"  - {vh.path} ({vh.title}) | score={vh.score:.3f}")
                if vh.snippet:
                    output_fn(f"    {vh.snippet}")
        if not selected_out and not dec.pinned_rules and not dec.vault_hits:
            output_fn("  (no memories matched)")
    return 0


def _cmd_list(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import _is_card_active, load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    cards = ws.list_cards(tier=args.tier, include_inactive=bool(args.inactive))
    items = [
        {
            "card_id": c.card_id,
            "rule_id": c.rule_prop.rule_id if c.rule_prop else None,
            "tier": c.tier.value,
            "active": _is_card_active(c),
            "omega": c.omega,
            "retrieval_count": c.retrieval_count,
            "superseded_by": c.rule_prop.superseded_by if c.rule_prop else c.metadata.get("archived_reason"),
            "text": c.text,
        }
        for c in cards
    ]
    if args.json:
        output_fn(json.dumps({"project": ws.dialogue_id, "count": len(items), "cards": items}, ensure_ascii=False, indent=2))
    else:
        if not items:
            output_fn("No matching memory cards found.")
            return 0
        for item in items:
            state = "active" if item["active"] else f"inactive({item['superseded_by'] or 'archived'})"
            output_fn(
                f"  - {item['card_id']} [{item['tier']} | {state} | omega={item['omega']:.1f}] {item['text']}"
            )
    return 0


def _cmd_inspect(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    info = ws.inspect_card(args.id)
    if info is None:
        output_fn(f"Error: Card or rule not found: {args.id}")
        return 2
    if args.json:
        output_fn(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        status_str = "active" if info["active"] else "inactive"
        output_fn(
            f"Card {info['card_id']} | tier={info['tier']} | status={status_str} | "
            f"omega={info['omega']:.1f} | retention={info['current_retention']:.3f} | "
            f"retrievals={info['retrieval_count']}\n"
            f"  Text: {info['text']}\n"
            f"  Entities: {', '.join(info['entities']) or '(none)'}"
        )
        if info["rule"]:
            rp = info["rule"]
            output_fn(
                f"  Rule: id={rp['rule_id']} | key={rp['entity_key']} | polarity={rp['polarity']} | "
                f"active={rp['active']} | superseded_by={rp['superseded_by']}"
            )
    return 0


def _cmd_supersede(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    if not args.new_text or not args.new_text.strip():
        output_fn("Error: Replacement text for supersede cannot be empty.")
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    res = ws.supersede_card(args.id, args.new_text, speaker=args.speaker)
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        label = "New rule" if res.get("tier") == "rule" else f"New {res.get('tier') or 'card'} card"
        output_fn(
            f"[superseded] {res['superseded_card_id']} -> {res['new_card_id']} ({res['new_rule_id']})\n"
            f"  {label}: {res['new_text']}"
        )
    return 0


def _cmd_forget(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    res = ws.forget_card(args.id, reason=args.reason)
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        output_fn(f"[forgotten] {res['card_id']} ({res['tier']}) -> archived in {res['archive_path']}")
    return 0


def _save_pending_hook_request(workspace_dir: Path, request: dict[str, Any]) -> Path:
    from tempfile import NamedTemporaryFile

    from exomind.memory_policy import strip_private
    from exomind.portable import redact_secrets

    def clean(value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {clean(k): clean(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(item, key) for item in value]
        if isinstance(value, str):
            value = strip_private(value)
            if key is not None:
                prefix = f"{key}="
                redacted, _ = redact_secrets(prefix + value)
                if redacted.startswith(prefix):
                    return redacted.removeprefix(prefix)
            return redact_secrets(value)[0]
        return value

    body = json.dumps(clean(request), ensure_ascii=False, indent=2) + "\n"
    pending = workspace_dir / "session-state" / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", errors="backslashreplace", dir=pending,
                            prefix="session-end-", suffix=".json", delete=False) as handle:
        handle.write(body)
        return Path(handle.name)


def _cmd_hook(
    args: argparse.Namespace,
    output_fn: Callable[[str], None] = print,
    *,
    stdin_text: str | None = None,
) -> int:
    import time

    from exomind.hooks import (
        CLAUDE_CONTEXT_EVENTS,
        _antigravity_notice_waiting_fast,
        consume_antigravity_notice,
        detect_antigravity_checkpoint_count,
        detect_antigravity_latest_checkpoint_step,
        extract_antigravity_prompt,
        hash_prompt_text,
        is_antigravity_nonhuman_turn,
        is_optout_prompt,
        parse_hook_stdin,
        queue_antigravity_notice,
        read_antigravity_sessions,
        read_session_state,
        record_antigravity_session,
        run_post_tool,
        run_pre_compact,
        run_session_end,
        run_session_start,
        run_stop,
        run_user_prompt,
        sanitize_hook_output,
        truncate_utf8_bytes,
        write_session_state,
    )
    from exomind.locking import VaultLockTimeout, vault_lock
    from exomind.onboarding import load_active_workspace

    raw_stdin = _read_piped_stdin(stdin_text)
    stdin_payload = parse_hook_stdin(raw_stdin)
    raw_cwd = stdin_payload.get("cwd")
    stdin_cwd = raw_cwd.strip() if isinstance(raw_cwd, str) and raw_cwd.strip() else None
    if not stdin_cwd:
        wpaths = stdin_payload.get("workspacePaths")
        if isinstance(wpaths, list):
            for wp in wpaths:
                if isinstance(wp, str) and wp.strip():
                    stdin_cwd = wp.strip()
                    break
    base_dir = _resolve_dir(args, fallback=stdin_cwd)

    harness = getattr(args, "harness", "default")
    fmt = getattr(args, "format", "default")
    if harness == "default" and fmt == "antigravity":
        harness = "antigravity"
    json_harnesses = {"claude", "codex", "opencode", "hermes"}
    from exomind.memory_policy import context_char_ceiling

    char_ceiling = context_char_ceiling(harness)

    def _fail_open() -> int:
        if harness == "antigravity":
            output_fn(json.dumps({"decision": "stop"} if args.hook_action == "stop" else {}))
        else:
            output_fn("{}")
        return 0

    def _emit_context(pascal_event: str, text: str) -> int:
        from exomind.hooks import _truncate_chars_with_marker

        cleaned = sanitize_hook_output(text).strip()
        if harness != "codex" and len(cleaned) > char_ceiling:  # codex: 10,000-byte cap below
            # Final-output ceiling: covers prepended Antigravity notices and PostToolUse context too
            cleaned, _omitted = _truncate_chars_with_marker(cleaned, char_ceiling, hint="exomind status")
        if harness == "antigravity":
            if cleaned:
                output_fn(
                    json.dumps(
                        {"injectSteps": [{"systemMessage": {"systemMessage": cleaned}}]},
                        ensure_ascii=False,
                    )
                )
            else:
                output_fn("{}")
            return 0
        if harness in json_harnesses:
            if not cleaned:
                output_fn("{}")
                return 0
            if harness in ("claude", "codex") and pascal_event not in CLAUDE_CONTEXT_EVENTS:
                # Side effects already ran; these events reject hookSpecificOutput (E2E E1: PreCompact)
                output_fn("{}")
                return 0
            if harness == "codex":
                cleaned = truncate_utf8_bytes(cleaned, 10_000)
            output_fn(
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": pascal_event,
                            "additionalContext": cleaned,
                        }
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        return 0

    action = args.hook_action
    ag_midturn_notice_waiting = False
    if harness == "antigravity" and action in ("session-start", "pre-invocation"):
        inv_num = stdin_payload.get("invocationNum")
        if isinstance(inv_num, int) and not isinstance(inv_num, bool) and inv_num != 0:
            if not _antigravity_notice_waiting_fast(base_dir, args.project, stdin_payload.get("conversationId")):
                output_fn("{}")
                return 0
            ag_midturn_notice_waiting = True
        if is_antigravity_nonhuman_turn(stdin_payload, event="PreInvocation"):
            output_fn("{}")
            return 0

    try:
        ws = load_active_workspace(base_dir, project_slug=args.project)
    except Exception:
        if harness != "default":
            return _fail_open()
        raise
    if ws is None:
        if harness != "default":
            return _fail_open()
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1

    try:
        if action in ("session-start", "pre-invocation"):
            if args.budget < 0:
                if harness != "default":
                    return _fail_open()
                output_fn(f"Error: --budget must be >= 0, got {args.budget}.")
                return 2
            if harness == "antigravity":
                raw_conv = stdin_payload.get("conversationId")
                conv_id = (
                    str(raw_conv).strip()
                    if raw_conv is not None and not isinstance(raw_conv, bool) and str(raw_conv).strip()
                    else None
                )
                if ag_midturn_notice_waiting:
                    if conv_id is not None:
                        pending_notice = consume_antigravity_notice(ws, conv_id)
                        if pending_notice:
                            return _emit_context("PreInvocation", pending_notice)
                    output_fn("{}")
                    return 0

                ag_prompt = extract_antigravity_prompt(stdin_payload)
                cp_count = detect_antigravity_checkpoint_count(stdin_payload)
                cp_step = detect_antigravity_latest_checkpoint_step(stdin_payload)
                pending_notice = consume_antigravity_notice(ws, conv_id) if conv_id is not None else ""

                def _prepend_notice(txt: str) -> str:
                    if pending_notice and txt.strip():
                        return pending_notice.rstrip() + "\n\n" + txt.strip()
                    return pending_notice.strip() or txt

                if conv_id is not None:
                    sstate = read_session_state(ws, conv_id)
                    already_started = (sstate.get("started_at") is not None) or (
                        conv_id in read_antigravity_sessions(ws)
                    )
                    if not already_started:
                        if ag_prompt and is_optout_prompt(ag_prompt):
                            sstate["started_at"] = time.time()
                            sstate["optout"] = True
                            sstate["dirty_since"] = None
                            sstate["last_prompt_hash"] = hash_prompt_text(ag_prompt)
                            sstate["antigravity_checkpoints"] = cp_count
                            sstate["antigravity_checkpoint_step"] = cp_step
                            write_session_state(ws, conv_id, sstate)
                            record_antigravity_session(ws, conv_id)
                            output_fn("{}")
                            return 0
                        res = run_session_start(
                            ws,
                            query=getattr(args, "query", "") or ag_prompt or "",
                            budget=args.budget,
                            stdin_payload=stdin_payload,
                            char_ceiling=char_ceiling,
                        )
                        sstate["started_at"] = time.time()
                        sstate["antigravity_checkpoints"] = cp_count
                        sstate["antigravity_checkpoint_step"] = cp_step
                        if ag_prompt:
                            p_hash = hash_prompt_text(ag_prompt)
                            sstate["last_prompt_hash"] = p_hash
                            if action == "session-start":
                                sstate["pending_prompt_hash"] = p_hash
                        write_session_state(ws, conv_id, sstate)
                        record_antigravity_session(ws, conv_id)
                        return _emit_context("SessionStart", _prepend_notice(str(res.get("context_block") or "")))

                    # Antigravity CHECKPOINT compaction detected (count OR highest step_index increased)
                    prev_cp_count = int(sstate.get("antigravity_checkpoints") or 0)
                    prev_cp_step = sstate.get("antigravity_checkpoint_step")
                    step_increased = cp_step is not None and (prev_cp_step is None or cp_step > int(prev_cp_step))
                    if cp_count > prev_cp_count or step_increased:
                        sstate["antigravity_checkpoints"] = max(cp_count, prev_cp_count)
                        if cp_step is not None:
                            sstate["antigravity_checkpoint_step"] = cp_step
                        sstate["delivered_ids"] = []
                        sstate["scoped_rules_delivered"] = []
                        if ag_prompt:
                            sstate["last_prompt_hash"] = hash_prompt_text(ag_prompt)
                        write_session_state(ws, conv_id, sstate)
                        compact_payload = {**stdin_payload, "source": "compact"}
                        res = run_session_start(
                            ws,
                            query=getattr(args, "query", "") or ag_prompt or "",
                            budget=args.budget,
                            stdin_payload=compact_payload,
                            char_ceiling=char_ceiling,
                        )
                        return _emit_context("SessionStart", _prepend_notice(str(res.get("context_block") or "")))

                    # Turn 2+ (invocationNum == 0 with a new user prompt; skip duplicate of SessionStart prompt)
                    if ag_prompt:
                        p_hash = hash_prompt_text(ag_prompt)
                        if p_hash == sstate.get("pending_prompt_hash"):
                            sstate["pending_prompt_hash"] = None
                            write_session_state(ws, conv_id, sstate)
                            return _emit_context("PreInvocation", pending_notice) if pending_notice else (output_fn("{}") or 0)
                        if p_hash != sstate.get("last_prompt_hash"):
                            sstate["last_prompt_hash"] = p_hash
                            sstate["pending_prompt_hash"] = None
                            write_session_state(ws, conv_id, sstate)
                            res = run_user_prompt(
                                ws,
                                prompt=ag_prompt,
                                budget=min(args.budget, 240),
                                stdin_payload=stdin_payload,
                                char_ceiling=char_ceiling,
                            )
                            return _emit_context("UserPromptSubmit", _prepend_notice(str(res.get("context_block") or "")))
                    if pending_notice:
                        return _emit_context("PreInvocation", pending_notice)
                    output_fn("{}")
                    return 0

                if ag_prompt and is_optout_prompt(ag_prompt):
                    sstate = read_session_state(ws, "default")
                    sstate["started_at"] = time.time()
                    sstate["optout"] = True
                    sstate["dirty_since"] = None
                    sstate["last_prompt_hash"] = hash_prompt_text(ag_prompt)
                    sstate["antigravity_checkpoints"] = cp_count
                    sstate["antigravity_checkpoint_step"] = cp_step
                    write_session_state(ws, "default", sstate)
                    output_fn("{}")
                    return 0

                res = run_session_start(
                    ws,
                    query=getattr(args, "query", "") or ag_prompt or "",
                    budget=args.budget,
                    stdin_payload=stdin_payload,
                    char_ceiling=char_ceiling,
                )
                return _emit_context("SessionStart", _prepend_notice(str(res.get("context_block") or "")))

            res = run_session_start(
                ws,
                query=getattr(args, "query", "") or "",
                budget=args.budget,
                stdin_payload=stdin_payload,
                char_ceiling=char_ceiling,
            )
            if harness in json_harnesses:
                return _emit_context("SessionStart", str(res.get("context_block") or ""))
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                output_fn(res["context_block"])
            return 0

        if action == "user-prompt":
            if args.budget < 0:
                if harness != "default":
                    return _fail_open()
                output_fn(f"Error: --budget must be >= 0, got {args.budget}.")
                return 2
            res = run_user_prompt(
                ws,
                prompt=args.prompt or "",
                budget=args.budget,
                stdin_payload=stdin_payload,
                char_ceiling=char_ceiling,
            )
            if harness != "default":
                return _emit_context("UserPromptSubmit", str(res.get("context_block") or ""))
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            elif res["context_block"]:
                output_fn(res["context_block"])
            return 0

        if action == "pre-compact":
            if args.budget < 0:
                if harness != "default":
                    return _fail_open()
                output_fn(f"Error: --budget must be >= 0, got {args.budget}.")
                return 2
            res = run_pre_compact(
                ws,
                budget=args.budget,
                stdin_payload=stdin_payload,
                char_ceiling=char_ceiling,
            )
            if harness != "default":
                return _emit_context("PreCompact", str(res.get("context_block") or ""))
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                output_fn(res["context_block"])
            return 0

        if action == "stop":
            res = run_stop(ws, stdin_payload=stdin_payload, harness=harness)
            if harness == "antigravity":
                if res.get("decision") == "block":
                    output_fn(
                        json.dumps({"decision": "continue", "reason": res["gate_reason"]}, ensure_ascii=False)
                    )
                else:
                    output_fn(json.dumps({"decision": "stop"}))
                return 0
            if harness in json_harnesses:
                if res.get("decision") == "block":
                    output_fn(
                        json.dumps({"decision": "block", "reason": res["gate_reason"]}, ensure_ascii=False)
                    )
                else:
                    output_fn("{}")
                return 0
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            elif res.get("notice"):
                output_fn(res["notice"])
            return 0

        if action == "post-tool":
            all_files = [*(args.file or ()), *(getattr(args, "files", None) or ())]
            res = run_post_tool(ws, files=all_files, stdin_payload=stdin_payload, char_ceiling=char_ceiling)
            ctx_text = str(res.get("context_block") or "").strip()
            if harness == "antigravity":
                raw_conv = stdin_payload.get("conversationId")
                if ctx_text and isinstance(raw_conv, str) and raw_conv.strip():
                    queue_antigravity_notice(ws, raw_conv.strip(), ctx_text)
                output_fn("{}")
                return 0
            if harness in ("claude", "codex", "opencode"):
                # Path-scoped rules & continuity hygiene warnings ride on PostToolUse additionalContext
                return _emit_context("PostToolUse", ctx_text)
            if harness != "default":
                output_fn("{}")
                return 0
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if action == "session-end":
            request = {
                "summary": args.summary,
                "tag": args.tag,
                "rules": args.rule or [],
                "threads": args.thread or [],
                "facts": args.fact or [],
                "decisions": args.decision or [],
                "files": [*(args.file or ()), *(getattr(args, "files", None) or ())],
                "session_id": args.session_id,
                "stdin_payload": stdin_payload,
                "harness": harness,
            }
            with vault_lock(ws.workspace_dir):
                res = run_session_end(ws, **request)
            if harness != "default":
                output_fn("{}")
                return 0
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            elif res.get("skipped"):
                output_fn(f"[session-end] skipped ({res.get('reason', 'noop')})")
            else:
                output_fn(
                    f"[session-end] project={res['project']} | session={res['session_id']} | "
                    f"rules={len(res['rules_stored'])} | facts={len(res['facts_stored'])} | "
                    f"threads={len(res['threads_updated'])} | receipt={res['receipt']['receipt_id']}"
                )
            return 0
    except VaultLockTimeout as exc:
        if action == "session-end":
            try:
                saved = _save_pending_hook_request(ws.workspace_dir, request)
                print(f"{exc} Pending session-end request saved to {saved}. "
                      "Review and retry it manually. There is no automatic replay.", file=sys.stderr)
            except OSError as save_error:
                print(f"{exc} Could not save the pending session-end request: {save_error}", file=sys.stderr)
            if harness == "default":
                return 1
        else:
            print(str(exc), file=sys.stderr)
        return _fail_open()
    except Exception:
        if harness != "default":
            return _fail_open()
        raise
    return 1


def _cmd_hooks(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.hooks import (
        detect_installed_hooks,
        detect_workspace_agents,
        install_agent_hooks,
        uninstall_agent_hooks,
    )

    base_dir = _resolve_dir(args)
    if args.hooks_action == "install":
        if getattr(args, "global_bridge", False):
            from exomind.bridge import BRIDGE_HARNESSES, install_bridge

            roots = list(getattr(args, "project_root", None) or ())
            if not roots:
                output_fn("Error: --global requires at least one --project-root <dir>.")
                return 2
            agent_arg = args.agent
            if agent_arg in ("all", "auto"):
                agents_list = list(BRIDGE_HARNESSES)
            elif agent_arg in BRIDGE_HARNESSES:
                agents_list = [agent_arg]
            else:
                output_fn(f"Error: global bridge supports {', '.join(BRIDGE_HARNESSES)} or all (got {agent_arg}).")
                return 2
            res = install_bridge(
                base_dir,
                roots,
                agents=agents_list,
                project_slug=args.project,
            )
            if args.json:
                output_fn(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                output_fn(f"Installed ExoMind global bridge for {len(res['installed'])} harness(es):")
                for item in res["installed"]:
                    output_fn(f"  - [{item['harness']}] {item['hook_file']} ({item['status']})")
            return 0
        res = install_agent_hooks(
            base_dir,
            agent=args.agent,
            project_slug=args.project,
            auto=bool(args.auto),
            mcp=bool(args.mcp),
        )
        if args.json:
            output_fn(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            if not res["installed"]:
                output_fn(
                    "No coding agents auto-detected in this directory. "
                    "Pass `--agent claude|codex|cursor|opencode|hermes|antigravity|all` or `--mcp`."
                )
            else:
                output_fn(
                    f"Installed ExoMind hooks for `{res['agent']}` ({len(res['installed'])} file(s)):"
                )
                for item in res["installed"]:
                    output_fn(f"  - [{item['agent']}] {item['file']} ({item['status']})")
        return 0

    if args.hooks_action == "uninstall":
        agents = args.agent or ["all"]
        all_removed: list[dict[str, str]] = []
        for idx, ag in enumerate(agents):
            res = uninstall_agent_hooks(
                base_dir,
                agent=ag,
                remove_mcp=bool(args.mcp) and idx == len(agents) - 1,
            )
            all_removed.extend(res["removed"])
        label = ", ".join(agents)
        payload = {"base_dir": str(base_dir), "agent": agents[0] if len(agents) == 1 else agents, "removed": all_removed}
        if args.json:
            output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            output_fn(f"Uninstalled ExoMind hooks for `{label}` ({len(all_removed)} file(s)):")
            for item in all_removed:
                output_fn(f"  - [{item['agent']}] {item['file']} ({item['status']})")
        return 0

    if args.hooks_action == "detect":
        detected = detect_workspace_agents(base_dir)
        installed = detect_installed_hooks(base_dir)
        payload = {"base_dir": str(base_dir), "detected_agents": detected, "installed_hooks": installed}
        if args.json:
            output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            output_fn(f"Detected agents: {', '.join(detected) if detected else 'none'}")
            active_hooks = [k for k, v in installed.items() if v]
            output_fn(f"Installed hooks: {', '.join(active_hooks) if active_hooks else 'none'}")
        return 0
    return 1


def _cmd_receipt(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.continuity import record_receipt
    from exomind.hooks import mark_session_receipt_recorded
    from exomind.onboarding import load_active_workspace

    if not args.summary or not args.summary.strip():
        output_fn("Error: receipt requires a non-empty --summary.")
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    from exomind.continuity import upsert_thread
    from exomind.hooks import resolve_current_session_id

    all_files = [*(args.files or ()), *(getattr(args, "file", None) or ())]
    # N1: bind to the live agent session when --session-id is omitted
    sid = args.session_id or resolve_current_session_id(ws)
    rec = record_receipt(
        ws,
        summary=args.summary,
        files=all_files,
        decisions=args.decision or (),
        session_id=sid,
    )
    mark_session_receipt_recorded(ws, sid)
    if sid:
        # S1: a receipt for a known session also refreshes that session's Last-Session card, so the next
        # session never reads a stale handoff (the passive SessionEnd skips already-receipted sessions)
        from exomind.continuity import upsert_last_session_card
        from exomind.hooks import _apply_decisions_to_threads

        try:
            upsert_last_session_card(
                ws,
                summary=args.summary,
                session_id=sid,
                decisions=list(args.decision or ()),
                refs=list(all_files),
            )
        except Exception:
            pass
        if args.decision and not getattr(args, "thread", None):
            _apply_decisions_to_threads(ws, list(args.decision))
    # N4: `--thread "<Topic>: <state>"` keeps Threads.md in step with the receipt
    for raw in getattr(args, "thread", None) or []:
        if ":" in raw:
            t_title, t_body = raw.split(":", 1)
        else:
            t_title, t_body = raw, args.summary
        if t_title.strip():
            upsert_thread(ws, t_title.strip(), t_body.strip() or args.summary, status="open")
    if args.json:
        output_fn(json.dumps(rec, ensure_ascii=False, indent=2))
    else:
        output_fn(f"[receipt] {rec['receipt_id']} -> {rec['receipt_path']}")
    return 0


def _cmd_bridge(
    args: argparse.Namespace,
    output_fn: Callable[[str], None] = print,
    *,
    stdin_text: str | None = None,
) -> int:
    from exomind.bridge import (
        BRIDGE_HARNESSES,
        inspect_global_bridge,
        install_bridge,
        print_bridge_config,
        run_bridge_event,
        uninstall_bridge,
    )

    action = args.bridge_action
    if action == "run":
        raw_stdin = _read_piped_stdin(stdin_text)
        out = run_bridge_event(
            vault=args.vault,
            harness=args.harness,
            project_roots=args.project_root or (),
            raw_stdin=raw_stdin,
            project_slug=args.project,
            context_chars=args.context_chars,
            native_event=args.native_event,
        )
        output_fn(out)
        return 0

    if action == "install":
        vault_dir = Path(args.vault).expanduser().resolve() if args.vault else _resolve_dir(args)
        agents = list(BRIDGE_HARNESSES) if args.agent == "all" else [args.agent]
        res = install_bridge(
            vault_dir,
            args.project_root or (),
            agents=agents,
            project_slug=args.project,
            context_chars=args.context_chars,
        )
        if args.json:
            output_fn(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            output_fn(f"Installed ExoMind global bridge ({len(res['installed'])} target(s)) for vault {res['vault']}:")
            for item in res["installed"]:
                output_fn(f"  - [{item['harness']}] {item['hook_file']} ({item['status']})")
        return 0

    if action == "uninstall":
        agents = list(BRIDGE_HARNESSES) if args.agent == "all" else [args.agent]
        res = uninstall_bridge(agents=agents)
        if args.json:
            output_fn(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            output_fn("Uninstalled ExoMind global bridge:")
            for item in res["removed"]:
                output_fn(f"  - [{item['harness']}] {item['hook_file']} (removed={item['removed_count']})")
        return 0

    if action == "status":
        vault_dir = Path(args.vault).expanduser().resolve() if args.vault else _resolve_dir(args)
        res = inspect_global_bridge(vault=vault_dir)
        if args.json:
            output_fn(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            output_fn(f"ExoMind Global Bridge: {res['status'].upper()}")
            for h, info in res["harnesses"].items():
                st = "installed" if info.get("installed") else "absent"
                output_fn(f"  - [{h}] {st}: {info.get('hook_file')}")
            for iss in res.get("issues", []):
                output_fn(f"  [WARN] {iss}")
        return 0

    if action == "print-config":
        vault_dir = Path(args.vault).expanduser().resolve() if args.vault else _resolve_dir(args)
        res = print_bridge_config(
            vault_dir,
            args.harness,
            args.project_root or (),
            project_slug=args.project,
            context_chars=args.context_chars,
        )
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


def _cmd_sync(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.doctor import sync_workspace
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project, connect_db=False)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    res = sync_workspace(ws)
    try:
        from exomind.onboarding import prune_embedding_cache

        res["embed_cache"] = prune_embedding_cache(ws)
    except Exception:
        pass
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"[sync] project={res['project']} | cards_added={res.get('cards_added_from_md', 0)} | "
            f"cards_updated={res.get('cards_updated_from_md', 0)} | rules_added={res['rules_added_to_db']} | "
            f"rules_deactivated={res['rules_deactivated_in_db']} | fts_rebuilt={res['fts_rows_rebuilt']}"
        )
        for act in res["actions"]:
            output_fn(f"  - {act}")
    return 0


def _cmd_doctor(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.doctor import run_doctor
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project, connect_db=False)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    rep = run_doctor(ws, ws.project_root, fix=bool(getattr(args, "fix", False)))
    if args.json:
        output_fn(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        c = rep["checks"]
        active_hooks = [k for k, v in c["hooks"].items() if v]
        hooks_str = ", ".join(active_hooks) if active_hooks else "none"
        ver_info = c.get("version", {})
        probes = c.get("executability", [])
        probes_ok = sum(1 for p in probes if p.get("ok"))
        probes_str = f"{probes_ok}/{len(probes)} OK" if probes else "none"
        hyg = c["hygiene"]
        jev_info = c.get("jev", {"state": "disabled"})
        output_fn(
            f"ExoMind Doctor [{rep['project']}]: {rep['status'].upper()}\n"
            f"  Files: {'OK' if c['files_ok'] else 'MISSING'} | SQLite: {c['sqlite_integrity']} ({c['total_cards']} cards)\n"
            f"  Rules Parity: {'OK' if c['rules_parity_ok'] else 'DRIFT'} (md={c['rules_md_count']}, db={c['rules_db_count']}, tokens={hyg.get('rules_tokens', 0)}/{'unlimited' if hyg.get('rules_budget_cap') is None else hyg.get('rules_budget_cap')}, full={hyg.get('rules_shown_in_full', 0)}/{hyg.get('rules_total', 0)})\n"
            f"  Schema/Version: v{ver_info.get('workspace_schema_version', '?')}/v{ver_info.get('current_schema_version', '?')} (pkg={ver_info.get('package_version', __version__)})\n"
            f"  Hooks: {hooks_str} | Live Probes: {probes_str}\n"
            f"  Obsidian: {'enabled' if c['obsidian']['enabled'] else 'disabled'} ({'OK' if c['obsidian']['ok'] else 'MISSING'}) | Jev: {jev_info.get('state', 'disabled')}\n"
            f"  Hygiene: Last-Session cards={hyg['last_session_cards']} ({hyg['last_session_chars']} chars) | Open Threads={hyg.get('open_threads_count', 0)}"
        )
        for err in rep.get("errors", []):
            output_fn(f"  [FAIL] {err}")
        for w in rep["warnings"]:
            output_fn(f"  [WARN] {w}")
        for rec in rep["recommendations"]:
            output_fn(f"  [TIP] {rec}")
    return 1 if rep["status"] == "fail" else 0


def _cmd_compact(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.continuity import compact_workspace
    from exomind.onboarding import load_active_workspace

    if args.keep < 1:
        output_fn(f"Error: --keep must be >= 1, got {args.keep}.")
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    closed_days = getattr(args, "closed_days", None)
    if closed_days is not None and closed_days < 0:
        output_fn(f"Error: --closed-days must be >= 0, got {closed_days}.")
        return 2
    res = compact_workspace(
        ws,
        keep=args.keep,
        dry_run=bool(args.dry_run),
        closed_older_than_days=closed_days,
        archive_expired=bool(getattr(args, "expired", False)),
    )
    if not args.dry_run:
        try:
            from exomind.onboarding import prune_embedding_cache

            res["embed_cache"] = prune_embedding_cache(ws)
        except Exception:
            pass
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        prefix = "[dry-run] " if res["dry_run"] else ""
        msg = (
            f"{prefix}Compacted Last-Session.md: archived={res['archived_count']}, kept={res['kept_count']}"
            + (f" -> {res['archive_path']}" if res["archive_path"] else "")
        )
        if res.get("archived_closed_threads", 0) > 0:
            msg += (
                f"; archived_closed_threads={res['archived_closed_threads']} -> "
                f"{res['threads_archive_path']}"
            )
        if res.get("archived_expired_cards"):
            msg += f"; archived_expired_cards={len(res['archived_expired_cards'])}"
        output_fn(msg)
    return 0


def _cmd_audit(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.audit import run_audit
    from exomind.onboarding import load_active_workspace

    if args.stale_days < 0:
        output_fn(f"Error: --stale-days must be >= 0, got {args.stale_days}.")
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project, connect_db=False)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 2
    rep = run_audit(ws, stale_days=args.stale_days, no_git=bool(args.no_git))
    if args.json:
        output_fn(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        sm = rep["summary"]
        sc = rep["scanned"]
        if rep["status"] == "clean" and sm["total_findings"] == 0:
            git_str = "ok" if sc["git_available"] else "skipped"
            output_fn(
                f"ExoMind Audit [{rep['project']}]: CLEAN (0 findings; "
                f"checked {sc['last_session_cards']} session cards, {sc['receipts']} receipts, "
                f"{sc['open_threads']} open threads, git={git_str})"
            )
        else:
            output_fn(
                f"ExoMind Audit [{rep['project']}]: {sm['total_findings']} finding(s) "
                f"({sm['errors']} error, {sm['warnings']} warning, {sm['info']} info)"
            )
            sev_tag = {"error": "ERROR", "warning": "WARN", "info": "INFO"}
            for f in rep["findings"]:
                rec = f" -> {f['recommendation']}" if f.get("recommendation") else ""
                output_fn(f"  [{sev_tag.get(f['severity'], 'INFO')}] {f['code']} ({f['source']}): {f['message']}{rec}")
    return 1 if (rep["summary"]["errors"] > 0 or rep["summary"]["warnings"] > 0) else 0


def _cmd_threads(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.continuity import parse_threads
    from exomind.onboarding import load_active_workspace

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project, connect_db=False)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    text = ws.threads_path.read_text(encoding="utf-8", errors="replace") if ws.threads_path.exists() else ""
    items = parse_threads(text)
    if args.all:
        flt = "all"
    elif args.closed:
        flt = "closed"
        items = [t for t in items if t.section == "closed"]
    else:
        flt = "open"
        items = [t for t in items if t.section == "open"]

    payload = {
        "project": ws.dialogue_id,
        "filter": flt,
        "count": len(items),
        "threads": [t.to_dict() for t in items],
    }
    if args.json:
        output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        if not items:
            output_fn(f"No {flt} threads found.")
            return 0
        output_fn(f"ExoMind Threads [{ws.dialogue_id}] ({flt}, {len(items)}):")
        for t in items:
            age_str = f"{t.age_days}d ago" if t.age_days is not None else "undated"
            owner_str = f" | owner={t.owner}" if t.owner else ""
            output_fn(f"  - [{t.section}] {t.title} (updated={t.updated or 'none'}, {age_str}{owner_str})")
            if t.state:
                output_fn(f"      State: {t.state}")
            if t.next_step:
                output_fn(f"      Next: {t.next_step}")
            if t.resolution:
                output_fn(f"      Resolution: {t.resolution}")
    return 0


def _cmd_thread(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.continuity import close_thread
    from exomind.onboarding import load_active_workspace

    if args.thread_action != "close":
        return 2
    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project, connect_db=False)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    stale_days = getattr(args, "stale_days", None)
    match = getattr(args, "match", None)
    if stale_days is not None or match:
        if args.title:
            output_fn("Error: pass either a thread title or --stale-days/--match, not both.")
            return 2
        from exomind.continuity import close_threads_bulk

        bulk = close_threads_bulk(
            ws, stale_days=stale_days, match=match, note=args.note or "", dry_run=bool(getattr(args, "dry_run", False))
        )
        if args.json:
            output_fn(json.dumps(bulk, ensure_ascii=False, indent=2))
            return 0
        verb = "would close" if bulk["dry_run"] else "closed"
        output_fn(f"[thread close] {verb} {bulk['matched_count']} open thread(s)")
        for item in bulk["matched"]:
            age = f"{item['age_days']}d" if item["age_days"] is not None else "undated"
            output_fn(f"  - {item['title']} (updated={item['updated'] or 'none'}, {age})")
        if bulk["dry_run"] and bulk["matched_count"]:
            output_fn("  Re-run without --dry-run to apply.")
        return 0
    if not args.title:
        output_fn("Error: provide a thread title, or --stale-days N / --match <glob>.")
        return 2
    res = close_thread(ws, args.title, note=args.note or "")
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        if res["action"] == "already_closed":
            suffix = " (updated resolution note)" if res.get("resolution_updated") else ""
            output_fn(f"[thread] '{res['title']}' is already closed{suffix}.")
        else:
            note_part = f" | resolution: {res['resolution']}" if res.get("resolution") else ""
            output_fn(f"[thread closed] '{res['title']}' -> ## Closed Threads (updated={res['updated']}{note_part})")
    return 0


def _cmd_update(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    from exomind.onboarding import find_exomind_root
    from exomind.updater import run_update

    base_dir = _resolve_dir(args)
    resolved_root = find_exomind_root(base_dir) or base_dir
    try:
        res = run_update(
            resolved_root,
            project_slug=args.project,
            check_only=bool(args.check),
            yes=bool(args.yes),
            no_migrate=bool(args.no_migrate),
            dismiss=args.dismiss,
            migrate_only=bool(getattr(args, "migrate_only", False)),
            input_fn=input_fn,
        )
    except Exception as exc:
        if args.json:
            output_fn(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            output_fn(f"Error: {exc}")
        return 1

    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        st = res.get("status", "unknown")
        if st == "dismissed" and args.dismiss:
            output_fn(f"[update] Dismissed update notice for version {res['dismissed_version']}.")
        elif st == "migrated":
            mig = res.get("migration") or {}
            output_fn(
                f"[update] Migrated workspace schema v{mig.get('from_schema_version')} -> "
                f"v{mig.get('to_schema_version')} (backup={mig.get('backup_id')})"
            )
        else:
            latest = res.get("latest_version") or "unknown"
            output_fn(
                f"ExoMind Update: status={st} | current={res.get('current_version')} | latest={latest} | "
                f"schema=v{res.get('workspace_schema_version')}/v{res.get('current_schema_version')}"
            )
            for note in res.get("notes", []):
                output_fn(f"  - {note}")
            if res.get("migration"):
                mig = res["migration"]
                output_fn(f"  - Migrated schema (backup={mig.get('backup_id')})")
            if res.get("error"):
                output_fn(f"  [error] {res['error']}")

    if args.check or args.dismiss:
        return 0
    return 1 if res.get("status") == "failed" else 0


def _cmd_rollback(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import find_exomind_root
    from exomind.updater import list_backups, run_rollback

    base_dir = _resolve_dir(args)
    resolved_root = find_exomind_root(base_dir) or base_dir

    if args.list:
        snaps = list_backups(resolved_root)
        if args.json:
            output_fn(json.dumps({"backups": snaps, "count": len(snaps)}, ensure_ascii=False, indent=2))
        else:
            if not snaps:
                output_fn("No backup snapshots found in `.exomind/backups/`.")
            else:
                output_fn(f"ExoMind Backups ({len(snaps)}):")
                for b in snaps:
                    output_fn(
                        f"  - {b['backup_id']} | {b['created_at_utc']} | "
                        f"v{b['from_package_version']} (s{b['from_schema_version']}) -> "
                        f"v{b['to_package_version']} (s{b['to_schema_version']}) | {b['file_count']} file(s)"
                    )
        return 0

    try:
        res = run_rollback(resolved_root, backup_id=args.to)
    except Exception as exc:
        if args.json:
            output_fn(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            output_fn(f"Error: {exc}")
        return 1

    if args.json:
        output_fn(json.dumps({"status": "restored", **res}, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"[rollback] Restored {res['restored_count']} managed file(s) from snapshot {res['backup_id']} "
            "(user memory files untouched)."
        )
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from exomind.mcp_server import ExoMindMCPServer

    server = ExoMindMCPServer(base_dir=_resolve_dir(args), project_slug=args.project)
    return server.serve_stdio()


def _cmd_export(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace
    from exomind.portable import export_context_bundle

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    res = export_context_bundle(
        ws,
        budget=args.budget,
        fmt=args.format,
        redact=not bool(args.no_redact),
        query=args.query or "",
        out_path=args.out,
    )
    if args.out is not None:
        if args.json:
            meta = {k: v for k, v in res.items() if k != "content"}
            output_fn(json.dumps(meta, ensure_ascii=False, indent=2))
        else:
            output_fn(
                f"[export] Wrote {res['format']} context bundle to {res['out_path']} "
                f"(tokens={res['tokens_used']}/{res['budget_total']}, redactions={res['redactions_count']})"
            )
    else:
        if args.json and args.format == "md":
            output_fn(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            output_fn(res["content"].rstrip("\n"))
    return 0


def _cmd_ingest(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.onboarding import load_active_workspace
    from exomind.portable import ingest_inbox

    ws = load_active_workspace(_resolve_dir(args), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    try:
        res = ingest_inbox(ws, args.inbox_file, clear=bool(args.clear))
    except FileNotFoundError as exc:
        output_fn(f"Error: {exc}")
        return 1
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"[ingest] {res['inbox_path']}: ingested={res['ingested_count']} "
            f"(rules={res['rules_added']}, threads={res['threads_updated']}, memories={res['memories_added']}), "
            f"skipped_duplicates={res['skipped_duplicates']}, cleared={res['cleared']}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    import os
    import secrets

    from exomind.server_http import serve_http

    if args.generate_token:
        resolved_token = secrets.token_urlsafe(32)
        output_fn(f"[exomind serve] Generated bearer token (save it now): {resolved_token}")
    elif args.token and args.token.strip():
        resolved_token = args.token.strip()
    else:
        resolved_token = os.environ.get("EXOMIND_HTTP_TOKEN", "").strip()

    return serve_http(
        base_dir=_resolve_dir(args),
        project_slug=args.project,
        host=args.host,
        port=args.port,
        token=resolved_token,
        public_url=args.public_url,
        read_only=bool(args.read_only),
        cors_origins=args.cors_origin or (),
        rate_limit_rpm=args.rate_limit,
        output_fn=output_fn,
    )


def _cmd_prompt(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    from exomind.prompts import build_setup_prompt

    res = build_setup_prompt(
        agent=args.agent,
        lang=args.lang,
        public_url=args.public_url,
        project_slug=args.project,
    )
    if args.json:
        output_fn(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        output_fn(res["prompt"])
    return 0


def _cmd_demo(arm: str, budget: int, lang: str, output_fn: Callable[[str], None] = print) -> int:
    from exomind.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn
    from exomind.pipeline import create_offline_pipeline

    if lang == "tr":
        turns = [
            DialogueTurn("t0", "demo_tr", 1, 0, "user", "Fıstık alerjim var, asla fıstık önerme.", 0.0, "tr"),
            DialogueTurn("t1", "demo_tr", 1, 1, "user", "Bugün hava Eskişehir'de çok güzeldi.", 1.0, "tr"),
            DialogueTurn("t2", "demo_tr", 2, 2, "user", "Python ve PostgreSQL ile backend geliştiriyorum.", 24.0, "tr"),
        ]
        queries = [
            CausalQuery("q0", "demo_tr", "Bana sağlıklı bir atıştırmalık öner.", 48.0, 3, "tr", ("t0",)),
        ]
        sample = DialogueBenchmarkSample("demo_tr", "tr_rules", "test", "tr", turns, queries)
    else:
        turns = [
            DialogueTurn("t0", "demo_en", 1, 0, "user", "Never use MySQL; always use PostgreSQL.", 0.0, "en"),
            DialogueTurn("t1", "demo_en", 1, 1, "user", "The weather was sunny this morning.", 1.0, "en"),
            DialogueTurn("t2", "demo_en", 2, 2, "user", "We are designing the analytics database schema.", 24.0, "en"),
        ]
        queries = [
            CausalQuery("q0", "demo_en", "Which database should we configure for analytics?", 48.0, 3, "en", ("t0", "t2")),
        ]
        sample = DialogueBenchmarkSample("demo_en", "msc", "test", "en", turns, queries)

    pipeline = create_offline_pipeline(dim=64, use_nlp_models=False)
    try:
        results = pipeline.run_dialogue(sample, arm_id=arm, budget_total=budget)  # type: ignore[arg-type]
        out = []
        for r in results:
            d = r.decision
            out.append(
                {
                    "query_id": r.query_id,
                    "arm_id": d.arm_id,
                    "budget_total": d.budget_total,
                    "budget_rule_used": d.budget_rule_used,
                    "budget_dyn_used": d.budget_dyn_used,
                    "raw_history_tokens": d.raw_history_tokens,
                    "pinned_rules": [c.text for c in d.pinned_rules],
                    "selected_cards": [c.text for c in d.selected_cards],
                    "top_breakdowns": [
                        {
                            "card_id": b.card_id,
                            "score": round(b.score, 4),
                            "eta_sem": round(b.eta_sem, 4),
                            "eta_temp": round(b.eta_temp, 4),
                            "eta_graph": round(b.eta_graph, 4),
                            "zero_seed": b.zero_seed_fallback,
                        }
                        for b in d.ranked_breakdowns[:3]
                    ],
                }
            )
        output_fn(json.dumps(out, ensure_ascii=False, indent=2))
    finally:
        pipeline.close()
    return 0


def _cmd_info(output_fn: Callable[[str], None] = print) -> int:
    optional_pkgs = {
        "faiss": importlib.util.find_spec("faiss") is not None,
        "sentence_transformers": importlib.util.find_spec("sentence_transformers") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "networkx": importlib.util.find_spec("networkx") is not None,
        "scipy": importlib.util.find_spec("scipy") is not None,
    }
    payload = {
        "package": "exomind",
        "version": __version__,
        "python": sys.version.split()[0],
        "optional_backends": optional_pkgs,
    }
    output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser(parser_class: type[argparse.ArgumentParser] = argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = parser_class(
        prog="exomind",
        description="ExoMind — Local-first memory for coding agents.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"exomind {__version__}",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help="Base directory for `.exomind/` workspace (default: cwd, searches parent dirs).",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    # init
    init_p = sub.add_parser("init", help="Initialize a new project-scoped `.exomind/` memory workspace.")
    _add_common_dir_arg(init_p)
    init_p.add_argument("--non-interactive", action="store_true", help="Skip interactive prompts.")
    init_p.add_argument("--force", action="store_true", help="Overwrite an existing workspace for this project.")
    init_p.add_argument("--lang", choices=["en", "tr"], default="en")
    init_p.add_argument("--user", "--name", dest="user", default="")
    init_p.add_argument("--context", default="")
    init_p.add_argument("--agent", default="ExoMind")
    init_p.add_argument("--role", default="")
    init_p.add_argument("--tone", default="")
    init_p.add_argument("--project", default="")
    init_p.add_argument("--goal", default="", help="Goals separated by ';'.")
    init_p.add_argument("--rules", default="", help="Initial invariant rules (omega=5.0) separated by ';'.")
    init_p.add_argument(
        "--rule",
        action="append",
        default=[],
        dest="rule_items",
        help="One initial rule, kept verbatim (repeatable; use this when a rule itself contains ';').",
    )
    obs_grp = init_p.add_mutually_exclusive_group()
    obs_grp.add_argument("--obsidian", action="store_true", default=False, help="Enable optional Obsidian Vault config.")
    obs_grp.add_argument("--no-obsidian", action="store_false", dest="obsidian", help="Disable Obsidian Vault config (default).")
    init_p.add_argument(
        "--import-existing",
        action="store_true",
        default=False,
        help="Automatically scan and import rules/context from existing CLAUDE.md, AGENTS.md, .cursorrules, etc.",
    )
    init_p.add_argument("--json", action="store_true")

    # import
    imp_p = sub.add_parser(
        "import",
        help="Auto-import rules and context from existing CLAUDE.md, AGENTS.md, .cursorrules, and rule files.",
    )
    _add_common_dir_arg(imp_p)
    imp_p.add_argument("--project", default=None)
    imp_p.add_argument(
        "--files",
        nargs="+",
        default=None,
        metavar="PATH",
        help="Explicit instruction file path(s) to scan instead of auto-discovery.",
    )
    imp_p.add_argument("--dry-run", action="store_true", help="Preview extracted rules, cards, and token savings without writing.")
    imp_p.add_argument("--json", action="store_true")

    # status
    st_p = sub.add_parser("status", help="Show active ExoMind workspace status.")
    _add_common_dir_arg(st_p)
    st_p.add_argument("--project", default=None)
    st_p.add_argument("--json", action="store_true")

    # remember
    rem_p = sub.add_parser("remember", help="Classify and store a memory entry or invariant rule.")
    rem_p.add_argument("text", help="Memory text to store.")
    _add_common_dir_arg(rem_p)
    rem_p.add_argument("--project", default=None)
    rem_p.add_argument("--speaker", default="user")
    rem_p.add_argument("--rule", action="store_true", help="Force storage as MemoryTier.RULE (omega=5.0).")
    rem_p.add_argument("--semantic", action="store_true", help="Force storage as a SEMANTIC fact (never a rule).")
    rem_p.add_argument("--force", action="store_true", help="Silence the rule-shape lint warning for --rule.")
    rem_p.add_argument("--expires", default=None, metavar="YYYY-MM-DD", help="Hide this memory from recall after the date (UTC end of day).")
    rem_p.add_argument("--ttl", default=None, metavar="DURATION", help="Relative expiry, e.g. 12h, 7d, 2w.")
    rem_p.add_argument("--paths", default=None, metavar="GLOBS", help="Path-scoped rule: comma-separated globs (implies --rule), e.g. 'src/**/*.py,docs/*.md'.")
    rem_p.add_argument("--json", action="store_true")

    # recall
    rec_p = sub.add_parser("recall", help="Recall memory cards with hybrid FTS5 + explainable MCDM breakdown.")
    rec_p.add_argument("query", help="Query string.")
    _add_common_dir_arg(rec_p)
    rec_p.add_argument("--project", default=None)
    rec_p.add_argument("--arm", choices=["arm1", "arm2", "arm3", "arm4", "arm5"], default="arm5")
    rec_p.add_argument("--budget", type=int, default=1000)
    jev_grp = rec_p.add_mutually_exclusive_group()
    jev_grp.add_argument("--jev", dest="jev", action="store_true", default=None, help="Enable optional fail-open Jev screening and reranking.")
    jev_grp.add_argument("--no-jev", dest="jev", action="store_false", help="Disable Jev screening for this recall call.")
    rec_p.add_argument("--show-expired", action="store_true", help="Include memories past their --expires/--ttl.")
    rec_p.add_argument("--json", action="store_true")

    # list
    lst_p = sub.add_parser("list", help="List stored memory cards and rules.")
    _add_common_dir_arg(lst_p)
    lst_p.add_argument("--project", default=None)
    lst_p.add_argument("--tier", choices=["rule", "semantic", "episodic"], default=None)
    lst_p.add_argument("--inactive", action="store_true", help="Include superseded and forgotten cards.")
    lst_p.add_argument("--json", action="store_true")

    # inspect
    ins_p = sub.add_parser("inspect", help="Inspect full metadata and live retention of a card or rule ID.")
    ins_p.add_argument("id", help="card_id or rule_id to inspect.")
    _add_common_dir_arg(ins_p)
    ins_p.add_argument("--project", default=None)
    ins_p.add_argument("--json", action="store_true")

    # supersede
    sup_p = sub.add_parser("supersede", help="Supersede an existing rule or card with a new invariant rule.")
    sup_p.add_argument("id", help="card_id or rule_id to supersede.")
    sup_p.add_argument("new_text", help="Replacement invariant rule text.")
    _add_common_dir_arg(sup_p)
    sup_p.add_argument("--project", default=None)
    sup_p.add_argument("--speaker", default="user")
    sup_p.add_argument("--json", action="store_true")

    # forget
    fgt_p = sub.add_parser("forget", help="Soft-archive a memory card or rule into archive/forgotten.md.")
    fgt_p.add_argument("id", help="card_id or rule_id to archive.")
    _add_common_dir_arg(fgt_p)
    fgt_p.add_argument("--project", default=None)
    fgt_p.add_argument("--reason", default="forgotten")
    fgt_p.add_argument("--json", action="store_true")

    # exomind retier / demote
    rt_p = sub.add_parser("retier", help="Move a card between tiers (rule <-> semantic) keeping Rules.md/SQLite parity.")
    rt_p.add_argument("id", help="card_id or rule_id to retier.")
    rt_p.add_argument("--to", required=True, choices=["semantic", "rule"], help="Target tier.")
    _add_common_dir_arg(rt_p)
    rt_p.add_argument("--project", default=None)
    rt_p.add_argument("--json", action="store_true")

    dm_p = sub.add_parser("demote", help="Alias for `retier <id> --to semantic` (turn a status-like rule into a fact).")
    dm_p.add_argument("id", help="card_id or rule_id to demote.")
    _add_common_dir_arg(dm_p)
    dm_p.add_argument("--project", default=None)
    dm_p.add_argument("--json", action="store_true")

    # exomind rules lint
    rules_p = sub.add_parser("rules", help="Inspect the pinned rule lane.")
    rules_sub = rules_p.add_subparsers(dest="rules_action")
    rl_p = rules_sub.add_parser("lint", help="List rules that look like project status/knowledge, with ready demote commands.")
    _add_common_dir_arg(rl_p)
    rl_p.add_argument("--project", default=None)
    rl_p.add_argument("--json", action="store_true")

    # mcp
    mcp_p = sub.add_parser("mcp", help="Run the native pure-stdlib stdio MCP server for coding agents.")
    _add_common_dir_arg(mcp_p)
    mcp_p.add_argument("--project", default=None)

    # export
    exp_p = sub.add_parser(
        "export",
        help="Export a token-budgeted, secret-redacted portable context bundle (Markdown or JSON).",
    )
    _add_common_dir_arg(exp_p)
    exp_p.add_argument("--project", default=None)
    exp_p.add_argument("--out", default=None, metavar="PATH", help="Atomically write output to PATH instead of stdout.")
    exp_p.add_argument("--budget", type=int, default=12000, help="Token budget (default: 12000).")
    exp_p.add_argument("--format", choices=["md", "json"], default="md", help="Output format: md or json (default: md).")
    exp_p.add_argument("--no-redact", action="store_true", help="Disable automatic secret/token redaction.")
    exp_p.add_argument("--query", default="", help="Optional topic focus for MCDM card selection.")
    exp_p.add_argument("--json", action="store_true", help="Emit structured JSON envelope.")

    # ingest
    ing_p = sub.add_parser(
        "ingest",
        help="Idempotently ingest mobile notes (RULE:, THREAD:, or default memories) from an inbox file.",
    )
    ing_p.add_argument("inbox_file", help="Path to Markdown or plain-text inbox file.")
    _add_common_dir_arg(ing_p)
    ing_p.add_argument("--project", default=None)
    ing_p.add_argument("--clear", action="store_true", help="Truncate inbox_file after successful ingestion.")
    ing_p.add_argument("--json", action="store_true")

    # serve
    srv_p = sub.add_parser(
        "serve",
        help="Run the pure-stdlib Streamable HTTP MCP + OpenAPI 3.1 REST + OAuth 2.1 bridge.",
    )
    _add_common_dir_arg(srv_p)
    srv_p.add_argument("--project", default=None)
    srv_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    srv_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    srv_p.add_argument("--token", default="", help="Owner bearer token (or set EXOMIND_HTTP_TOKEN).")
    srv_p.add_argument("--generate-token", action="store_true", help="Generate a random 32-byte URL-safe owner token on startup.")
    srv_p.add_argument("--public-url", default=None, metavar="URL", help="Public HTTPS base URL (e.g. https://mem.example.com).")
    srv_p.add_argument("--read-only", action="store_true", help="Disable all mutating REST endpoints and MCP tools.")
    srv_p.add_argument("--cors-origin", action="append", default=[], metavar="ORIGIN", help="Allowed CORS origin (repeatable, or '*').")
    srv_p.add_argument("--rate-limit", type=int, default=60, help="Per-IP requests per minute (default: 60; 0 disables).")

    # ui
    ui_p = sub.add_parser("ui", help="Open the local read-mostly web viewer (127.0.0.1 only, per-run token).")
    _add_common_dir_arg(ui_p)
    ui_p.add_argument("--project", default=None)
    ui_p.add_argument("--port", type=int, default=0, help="Bind port on 127.0.0.1 (default: random free port).")
    ui_p.add_argument("--no-open", action="store_true", help="Do not open the browser automatically.")

    # prompt
    prm_p = sub.add_parser(
        "prompt",
        help="Print a copy-paste setup prompt for desktop coding agents or mobile AI apps.",
    )
    prm_p.add_argument(
        "--agent",
        choices=(
            "claude",
            "codex",
            "cursor",
            "opencode",
            "hermes",
            "antigravity",
            "chatgpt-mobile",
            "gemini-mobile",
            "claude-mobile",
        ),
        default="claude",
    )
    prm_p.add_argument("--lang", choices=["en", "tr"], default="en")
    prm_p.add_argument("--public-url", default=None, metavar="URL")
    prm_p.add_argument("--project", default=None)
    prm_p.add_argument("--json", action="store_true")

    # hook (session-start / pre-invocation / user-prompt / post-tool / pre-compact / stop / session-end)
    hook_p = sub.add_parser(
        "hook",
        help="Run automatic agent lifecycle hooks (session-start / user-prompt / post-tool / pre-compact / stop / session-end).",
    )
    hook_sub = hook_p.add_subparsers(dest="hook_action", required=True)

    hs = hook_sub.add_parser("session-start", help="Emit token-budgeted context injection block for an AI agent.")
    _add_common_dir_arg(hs)
    hs.add_argument("--project", default=None)
    hs.add_argument("--budget", type=int, default=1000)
    hs.add_argument("--query", default="")
    hs.add_argument("--format", choices=["default", "antigravity"], default="default")
    hs.add_argument("--harness", choices=_HARNESS_CHOICES, default="default")
    hs.add_argument("--json", action="store_true")

    hpi = hook_sub.add_parser("pre-invocation", help="Unified PreInvocation hook (Antigravity Turn 1 SessionStart / Turn 2+ UserPromptSubmit).")
    _add_common_dir_arg(hpi)
    hpi.add_argument("--project", default=None)
    hpi.add_argument("--budget", type=int, default=1000)
    hpi.add_argument("--query", default="")
    hpi.add_argument("--format", choices=["default", "antigravity"], default="default")
    hpi.add_argument("--harness", choices=_HARNESS_CHOICES, default="antigravity")
    hpi.add_argument("--json", action="store_true")

    hup = hook_sub.add_parser("user-prompt", help="UserPromptSubmit hook: threshold-gated MCDM recall and rule detection.")
    _add_common_dir_arg(hup)
    hup.add_argument("--project", default=None)
    hup.add_argument("--prompt", default="")
    hup.add_argument("--budget", type=int, default=240)
    hup.add_argument("--format", choices=["default", "antigravity"], default="default")
    hup.add_argument("--harness", choices=_HARNESS_CHOICES, default="default")
    hup.add_argument("--json", action="store_true")

    hpt = hook_sub.add_parser("post-tool", help="PostToolUse hook: record edited/written file paths into session-touched.json and session state.")
    _add_common_dir_arg(hpt)
    hpt.add_argument("--project", default=None)
    hpt.add_argument("--file", action="append", default=[])
    hpt.add_argument("--files", nargs="*", default=[])
    hpt.add_argument("--format", choices=["default", "antigravity"], default="default")
    hpt.add_argument("--harness", choices=_HARNESS_CHOICES, default="default")
    hpt.add_argument("--json", action="store_true")

    hpc = hook_sub.add_parser("pre-compact", help="PreCompact hook: emit compact preservation checkpoint before context compaction.")
    _add_common_dir_arg(hpc)
    hpc.add_argument("--project", default=None)
    hpc.add_argument("--budget", type=int, default=600)
    hpc.add_argument("--format", choices=["default", "antigravity"], default="default")
    hpc.add_argument("--harness", choices=_HARNESS_CHOICES, default="default")
    hpc.add_argument("--json", action="store_true")

    hst = hook_sub.add_parser("stop", help="Stop hook: hygiene check + one-shot handoff receipt gate (never writes Last-Session cards).")
    _add_common_dir_arg(hst)
    hst.add_argument("--project", default=None)
    hst.add_argument("--format", choices=["default", "antigravity"], default="default")
    hst.add_argument("--harness", choices=_HARNESS_CHOICES, default="default")
    hst.add_argument("--json", action="store_true")

    he = hook_sub.add_parser(
        "session-end",
        help="Record session summary (from --summary or stdin JSON/transcript), rules, threads, facts, daily log, and receipt.",
    )
    he.add_argument("--summary", default=None, help="Session summary (optional when piped hook JSON/transcript provides one).")
    he.add_argument("--tag", default="session")
    he.add_argument("--rule", action="append", default=[])
    he.add_argument("--thread", action="append", default=[])
    he.add_argument("--fact", action="append", default=[])
    he.add_argument("--decision", action="append", default=[])
    he.add_argument("--file", action="append", default=[])
    he.add_argument("--files", nargs="*", default=[])
    he.add_argument("--session-id", default=None)
    _add_common_dir_arg(he)
    he.add_argument("--project", default=None)
    he.add_argument("--format", choices=["default", "antigravity"], default="default")
    he.add_argument("--harness", choices=_HARNESS_CHOICES, default="default")
    he.add_argument("--json", action="store_true")

    # hooks (install / uninstall / detect)
    hooks_p = sub.add_parser("hooks", help="Manage native AI agent hook and MCP integrations.")
    hooks_sub = hooks_p.add_subparsers(dest="hooks_action", required=True)

    hi = hooks_sub.add_parser("install", help="Idempotently install native hooks (and optional MCP config) for coding agents.")
    hi.add_argument("--agent", choices=_AGENT_CHOICES, default="all")
    hi.add_argument("--auto", action="store_true", help="Auto-detect installed agents in this repo/environment.")
    hi.add_argument("--mcp", action="store_true", help="Also wire native stdio MCP server in .mcp.json / .cursor/mcp.json.")
    hi.add_argument("--global", dest="global_bridge", action="store_true", help="Install the global cross-project lifecycle bridge instead of local repo hooks.")
    hi.add_argument("--project-root", action="append", default=[], metavar="DIR", help="External project root directory for --global bridge (repeatable).")
    _add_common_dir_arg(hi)
    hi.add_argument("--project", default=None)
    hi.add_argument("--json", action="store_true")

    hu = hooks_sub.add_parser("uninstall", help="Cleanly remove ExoMind hook entries without touching user content.")
    hu.add_argument("--agent", action="append", choices=_AGENT_CHOICES, default=None)
    hu.add_argument("--mcp", action="store_true", help="Also remove ExoMind entries from .mcp.json / .cursor/mcp.json.")
    _add_common_dir_arg(hu)
    hu.add_argument("--json", action="store_true")

    hd = hooks_sub.add_parser("detect", help="Detect coding agents and installed ExoMind hooks.")
    _add_common_dir_arg(hd)
    hd.add_argument("--json", action="store_true")

    # bridge (install / uninstall / status / print-config / run)
    br_p = sub.add_parser("bridge", help="Manage the global cross-project lifecycle bridge connecting external repos to your vault.")
    br_sub = br_p.add_subparsers(dest="bridge_action", required=True)
    _bridge_agents = ("claude", "codex", "antigravity", "opencode", "all")

    bri = br_sub.add_parser("install", help="Install global bridge hooks for Claude Code, Codex, Antigravity, and/or OpenCode.")
    bri.add_argument("--agent", choices=_bridge_agents, default="all")
    bri.add_argument("--project-root", action="append", required=True, metavar="DIR", help="External project root to bridge (repeatable).")
    bri.add_argument("--vault", default=None, metavar="DIR", help="Vault directory (default: --dir / cwd).")
    bri.add_argument("--context-chars", type=int, default=1800)
    _add_common_dir_arg(bri)
    bri.add_argument("--project", default=None)
    bri.add_argument("--json", action="store_true")

    bru = br_sub.add_parser("uninstall", help="Remove ExoMind global bridge hooks without touching unrelated global settings.")
    bru.add_argument("--agent", choices=_bridge_agents, default="all")
    bru.add_argument("--json", action="store_true")

    brs = br_sub.add_parser("status", help="Inspect installed global bridge targets (read-only).")
    brs.add_argument("--vault", default=None, metavar="DIR")
    _add_common_dir_arg(brs)
    brs.add_argument("--json", action="store_true")

    brp = br_sub.add_parser("print-config", help="Print global bridge JSON config without modifying files.")
    brp.add_argument("--harness", choices=("claude", "codex", "antigravity", "opencode"), required=True)
    brp.add_argument("--project-root", action="append", required=True, metavar="DIR")
    brp.add_argument("--vault", default=None, metavar="DIR")
    brp.add_argument("--context-chars", type=int, default=1800)
    _add_common_dir_arg(brp)
    brp.add_argument("--project", default=None)

    brr = br_sub.add_parser("run", help="Execute a global bridge lifecycle event (invoked by global hook configs).")
    brr.add_argument("--vault", required=True, metavar="DIR")
    brr.add_argument("--harness", choices=("claude", "codex", "antigravity", "opencode"), required=True)
    brr.add_argument("--project-root", action="append", default=[], metavar="DIR")
    brr.add_argument("--project", default=None)
    brr.add_argument("--context-chars", type=int, default=1800)
    brr.add_argument("--native-event", default=None)

    # receipt
    rcp_p = sub.add_parser("receipt", help="Record a source-linked work receipt.")
    rcp_p.add_argument("--summary", required=True)
    rcp_p.add_argument("--files", nargs="*", default=[])
    rcp_p.add_argument("--file", action="append", default=[])
    rcp_p.add_argument("--decision", action="append", default=[])
    rcp_p.add_argument("--session-id", default=None)
    rcp_p.add_argument(
        "--thread",
        action="append",
        default=[],
        help='Update an open thread: "<Topic>: <current state>" (repeatable).',
    )
    _add_common_dir_arg(rcp_p)
    rcp_p.add_argument("--project", default=None)
    rcp_p.add_argument("--json", action="store_true")

    # sync
    sync_p = sub.add_parser("sync", help="Two-way Markdown <-> SQLite sync and FTS5 index rebuild.")
    _add_common_dir_arg(sync_p)
    sync_p.add_argument("--project", default=None)
    sync_p.add_argument("--json", action="store_true")

    # doctor
    doc_p = sub.add_parser("doctor", help="Audit workspace health, SQLite integrity, rule parity, hooks, and hygiene.")
    _add_common_dir_arg(doc_p)
    doc_p.add_argument("--project", default=None)
    doc_p.add_argument("--fix", action="store_true", help="Auto-repair missing files, corrupt SQLite, and Rules.md <-> SQLite drift.")
    doc_p.add_argument("--json", action="store_true")

    # compact
    cmp_p = sub.add_parser("compact", help="Non-destructively archive older Last-Session.md cards into archive/.")
    _add_common_dir_arg(cmp_p)
    cmp_p.add_argument("--project", default=None)
    cmp_p.add_argument("--keep", type=int, default=5)
    cmp_p.add_argument("--closed-days", type=int, default=None, metavar="N", help="Only archive Closed Threads older than N days.")
    cmp_p.add_argument("--expired", action="store_true", help="Also soft-archive memory cards past their expiry.")
    cmp_p.add_argument("--dry-run", action="store_true")
    cmp_p.add_argument("--json", action="store_true")

    # audit
    aud_p = sub.add_parser("audit", help="Read-only truth audit verifying memory claims against repo reality.")
    _add_common_dir_arg(aud_p)
    aud_p.add_argument("--project", default=None)
    aud_p.add_argument("--stale-days", type=int, default=14, help="Flag open threads older than N days (default: 14).")
    aud_p.add_argument("--no-git", action="store_true", help="Skip git status cross-checks.")
    aud_p.add_argument("--json", action="store_true")

    # threads
    ths_p = sub.add_parser("threads", help="List tracked work threads from Threads.md.")
    _add_common_dir_arg(ths_p)
    ths_p.add_argument("--project", default=None)
    ths_grp = ths_p.add_mutually_exclusive_group()
    ths_grp.add_argument("--all", action="store_true", help="Show both open and closed threads.")
    ths_grp.add_argument("--closed", action="store_true", help="Show closed threads only.")
    ths_p.add_argument("--json", action="store_true")

    # thread (close)
    th_p = sub.add_parser("thread", help="Manage individual threads in Threads.md.")
    th_sub = th_p.add_subparsers(dest="thread_action", required=True)
    th_close = th_sub.add_parser("close", help="Close an open thread and move it to Closed Threads.")
    th_close.add_argument("title", nargs="?", default=None, help="Open thread title (Turkish-aware, case-insensitive).")
    th_close.add_argument("--note", default="", help="Optional resolution note.")
    th_close.add_argument("--stale-days", type=int, default=None, metavar="N", help="Close every open thread not updated for N+ days.")
    th_close.add_argument("--match", default=None, metavar="GLOB", help="Close open threads whose title matches GLOB (e.g. 'LOBİ*').")
    th_close.add_argument("--dry-run", action="store_true", help="With --stale-days/--match: list matches without closing.")
    _add_common_dir_arg(th_close)
    th_close.add_argument("--project", default=None)
    th_close.add_argument("--json", action="store_true")

    # update
    upd_p = sub.add_parser("update", help="Check for ExoMind updates, upgrade package, and safely migrate workspace schema.")
    _add_common_dir_arg(upd_p)
    upd_p.add_argument("--project", default=None)
    upd_p.add_argument("--check", action="store_true", help="Check PyPI and workspace schema drift without modifying files.")
    upd_p.add_argument("--yes", action="store_true", help="Apply package upgrade and migration without interactive prompt.")
    upd_p.add_argument("--no-migrate", action="store_true", help="Skip workspace schema migration and hook re-wiring.")
    upd_p.add_argument("--dismiss", default=None, metavar="VERSION", help="Dismiss passive session-start update notice for VERSION.")
    upd_p.add_argument("--migrate-only", action="store_true", help=argparse.SUPPRESS)
    upd_p.add_argument("--json", action="store_true")

    # rollback
    rb_p = sub.add_parser("rollback", help="List or restore pre-migration managed config snapshots (never touches user memory).")
    _add_common_dir_arg(rb_p)
    rb_p.add_argument("--project", default=None)
    rb_p.add_argument("--list", action="store_true", help="List available backup snapshots newest-first.")
    rb_p.add_argument("--to", default=None, metavar="BACKUP_ID", help="Restore a specific snapshot ID (default: latest).")
    rb_p.add_argument("--json", action="store_true")

    # demo & info
    demo_p = sub.add_parser("demo", help="Run a deterministic offline 5-arm gating demo.")
    demo_p.add_argument("--arm", choices=["arm1", "arm2", "arm3", "arm4", "arm5"], default="arm5")
    demo_p.add_argument("--budget", type=int, default=1000)
    demo_p.add_argument("--lang", choices=["en", "tr"], default="tr")

    sub.add_parser("info", help="Display package version and installed optional backend diagnostics.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    stdin_text: str | None = None,
) -> int:
    _configure_console_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)

    from exomind.locking import HOOK_LOCK_TIMEOUT_S, set_total_wait_budget

    limit_wait = args.command == "bridge" or (args.command == "hook" and getattr(args, "harness", "default") != "default")
    previous_wait_budget = set_total_wait_budget(HOOK_LOCK_TIMEOUT_S) if limit_wait else None
    try:
        if args.command is None:
            from exomind.onboarding import interactive_onboarding, load_active_workspace

            base_dir = _resolve_dir(args)
            ws = load_active_workspace(base_dir)
            if ws is None:
                interactive_onboarding(base_dir, input_fn=input_fn, output_fn=output_fn)
                return 0
            ns = argparse.Namespace(dir=str(base_dir), project=None, json=False)
            return _cmd_status(ns, output_fn=output_fn)

        if args.command == "init":
            return _cmd_init(args, input_fn=input_fn, output_fn=output_fn)
        if args.command == "import":
            return _cmd_import(args, output_fn=output_fn)
        if args.command == "status":
            return _cmd_status(args, output_fn=output_fn)
        if args.command == "remember":
            return _cmd_remember(args, output_fn=output_fn)
        if args.command == "recall":
            return _cmd_recall(args, output_fn=output_fn)
        if args.command == "list":
            return _cmd_list(args, output_fn=output_fn)
        if args.command == "inspect":
            return _cmd_inspect(args, output_fn=output_fn)
        if args.command == "supersede":
            return _cmd_supersede(args, output_fn=output_fn)
        if args.command == "forget":
            return _cmd_forget(args, output_fn=output_fn)
        if args.command in ("retier", "demote"):
            return _cmd_retier(args, output_fn=output_fn)
        if args.command == "rules":
            return _cmd_rules(args, output_fn=output_fn)
        if args.command == "mcp":
            return _cmd_mcp(args)
        if args.command == "export":
            return _cmd_export(args, output_fn=output_fn)
        if args.command == "ingest":
            return _cmd_ingest(args, output_fn=output_fn)
        if args.command == "serve":
            return _cmd_serve(args, output_fn=output_fn)
        if args.command == "ui":
            from exomind.viewer import run_viewer_cli

            return run_viewer_cli(args, output_fn=output_fn)
        if args.command == "prompt":
            return _cmd_prompt(args, output_fn=output_fn)
        if args.command == "hook":
            return _cmd_hook(args, output_fn=output_fn, stdin_text=stdin_text)
        if args.command == "hooks":
            return _cmd_hooks(args, output_fn=output_fn)
        if args.command == "bridge":
            return _cmd_bridge(args, output_fn=output_fn, stdin_text=stdin_text)
        if args.command == "receipt":
            return _cmd_receipt(args, output_fn=output_fn)
        if args.command == "sync":
            return _cmd_sync(args, output_fn=output_fn)
        if args.command == "doctor":
            return _cmd_doctor(args, output_fn=output_fn)
        if args.command == "compact":
            return _cmd_compact(args, output_fn=output_fn)
        if args.command == "audit":
            return _cmd_audit(args, output_fn=output_fn)
        if args.command == "threads":
            return _cmd_threads(args, output_fn=output_fn)
        if args.command == "thread":
            return _cmd_thread(args, output_fn=output_fn)
        if args.command == "update":
            return _cmd_update(args, input_fn=input_fn, output_fn=output_fn)
        if args.command == "rollback":
            return _cmd_rollback(args, output_fn=output_fn)
        if args.command == "demo":
            return _cmd_demo(arm=args.arm, budget=args.budget, lang=args.lang, output_fn=output_fn)
        if args.command == "info":
            return _cmd_info(output_fn=output_fn)
        return 1
    except ValueError as exc:
        output_fn(f"Error: {exc}")
        return 2
    except OSError as exc:
        # full disk, missing permission, unreadable file: say so instead of printing a traceback
        output_fn(f"Error: {exc}")
        return 1
    except sqlite3.DatabaseError as exc:
        from exomind.storage.sqlite_fts import describe_database_error

        output_fn(f"Error: {describe_database_error(exc)}")
        return 2
    finally:
        if limit_wait:
            set_total_wait_budget(previous_wait_budget)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
