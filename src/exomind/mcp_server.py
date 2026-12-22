"""Native pure-stdlib JSON-RPC 2.0 MCP server over stdio and HTTP (`exomind mcp` / `exomind serve`)."""

from __future__ import annotations

import json
import re
import sys
import threading
from pathlib import Path
from typing import Any, TextIO

from exomind import __version__

PROTOCOL_VERSION = "2024-11-05"

MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "exomind_remember",
        "exomind_supersede",
        "exomind_forget",
        "exomind_retier",
        "exomind_thread_close",
        "exomind_session_end",
    }
)

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'`]+")
_POSIX_PATH_RE = re.compile(r"/(?:Users|home|root|var|tmp|etc|opt|mnt)/[^\s\"'`]+")
_PATH_RESULT_KEYS: frozenset[str] = frozenset(
    {
        "workspace_dir",
        "archive_path",
        "daily_log",
        "receipt_path",
        "out_path",
        "path",
    }
)


def _sanitize_remote_text(text: str) -> str:
    """Redact secrets and strip host filesystem absolute paths from strings returned over remote HTTP."""
    from exomind.portable import redact_secrets

    out, _count = redact_secrets(text)
    out = _WIN_PATH_RE.sub("<path>", out)
    out = _POSIX_PATH_RE.sub("<path>", out)
    return out


def _sanitize_remote_payload(obj: Any) -> Any:
    """Recursively redact secrets and host filesystem paths in MCP tool responses when `remote_mode=True`."""
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _PATH_RESULT_KEYS and isinstance(v, str) and v:
                sanitized[k] = Path(v).name or "<path>"
            else:
                sanitized[k] = _sanitize_remote_payload(v)
        return sanitized
    if isinstance(obj, list):
        return [_sanitize_remote_payload(item) for item in obj]
    if isinstance(obj, str):
        return _sanitize_remote_text(obj)
    return obj

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "exomind_recall",
        "description": (
            "Recall ranked project memory cards and pinned invariant rules using hybrid FTS5 + "
            "semantic similarity, wall-clock Ebbinghaus decay, and causal PPR within a strict token budget."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language or code-identifier recall query."},
                "budget": {"type": "integer", "default": 1000, "minimum": 0, "description": "Maximum token budget."},
                "arm": {
                    "type": "string",
                    "enum": ["arm1", "arm2", "arm3", "arm4", "arm5"],
                    "default": "arm5",
                },
                "jev": {
                    "type": "boolean",
                    "description": "Optional override to enable or disable fail-open Jev screening and reranking.",
                },
                "show_expired": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include memories past their expires_at.",
                },
            },
            "required": ["query"],
        },
        "annotations": {
            "title": "Recall Memory",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_remember",
        "description": (
            "Classify and store a new fact, preference, or hard-pinned invariant rule (omega=5.0) "
            "in SQLite + plain Markdown. Replaces a clearly contradicted older memory "
            "(superseded_card_ids) and only reports uncertain ones (possible_conflict_card_ids): check those and call "
            "exomind_supersede if the new decision replaces them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Memory text or invariant rule to store."},
                "rule": {"type": "boolean", "default": False, "description": "Pin explicitly as MemoryTier.RULE (omega=5.0). Use only for short durable behavioural constraints; facts and project status go in as plain memories."},
                "speaker": {"type": "string", "default": "user"},
                "expires_at": {
                    "type": "string",
                    "description": "Optional expiry (YYYY-MM-DD or ISO-8601 UTC); expired memories are hidden from recall.",
                },
                "ttl": {"type": "string", "description": "Optional relative expiry such as 12h, 7d or 2w."},
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Path-scoped rule globs (implies rule=true); injected only when matching files are touched.",
                },
            },
            "required": ["text"],
        },
        "annotations": {
            "title": "Remember Fact or Rule",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_status",
        "description": "Return active ExoMind workspace status, memory counts by tier, and pinned rules.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {
            "title": "Workspace Status",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_list",
        "description": "List stored memory cards in the workspace, optionally filtered by tier or inactive status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tier": {"type": "string", "enum": ["rule", "semantic", "episodic"]},
                "include_inactive": {"type": "boolean", "default": False},
            },
        },
        "annotations": {
            "title": "List Memory Cards",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_supersede",
        "description": (
            "Explicitly replace an existing rule or memory card with a new invariant rule, "
            "keeping Rules.md, profile.yaml, SQLite, and session-start synchronized."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Existing card_id or rule_id to supersede."},
                "new_text": {"type": "string", "description": "New replacement invariant rule text."},
            },
            "required": ["id", "new_text"],
        },
        "annotations": {
            "title": "Supersede Rule or Card",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_forget",
        "description": "Soft-archive a memory card or rule into archive/forgotten.md and remove it from active recall.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Existing card_id or rule_id to archive."},
                "reason": {"type": "string", "default": "forgotten"},
            },
            "required": ["id"],
        },
        "annotations": {
            "title": "Forget (Soft-Archive) Card",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_retier",
        "description": (
            "Move a memory card between tiers (rule <-> semantic). A new card with the same text/source is created "
            "first, then the old card is soft-archived with an audit line (recoverable, nothing is deleted) and "
            "Rules.md <-> SQLite parity is preserved. Promoting to 'rule' applies normal conflict supersession; "
            "any superseded rules are returned in superseded_card_ids. Use it to demote long project-status "
            "'rules' into normal knowledge cards."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Existing card_id or rule_id."},
                "tier": {"type": "string", "enum": ["semantic", "rule"], "default": "semantic"},
            },
            "required": ["id"],
        },
        "annotations": {
            "title": "Retier (Demote/Promote) Card",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_doctor",
        "description": "Audit workspace health, SQLite integrity, Rules.md <-> SQLite parity, hooks, and hygiene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fix": {"type": "boolean", "default": False, "description": "Auto-repair missing files and sync Rules.md <-> SQLite."},
            },
        },
        "annotations": {
            "title": "Workspace Doctor",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_threads",
        "description": "List open, closed, or all tracked work threads from Threads.md with age and next steps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filter": {
                    "type": "string",
                    "enum": ["open", "closed", "all"],
                    "default": "open",
                    "description": "Which threads to list (default: open).",
                },
            },
        },
        "annotations": {
            "title": "List Threads",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_thread_close",
        "description": "Close an open thread in Threads.md (case-insensitive) and move it to Closed Threads with an optional resolution note.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Title of the open thread to close."},
                "note": {"type": "string", "default": "", "description": "Optional resolution note."},
            },
            "required": ["title"],
        },
        "annotations": {
            "title": "Close Thread",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_audit",
        "description": (
            "Run a strictly read-only truth audit verifying file references, stale threads, "
            "Rules.md <-> SQLite (?mode=ro) parity, schema drift, stale hook paths, and optional git status."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "stale_days": {"type": "integer", "default": 14, "minimum": 0},
                "no_git": {"type": "boolean", "default": False},
            },
        },
        "annotations": {
            "title": "Read-Only Truth Audit",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_context",
        "description": (
            "Return a compiled, token-budgeted workspace context bundle (active invariant rules, "
            "core identity, project goals, open threads, latest session handoffs, and top memories) "
            "in a single call — optimized for mobile and remote MCP clients."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "budget": {"type": "integer", "default": 4000, "minimum": 0, "maximum": 32000},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
                "query": {
                    "type": "string",
                    "default": "",
                    "description": "Optional topic focus for MCDM card selection.",
                },
                "redact": {
                    "type": "boolean",
                    "default": True,
                    "description": "Redact detected secrets/tokens before returning.",
                },
            },
        },
        "annotations": {
            "title": "Compiled Context Bundle",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "exomind_session_end",
        "description": (
            "Record an end-of-session handoff card in Last-Session.md, append to the daily log, "
            "persist new rules/facts/threads, and create a source-linked work receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Concrete summary of what changed and why."},
                "tag": {"type": "string", "default": "session"},
                "rules": {"type": "array", "items": {"type": "string"}, "default": []},
                "threads": {"type": "array", "items": {"type": "string"}, "default": []},
                "facts": {"type": "array", "items": {"type": "string"}, "default": []},
                "decisions": {"type": "array", "items": {"type": "string"}, "default": []},
                "files": {"type": "array", "items": {"type": "string"}, "default": []},
                "session_id": {
                    "type": "string",
                    "description": (
                        "Agent session id (e.g. $EXOMIND_SESSION_ID). Optional: when omitted, the single live "
                        "session is used; with parallel sessions nothing is guessed and no other session is "
                        "marked receipted."
                    ),
                },
            },
            "required": ["summary"],
        },
        "annotations": {
            "title": "Record Session End Handoff",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    },
]


def _read_utf8_bytes(reader: TextIO, length: int) -> str:
    """Read ``length`` UTF-8 bytes from a text stream. ``Content-Length`` counts bytes, ``read()`` counts characters."""
    parts: list[str] = []
    left = length
    while left > 0:
        chunk = reader.read(max(1, left // 4))  # a character is at most 4 bytes, so this never reads too far
        if not chunk:
            break
        parts.append(chunk)
        left -= len(chunk.encode("utf-8"))
    return "".join(parts)


class ExoMindMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 server backed by a local `.exomind/` workspace."""

    def __init__(
        self,
        base_dir: Path | str = ".",
        project_slug: str | None = None,
        *,
        remote_mode: bool = False,
        read_only: bool = False,
        default_source: str | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.project_slug = project_slug
        self.remote_mode = bool(remote_mode)
        self.read_only = bool(read_only)
        # E9: cards written through the local stdio MCP are agent-authored; tag them so audits can tell
        self.default_source = default_source or ("remote-http" if remote_mode else "agent-mcp")
        self._lock = threading.RLock()

    def _load_workspace(self, *, connect_db: bool = True) -> Any:
        from exomind.onboarding import load_active_workspace

        ws = load_active_workspace(
            self.base_dir,
            project_slug=self.project_slug,
            search_parents=True,
            connect_db=connect_db,
        )
        if ws is None:
            raise RuntimeError("No ExoMind workspace initialized here. Run `exomind init` first.")
        return ws

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self.read_only and (
                name in MUTATING_TOOLS or (name == "exomind_doctor" and bool(arguments.get("fix", False)))
            ):
                raise PermissionError(f"Tool '{name}' is disabled in read-only mode.")
            if self.remote_mode and name == "exomind_doctor" and bool(arguments.get("fix", False)):
                raise PermissionError("exomind_doctor(fix=True) is disabled in remote mode.")

            res = self._call_tool_unlocked(name, arguments)
            if self.remote_mode:
                return _sanitize_remote_payload(res)
            return res

    def _call_tool_unlocked(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "exomind_status":
            ws = self._load_workspace()
            return ws.status()

        if name == "exomind_recall":
            query = str(arguments.get("query", "")).strip()
            budget = int(arguments.get("budget", 1000))
            arm = str(arguments.get("arm", "arm5"))
            use_jev = arguments.get("jev") if isinstance(arguments.get("jev"), bool) else None
            show_expired = bool(arguments.get("show_expired", False))
            ws = self._load_workspace()
            dec = ws.recall(  # type: ignore[arg-type]
                query, arm_id=arm, budget_total=budget, use_jev=use_jev, show_expired=show_expired
            )
            b_map = {b.card_id: b for b in dec.ranked_breakdowns}
            result: dict[str, Any] = {
                "arm_id": dec.arm_id,
                "budget_total": dec.budget_total,
                "budget_rule_used": dec.budget_rule_used,
                "budget_dyn_used": dec.budget_dyn_used,
                "pinned_rules": [{"card_id": r.card_id, "omega": r.omega, "text": r.text} for r in dec.pinned_rules],
                "selected_cards": [
                    {
                        "card_id": c.card_id,
                        "tier": c.tier.value,
                        "text": c.text,
                        "score": round(b_map[c.card_id].score, 4) if c.card_id in b_map else 0.0,
                        "eta_sem": round(b_map[c.card_id].eta_sem, 4) if c.card_id in b_map else 0.0,
                        "eta_temp": round(b_map[c.card_id].eta_temp, 4) if c.card_id in b_map else 0.0,
                        "eta_graph": round(b_map[c.card_id].eta_graph, 4) if c.card_id in b_map else 0.0,
                    }
                    for c in dec.selected_cards
                ],
                "vault_notes": [
                    {
                        "path": h.path,
                        "title": h.title,
                        "snippet": h.snippet,
                        "score": h.score,
                    }
                    for h in dec.vault_hits
                ],
            }
            if dec.jev_report is not None:
                result["jev"] = dec.jev_report
            return result

        if name == "exomind_remember":
            from exomind.memory_policy import parse_path_globs, resolve_expiry

            text = str(arguments.get("text", ""))
            raw_paths = arguments.get("paths")
            path_globs = parse_path_globs(raw_paths if isinstance(raw_paths, (list, str)) else None)
            force_rule = bool(arguments.get("rule", False)) or bool(path_globs)
            speaker = str(arguments.get("speaker", "user"))
            exp_raw = arguments.get("expires_at")
            ttl_raw = arguments.get("ttl")
            expires_at = resolve_expiry(
                expires=str(exp_raw) if isinstance(exp_raw, str) and exp_raw.strip() else None,
                ttl=str(ttl_raw) if isinstance(ttl_raw, str) and ttl_raw.strip() else None,
            )
            ws = self._load_workspace()
            card = ws.remember(
                text,
                speaker=speaker,
                force_rule=force_rule,
                source=self.default_source,
                expires_at=expires_at,
                paths=path_globs or None,
            )
            warnings = [
                f"rule-shape lint: {r} (consider exomind_retier to semantic)"
                for r in card.metadata.get("rule_shape_warning", [])
            ]
            return {
                "card_id": card.card_id,
                "tier": card.tier.value,
                "omega": card.omega,
                "token_count": card.token_count,
                "entities": list(card.entities),
                "superseded_card_ids": list(card.metadata.get("superseded_card_ids", [])),
                # Weak overlaps are never auto-deactivated; use exomind_supersede if one is really replaced
                "possible_conflict_card_ids": list(card.metadata.get("possible_conflict_card_ids", [])),
                "source": card.metadata.get("source"),
                "importance_reason": card.metadata.get("importance_reason"),
                "expires_at": card.metadata.get("expires_at"),
                "paths": list(card.metadata.get("paths", [])),
                "warnings": warnings,
                "text": card.text,
            }

        if name == "exomind_list":
            tier = arguments.get("tier")
            include_inactive = bool(arguments.get("include_inactive", False))
            ws = self._load_workspace()
            cards = ws.list_cards(tier=tier, include_inactive=include_inactive)
            return {
                "count": len(cards),
                "cards": [
                    {
                        "card_id": c.card_id,
                        "rule_id": c.rule_prop.rule_id if c.rule_prop else None,
                        "tier": c.tier.value,
                        "active": (not c.metadata.get("archived", False))
                        and (c.rule_prop is None or c.rule_prop.active),
                        "omega": c.omega,
                        "text": c.text,
                    }
                    for c in cards
                ],
            }

        if name == "exomind_supersede":
            target_id = str(arguments.get("id", "")).strip()
            new_text = str(arguments.get("new_text", ""))
            ws = self._load_workspace()
            return ws.supersede_card(target_id, new_text)

        if name == "exomind_forget":
            target_id = str(arguments.get("id", "")).strip()
            reason = str(arguments.get("reason", "forgotten"))
            ws = self._load_workspace()
            return ws.forget_card(target_id, reason=reason)

        if name == "exomind_retier":
            target_id = str(arguments.get("id", "")).strip()
            tier = str(arguments.get("tier", "semantic")).strip().lower() or "semantic"
            ws = self._load_workspace()
            return ws.retier_card(target_id, tier)

        if name == "exomind_doctor":
            from exomind.doctor import run_doctor

            fix = bool(arguments.get("fix", False))
            ws = self._load_workspace(connect_db=False)
            return run_doctor(ws, ws.project_root, fix=fix)

        if name == "exomind_threads":
            from exomind.continuity import parse_threads

            flt = str(arguments.get("filter", "open")).strip().lower()
            ws = self._load_workspace(connect_db=False)
            text = ws.threads_path.read_text(encoding="utf-8", errors="replace") if ws.threads_path.exists() else ""
            items = parse_threads(text)
            if flt == "open":
                items = [t for t in items if t.section == "open"]
            elif flt == "closed":
                items = [t for t in items if t.section == "closed"]
            return {
                "project": ws.dialogue_id,
                "filter": flt,
                "count": len(items),
                "threads": [t.to_dict() for t in items],
            }

        if name == "exomind_thread_close":
            from exomind.continuity import close_thread

            title = str(arguments.get("title", "")).strip()
            note = str(arguments.get("note", ""))
            ws = self._load_workspace(connect_db=False)
            return close_thread(ws, title, note=note)

        if name == "exomind_audit":
            from exomind.audit import run_audit

            stale_days = int(arguments.get("stale_days", 14))
            no_git = bool(arguments.get("no_git", False))
            ws = self._load_workspace(connect_db=False)
            return run_audit(ws, stale_days=stale_days, no_git=no_git)

        if name == "exomind_context":
            from exomind.portable import export_context_bundle

            budget = int(arguments.get("budget", 4000))
            fmt = str(arguments.get("format", "md")).strip().lower()
            query = str(arguments.get("query", ""))
            redact = bool(arguments.get("redact", True))
            ws = self._load_workspace()
            return export_context_bundle(
                ws,
                budget=budget,
                fmt=fmt,  # type: ignore[arg-type]
                redact=redact,
                query=query,
                out_path=None,
            )

        if name == "exomind_session_end":
            from exomind.hooks import run_session_end

            summary = str(arguments.get("summary", ""))
            tag = str(arguments.get("tag", "session"))
            rules = [str(x) for x in arguments.get("rules", []) if str(x).strip()]
            threads = [str(x) for x in arguments.get("threads", []) if str(x).strip()]
            facts = [str(x) for x in arguments.get("facts", []) if str(x).strip()]
            decisions = [str(x) for x in arguments.get("decisions", []) if str(x).strip()]
            files = [str(x) for x in arguments.get("files", []) if str(x).strip()]
            session_id = str(arguments["session_id"]).strip() if arguments.get("session_id") else None
            ws = self._load_workspace()
            return run_session_end(
                ws,
                summary=summary,
                tag=tag,
                rules=rules,
                threads=threads,
                facts=facts,
                decisions=decisions,
                files=files,
                session_id=session_id,
                source=self.default_source,
            )

        raise KeyError(f"Unknown tool: {name}")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification and return response dict (or None for notifications)."""
        req_id = message.get("id")
        method = str(message.get("method", ""))
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        # Notifications have no `id` and expect no reply
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto if client_proto.startswith("202") else PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "exomind", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                result_data = self._call_tool(tool_name, arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result_data, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                }
            except KeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:
                from exomind.storage.sqlite_fts import describe_database_error, is_corruption_error

                err_msg = describe_database_error(exc) if is_corruption_error(exc) else str(exc)
                if self.remote_mode:
                    err_msg = _sanitize_remote_text(err_msg)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": err_msg}, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> int:
        """Run the blocking JSON-RPC 2.0 stdio loop until EOF."""
        reader = in_stream if in_stream is not None else sys.stdin
        if in_stream is None and hasattr(reader, "reconfigure"):
            # JSON-RPC is always UTF-8. Windows would decode stdin with the ANSI code page and store broken text.
            try:
                reader.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
        writer = out_stream if out_stream is not None else sys.stdout

        while True:
            line = reader.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue

            # Support optional Content-Length framing as well as newline-delimited JSON-RPC
            use_content_length = False
            if stripped.lower().startswith("content-length:"):
                use_content_length = True
                try:
                    length = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    continue
                while True:
                    hdr = reader.readline()
                    if not hdr or not hdr.strip():
                        break
                payload_text = _read_utf8_bytes(reader, length)
            else:
                payload_text = stripped

            try:
                message = json.loads(payload_text)
            except Exception as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                self._write_response(writer, err, framed=use_content_length)
                continue

            if not isinstance(message, dict):
                continue
            response = self.handle_message(message)
            if response is not None:
                self._write_response(writer, response, framed=use_content_length)
        return 0

    @staticmethod
    def _write_response(writer: TextIO, payload: dict[str, Any], *, framed: bool = False) -> None:
        encoded = json.dumps(payload, ensure_ascii=False)
        if framed:
            byte_len = len(encoded.encode("utf-8"))
            writer.write(f"Content-Length: {byte_len}\r\n\r\n{encoded}")
        else:
            writer.write(encoded + "\n")
        writer.flush()
