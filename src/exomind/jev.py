"""Optional fail-open Jev CLI integration for prompt-injection screening and reranking.

Strict invariants:
- Disabled by default; zero subprocesses spawned unless explicitly enabled.
- Never reads `~/.config/jev/credentials` or `.env`, and never logs API keys.
- Always fail-open on missing CLI, timeout, non-zero exit, or malformed JSON.
- Invariant `M_rule` cards are never passed to Jev and can never be dropped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

from exomind.contracts import MemoryCard

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _find_jev(project_root: Path | None) -> Path | None:
    cwd = Path.cwd().resolve()
    lexical_root = (project_root or cwd).absolute()
    root = lexical_root.resolve()
    extensions = [""]
    if os.name == "nt":
        # npm puts an extensionless shell script next to jev.cmd; Windows cannot start it.
        extensions = list(
            ext for ext in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(os.pathsep)
            if ext.startswith(".") and ext[1:].isalnum()
        )
    for directory in os.get_exec_path():
        entry = Path(directory)
        if not entry.is_absolute():
            continue
        try:
            resolved = entry.resolve()
            if (entry.is_relative_to(lexical_root) or entry.is_relative_to(root)
                    or resolved.is_relative_to(root) or resolved == cwd):
                continue
            # An absolute command bypasses shutil.which's implicit current-directory search.
            for extension in extensions:
                found = shutil.which(str(entry / f"jev{extension}"))
                if found:
                    target = Path(found).resolve()
                    if not target.is_relative_to(root) and target.parent != cwd:
                        return target
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def _parse_bool_env(raw: str | None) -> bool | None:
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return None


def resolve_jev_config(
    profile: Any,
    *,
    cli_override: bool | None = None,
) -> tuple[bool, float]:
    """Resolve effective ``(enabled, timeout_s)`` with priority: CLI > env > profile > default(False, 5.0)."""
    prof_jev = getattr(profile, "jev", None)
    prof_dict = prof_jev if isinstance(prof_jev, dict) else {}

    timeout_s = 5.0
    raw_prof_timeout = prof_dict.get("timeout_s")
    if isinstance(raw_prof_timeout, (int, float)) and float(raw_prof_timeout) > 0:
        timeout_s = float(raw_prof_timeout)

    env_timeout = os.environ.get("EXOMIND_JEV_TIMEOUT")
    if env_timeout is not None and env_timeout.strip():
        try:
            parsed_t = float(env_timeout.strip())
            if parsed_t > 0:
                timeout_s = parsed_t
        except ValueError:
            pass

    if cli_override is not None:
        return bool(cli_override), timeout_s

    env_enabled = _parse_bool_env(os.environ.get("EXOMIND_JEV_ENABLED"))
    if env_enabled is not None:
        return env_enabled, timeout_s

    return bool(prof_dict.get("enabled", False)), timeout_s


def _fallback_report(cards: Sequence[MemoryCard], reason: str) -> dict[str, Any]:
    return {
        "enabled": True,
        "status": "fallback",
        "jev_status": "fail_open",
        "screening": "none",
        "selected_ids": [c.card_id for c in cards],
        "dropped_injection_ids": [],
        "local_screen_ids": [],
        "unjudged_ids": [c.card_id for c in cards],
        "answerable": None,
        "reason": reason,
        "quarantined_cards": [],
    }


def _as_str_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(x) for x in val if isinstance(x, (str, int, float)) and str(x).strip()]


def filter_cards_with_jev(
    query: str,
    cards: Sequence[MemoryCard],
    *,
    top_k: int | None = None,
    timeout_s: float = 5.0,
    project_root: Path | None = None,
) -> tuple[list[MemoryCard], dict[str, Any]]:
    """Run ``jev rerank`` over dynamic candidate cards with strict fail-open semantics."""
    card_list = list(cards)
    if not card_list:
        return [], {
            "enabled": True,
            "status": "ok",
            "jev_status": "ok",
            "screening": "none",
            "selected_ids": [],
            "dropped_injection_ids": [],
            "local_screen_ids": [],
            "unjudged_ids": [],
            "answerable": None,
            "reason": "no_candidates",
            "quarantined_cards": [],
        }

    jev_bin = _find_jev(project_root)
    if jev_bin is None:
        return card_list, _fallback_report(card_list, "jev_not_installed")

    payload = {
        "query": query,
        "top_k": int(top_k) if top_k is not None else len(card_list),
        "candidates": [{"id": c.card_id, "text": c.text} for c in card_list],
    }

    try:
        proc = subprocess.run(
            [str(jev_bin), "rerank"],
            cwd=jev_bin.parent,
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return card_list, _fallback_report(card_list, f"jev_timeout ({timeout_s:.1f}s)")
    except OSError as exc:
        return card_list, _fallback_report(card_list, f"jev_os_error: {exc}")

    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip()[:160]
        reason = f"jev_exit_{proc.returncode}" + (f": {err_snip}" if err_snip else "")
        return card_list, _fallback_report(card_list, reason)

    try:
        data = json.loads(proc.stdout or "")
    except Exception:
        return card_list, _fallback_report(card_list, "jev_invalid_json")

    if not isinstance(data, dict):
        return card_list, _fallback_report(card_list, "jev_invalid_response")

    jev_status = str(data.get("status") or "ok")
    screening = str(data.get("screening") or "none")
    selected_ids = _as_str_list(data.get("selected_ids"))
    dropped_injection_ids = _as_str_list(data.get("dropped_injection_ids"))
    local_screen_ids = _as_str_list(data.get("local_screen_ids"))
    unjudged_ids = _as_str_list(data.get("unjudged_ids"))
    answerable = data.get("answerable")
    reason = data.get("reason")

    card_by_id = {c.card_id: c for c in card_list}
    quarantined_set = set(dropped_injection_ids) | set(local_screen_ids)

    ordered: list[MemoryCard] = []
    seen: set[str] = set()
    for cid in selected_ids:
        if cid in quarantined_set or cid in seen:
            continue
        card = card_by_id.get(cid)
        if card is not None:
            ordered.append(card)
            seen.add(cid)

    # If Jev reported fail_open with no explicit selected_ids, fail-open while STILL honoring local screening quarantine
    if not ordered and jev_status == "fail_open":
        ordered = [c for c in card_list if c.card_id not in quarantined_set]

    quarantined_cards = [
        {"card_id": cid, "reason": "prompt_injection"}
        for cid in list(dict.fromkeys([*dropped_injection_ids, *local_screen_ids]))
        if cid in card_by_id
    ]

    status = "fallback" if jev_status == "fail_open" else "ok"
    report = {
        "enabled": True,
        "status": status,
        "jev_status": jev_status,
        "screening": screening,
        "selected_ids": [c.card_id for c in ordered],
        "dropped_injection_ids": dropped_injection_ids,
        "local_screen_ids": local_screen_ids,
        "unjudged_ids": unjudged_ids,
        "answerable": answerable,
        "reason": reason,
        "quarantined_cards": quarantined_cards,
    }
    return ordered, report


def probe_jev_status(
    profile: Any,
    *,
    check_cli: bool = True,
    timeout_s: float = 3.0,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Inspect Jev availability without ever reading credential files or spawning subprocesses when disabled."""
    enabled, cfg_timeout = resolve_jev_config(profile)
    if not enabled:
        return {
            "enabled": False,
            "state": "disabled",
            "installed": False,
            "reachable": False,
            "provider": None,
            "reason": None,
        }

    jev_bin = _find_jev(project_root)
    if jev_bin is None:
        return {
            "enabled": True,
            "state": "enabled (fallback)",
            "installed": False,
            "reachable": False,
            "provider": None,
            "reason": "jev_not_installed",
        }

    if not check_cli:
        return {
            "enabled": True,
            "state": "enabled (ok)",
            "installed": True,
            "reachable": None,
            "provider": None,
            "reason": None,
        }

    try:
        proc = subprocess.run(
            [str(jev_bin), "doctor"],
            cwd=jev_bin.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=min(timeout_s, cfg_timeout),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "enabled": True,
            "state": "enabled (fallback)",
            "installed": True,
            "reachable": False,
            "provider": None,
            "reason": "jev_doctor_timeout",
        }
    except OSError as exc:
        return {
            "enabled": True,
            "state": "enabled (fallback)",
            "installed": True,
            "reachable": False,
            "provider": None,
            "reason": f"jev_doctor_error: {exc}",
        }

    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip()[:160]
        return {
            "enabled": True,
            "state": "enabled (fallback)",
            "installed": True,
            "reachable": False,
            "provider": None,
            "reason": f"jev_doctor_exit_{proc.returncode}" + (f": {err_snip}" if err_snip else ""),
        }

    try:
        data = json.loads(proc.stdout or "")
    except Exception:
        return {
            "enabled": True,
            "state": "enabled (fallback)",
            "installed": True,
            "reachable": False,
            "provider": None,
            "reason": "jev_doctor_invalid_json",
        }

    if not isinstance(data, dict):
        return {
            "enabled": True,
            "state": "enabled (fallback)",
            "installed": True,
            "reachable": False,
            "provider": None,
            "reason": "jev_doctor_invalid_response",
        }

    key_info = data.get("key") if isinstance(data.get("key"), dict) else {}
    jev_info = data.get("jev") if isinstance(data.get("jev"), dict) else {}
    key_present = bool(key_info.get("present", False))
    provider = key_info.get("provider")
    reachable = bool(jev_info.get("reachable", False))

    if key_present and reachable:
        return {
            "enabled": True,
            "state": "enabled (ok)",
            "installed": True,
            "reachable": True,
            "provider": str(provider) if provider else None,
            "reason": None,
        }

    reason_parts: list[str] = []
    if not key_present:
        reason_parts.append("no_key")
    if not reachable:
        reason_parts.append("unreachable")
    return {
        "enabled": True,
        "state": "enabled (fallback)",
        "installed": True,
        "reachable": reachable,
        "provider": str(provider) if provider else None,
        "reason": ",".join(reason_parts) or "unavailable",
    }
