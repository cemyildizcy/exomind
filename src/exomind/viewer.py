"""Read-mostly local web viewer for an ExoMind workspace (`exomind ui`).

Pure stdlib (``http.server``). Security model:

* Binds ``127.0.0.1`` only; random free port by default.
* A per-run random token is required on every ``/api/*`` call via the ``X-ExoMind-Token``
  header (the launch URL carries it in the fragment, which is never sent to the server
  or leaked through ``Referer``). Custom headers force a CORS preflight that this server
  never answers, so other local web pages cannot read or mutate memory.
* The ``Host`` header must be ``127.0.0.1`` or ``localhost`` (DNS-rebinding guard), and a
  present ``Origin`` header must match the viewer's own origin on mutating requests.
* Mutations (forget / supersede / optional retier) are POST-only and go through the
  existing :class:`~exomind.onboarding.ExoMindWorkspace` methods; storage is never
  reimplemented here.
"""

from __future__ import annotations

import hmac
import inspect
import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from exomind import __version__

LOOPBACK_HOST = "127.0.0.1"
ALLOWED_HOSTNAMES = frozenset({"127.0.0.1", "localhost"})
TOKEN_HEADER = "X-ExoMind-Token"
#: Fallback only, for workspaces without ``lint_rules`` (the real check is ``ws.lint_rules()``).
FACT_LIKE_RULE_TOKENS = 60
MAX_BODY_BYTES = 64 * 1024

_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
     "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)


class ViewerError(Exception):
    """An API error carrying an HTTP status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------------------
# Data layer (thin adapters over existing workspace helpers)
# ---------------------------------------------------------------------------


def _read_static(name: str) -> bytes:
    return resources.files("exomind").joinpath("viewer_static").joinpath(name).read_bytes()


def _rules_cap(ws: Any = None) -> int | None:
    """Configured product rule lane (``profile.rule_lane_tokens``; ``None`` = unlimited)."""
    try:
        from exomind.memory_policy import resolve_rule_lane_tokens

        return resolve_rule_lane_tokens(getattr(ws, "profile", None)) if ws is not None else None
    except Exception:  # pragma: no cover - defensive
        return None


def _token_counter():
    from exomind.tokenization import TiktokenCounter

    return TiktokenCounter("cl100k_base")


def _card_to_dict(card: Any) -> dict[str, Any]:
    from exomind.onboarding import _is_card_active

    rp = card.rule_prop
    return {
        "card_id": card.card_id,
        "rule_id": rp.rule_id if rp else None,
        "tier": card.tier.value,
        "active": _is_card_active(card),
        "omega": round(float(card.omega), 3),
        "token_count": int(card.token_count),
        "retrieval_count": int(card.retrieval_count),
        "created_ts_hours": round(float(card.created_ts_hours), 3),
        "superseded_by": (rp.superseded_by if rp else None) or card.metadata.get("archived_reason"),
        "entities": list(card.entities),
        "text": card.text,
    }


def retier_supported(ws: Any) -> bool:
    return callable(getattr(ws, "retier_card", None))


def _call_retier(ws: Any, card_id: str, tier: str) -> Any:
    """Call ``ws.retier_card`` whatever its exact signature turns out to be."""
    fn = getattr(ws, "retier_card")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        params = {}
    for kw in ("tier", "new_tier", "target_tier", "to_tier"):
        if kw in params:
            return fn(card_id, **{kw: tier})
    return fn(card_id, tier)


def rules_report(ws: Any) -> dict[str, Any]:
    from exomind.onboarding import _card_raw_rule_text

    tok = _token_counter()
    # Same rule-shape lint as `exomind rules lint` / doctor (length limit is script-aware: 60 / 100 tok)
    lint_by_id: dict[str, dict[str, Any]] = {}
    lint_fn = getattr(ws, "lint_rules", None)
    if callable(lint_fn):
        try:
            lint_by_id = {d["card_id"]: d for d in lint_fn()}
        except Exception:  # pragma: no cover - defensive
            lint_by_id = {}
    items = []
    for c in ws.list_cards(tier="rule"):
        raw = _card_raw_rule_text(c) or c.text
        n = tok.count_tokens(raw)
        d = _card_to_dict(c)
        d["text"] = raw
        d["rule_tokens"] = n
        lint = lint_by_id.get(c.card_id)
        d["looks_like_fact"] = lint is not None if callable(lint_fn) else n > FACT_LIKE_RULE_TOKENS
        d["lint_reasons"] = list(lint["reasons"]) if lint else []
        items.append(d)
    items.sort(key=lambda d: (-d["rule_tokens"], d["card_id"]))

    md_tokens = 0
    if ws.rules_path.exists():
        from exomind.hooks import _strip_md_for_prompt

        md_tokens = tok.count_tokens(
            _strip_md_for_prompt(ws.rules_path.read_text(encoding="utf-8", errors="replace"), strip_superseded=True)
        )
    return {
        "count": len(items),
        "rules_md_tokens": md_tokens,
        "rules_cap": _rules_cap(ws),
        "fact_threshold": FACT_LIKE_RULE_TOKENS,
        "fact_like_count": sum(1 for d in items if d["looks_like_fact"]),
        "rules": items,
    }


def overview_report(ws: Any) -> dict[str, Any]:
    from exomind.continuity import measure_continuity_hygiene

    st = ws.status()
    hyg = measure_continuity_hygiene(ws)
    rules = rules_report(ws)
    warnings: list[str] = []
    if hyg.get("notice"):
        warnings.append(str(hyg["notice"]))
    cap = rules["rules_cap"]
    if cap and rules["rules_md_tokens"] > cap:
        warnings.append(
            f"Rules.md is {rules['rules_md_tokens']} tokens; the session-start rule lane is {cap} tokens, "
            "so later rules are clipped."
        )
    if rules["fact_like_count"]:
        warnings.append(
            f"{rules['fact_like_count']} rule(s) look like project status/knowledge rather than rules "
            "(`exomind rules lint`)."
        )
    return {
        "version": __version__,
        "project_name": st.get("project_name"),
        "project_slug": st.get("project_slug"),
        "user_name": st.get("user_name"),
        "agent_name": st.get("agent_name"),
        "language": st.get("language"),
        "workspace_dir": st.get("workspace_dir"),
        "total_cards": st.get("total_cards"),
        "inactive_cards": st.get("inactive_cards"),
        "tier_counts": st.get("tier_counts"),
        "goals_count": st.get("goals_count"),
        "open_threads": hyg.get("open_threads_count", 0),
        "hygiene": hyg,
        "rules_md_tokens": rules["rules_md_tokens"],
        "rules_cap": cap,
        "warnings": warnings,
        "retier_available": retier_supported(ws),
    }


def cards_report(ws: Any, *, tier: str | None, include_inactive: bool) -> dict[str, Any]:
    if tier and tier not in ("rule", "semantic", "episodic"):
        raise ViewerError(400, f"Unknown tier: {tier}")
    cards = [_card_to_dict(c) for c in ws.list_cards(tier=tier or None, include_inactive=include_inactive)]
    cards.sort(key=lambda d: -d["created_ts_hours"])
    return {"count": len(cards), "cards": cards}


def recall_report(ws: Any, query: str) -> dict[str, Any]:
    if not query.strip():
        raise ViewerError(400, "Query cannot be empty.")
    dec = ws.recall(query)
    b_map = {b.card_id: b for b in dec.ranked_breakdowns}
    out = []
    for c in dec.selected_cards:
        d = _card_to_dict(c)
        b = b_map.get(c.card_id)
        d["score"] = round(b.score, 4) if b else 0.0
        out.append(d)
    return {
        "query": query,
        "budget_rule_used": dec.budget_rule_used,
        "budget_dyn_used": dec.budget_dyn_used,
        "budget_total": dec.budget_total,
        "pinned_rules": [_card_to_dict(r) for r in dec.pinned_rules],
        "cards": out,
        "vault_notes": [{"path": h.path, "title": h.title, "snippet": h.snippet, "score": h.score} for h in dec.vault_hits],
    }


def threads_report(ws: Any) -> dict[str, Any]:
    from exomind.continuity import parse_threads

    text = ws.threads_path.read_text(encoding="utf-8", errors="replace") if ws.threads_path.exists() else ""
    items = [t.to_dict() for t in parse_threads(text)]
    return {
        "open": [t for t in items if t["section"] == "open"],
        "closed": [t for t in items if t["section"] == "closed"],
    }


def sessions_report(ws: Any) -> dict[str, Any]:
    from exomind.continuity import _split_session_cards

    text = ws.last_session_path.read_text(encoding="utf-8", errors="replace") if ws.last_session_path.exists() else ""
    _, cards = _split_session_cards(text) if text else ("", [])
    out = []
    for sid, block in cards:
        lines = block.splitlines()
        heading = lines[0].lstrip("#").strip() if lines else sid
        out.append({"session_id": sid, "heading": heading, "body": "\n".join(lines[1:]).strip()})
    return {"count": len(out), "chars": len(text), "sessions": out}


def doctor_report(ws: Any) -> dict[str, Any]:
    from exomind.doctor import run_doctor

    return run_doctor(ws, ws.project_root, fix=False)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(
        self,
        base_dir: Path | str,
        *,
        project_slug: str | None = None,
        port: int = 0,
        token: str | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.project_slug = project_slug
        self.token = token or secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        super().__init__((LOOPBACK_HOST, int(port)), ViewerHandler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def origin(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self.port}"

    @property
    def launch_url(self) -> str:
        return f"{self.origin}/#t={self.token}"

    def load_workspace(self) -> Any:
        from exomind.onboarding import load_active_workspace

        ws = load_active_workspace(self.base_dir, project_slug=self.project_slug)
        if ws is None:
            raise ViewerError(404, "No ExoMind workspace found. Run `exomind init` first.")
        return ws


class ViewerHandler(BaseHTTPRequestHandler):
    server: ViewerServer
    server_version = "ExoMindViewer"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - silence default stderr access log
        return

    # -- guards ---------------------------------------------------------

    def _host_ok(self) -> bool:
        raw = (self.headers.get("Host") or "").strip().lower()
        if not raw:
            return False
        host, sep, port = raw.rpartition(":")
        if not sep or host.endswith("]"):
            host, port = raw, ""
        if host not in ALLOWED_HOSTNAMES:
            return False
        return port == "" or port == str(self.server.port)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        allowed = {f"http://{h}:{self.server.port}" for h in ALLOWED_HOSTNAMES}
        return origin.strip().lower() in allowed

    def _token_ok(self) -> bool:
        supplied = self.headers.get(TOKEN_HEADER) or ""
        return hmac.compare_digest(supplied.encode("utf-8"), self.server.token.encode("utf-8"))

    # -- responses ------------------------------------------------------

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for k, v in _SECURITY_HEADERS:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    # -- dispatch -------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_OPTIONS(self) -> None:  # noqa: N802 - never grant CORS preflights
        self._error(405, "Method not allowed.")

    def do_PUT(self) -> None:  # noqa: N802
        self._error(405, "Method not allowed.")

    do_DELETE = do_PUT
    do_PATCH = do_PUT

    def _handle(self, method: str) -> None:
        if not self._host_ok():
            self._error(403, "Forbidden host.")
            return
        parts = urlsplit(self.path)
        path = parts.path
        if not path.startswith("/api/"):
            if method != "GET" or path not in _STATIC_FILES:
                self._error(404, "Not found.")
                return
            name, ctype = _STATIC_FILES[path]
            self._send(200, _read_static(name), ctype)
            return

        if not self._token_ok():
            self._error(401, "Missing or invalid viewer token.")
            return
        if method == "POST" and not self._origin_ok():
            self._error(403, "Forbidden origin.")
            return
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        try:
            if method == "GET":
                payload = self._api_get(path, query)
            else:
                payload = self._api_post(path, self._read_json_body())
        except ViewerError as exc:
            self._error(exc.status, exc.message)
            return
        except ValueError as exc:
            self._error(400, str(exc))
            return
        except Exception as exc:  # pragma: no cover - surfaced to the UI, never crash the server
            self._error(500, f"{type(exc).__name__}: {exc}")
            return
        self._json(200, payload)

    def _read_json_body(self) -> dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise ViewerError(415, "Content-Type must be application/json.")
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            raise ViewerError(400, "Invalid Content-Length.") from None
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ViewerError(413 if length > 0 else 400, "Invalid request body size.")
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ViewerError(400, "Body must be valid UTF-8 JSON.") from None
        if not isinstance(data, dict):
            raise ViewerError(400, "Body must be a JSON object.")
        return data

    def _api_get(self, path: str, query: dict[str, str]) -> Any:
        srv = self.server
        with srv.lock:
            ws = srv.load_workspace()
            if path == "/api/overview":
                return overview_report(ws)
            if path == "/api/rules":
                return rules_report(ws)
            if path == "/api/cards":
                return cards_report(ws, tier=query.get("tier") or None, include_inactive=query.get("inactive") == "1")
            if path == "/api/card":
                info = ws.inspect_card(query.get("id", ""))
                if info is None:
                    raise ViewerError(404, "Card not found.")
                return info
            if path == "/api/recall":
                return recall_report(ws, query.get("q", ""))
            if path == "/api/threads":
                return threads_report(ws)
            if path == "/api/sessions":
                return sessions_report(ws)
            if path == "/api/doctor":
                return doctor_report(ws)
        raise ViewerError(404, "Unknown endpoint.")

    def _api_post(self, path: str, body: dict[str, Any]) -> Any:
        card_id = str(body.get("id") or "").strip()
        if not card_id:
            raise ViewerError(400, "Missing card id.")
        srv = self.server
        with srv.lock:
            ws = srv.load_workspace()
            if path == "/api/forget":
                reason = str(body.get("reason") or "forgotten via viewer").strip()[:200]
                return ws.forget_card(card_id, reason=reason)
            if path == "/api/supersede":
                text = str(body.get("text") or "")
                return ws.supersede_card(card_id, text)
            if path == "/api/retier":
                if not retier_supported(ws):
                    raise ViewerError(501, "This ExoMind version has no retier_card support.")
                tier = str(body.get("tier") or "semantic")
                if tier not in ("semantic", "rule"):
                    raise ViewerError(400, f"Unknown tier: {tier}")
                res = _call_retier(ws, card_id, tier)
                return res if isinstance(res, dict) else {"card_id": card_id, "tier": tier, "result": res}
        raise ViewerError(404, "Unknown endpoint.")


def create_viewer_server(
    base_dir: Path | str,
    *,
    project_slug: str | None = None,
    port: int = 0,
    token: str | None = None,
) -> ViewerServer:
    """Create (but do not start) a loopback-only viewer server. ``port=0`` picks a free port."""
    return ViewerServer(base_dir, project_slug=project_slug, port=port, token=token)


def run_viewer(
    base_dir: Path | str,
    *,
    project_slug: str | None = None,
    port: int = 0,
    open_browser: bool = True,
    output_fn: Callable[[str], None] = print,
) -> int:
    from exomind.onboarding import load_active_workspace

    if load_active_workspace(base_dir, project_slug=project_slug, connect_db=False) is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    try:
        server = create_viewer_server(base_dir, project_slug=project_slug, port=port)
    except OSError as exc:
        output_fn(f"Error: cannot bind {LOOPBACK_HOST}:{port} ({exc}).")
        return 2
    url = server.launch_url
    output_fn(f"[exomind ui] Viewer running at {url}")
    output_fn("[exomind ui] Loopback only; the token in the URL is required. Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # pragma: no cover - headless systems
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        output_fn("[exomind ui] Stopped.")
    finally:
        server.server_close()
    return 0


def run_viewer_cli(args: Any, output_fn: Callable[[str], None] = print) -> int:
    """Adapter for ``exomind ui`` argparse namespace."""
    return run_viewer(
        Path(getattr(args, "dir", None) or "."),
        project_slug=getattr(args, "project", None),
        port=int(getattr(args, "port", 0) or 0),
        open_browser=not bool(getattr(args, "no_open", False)),
        output_fn=output_fn,
    )
