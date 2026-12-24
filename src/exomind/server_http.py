"""Pure-stdlib Streamable HTTP MCP + OpenAPI 3.1 REST + Single-User OAuth 2.1 (PKCE S256 + DCR) server (`exomind serve`)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import ipaddress
import json
import math
import re
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, urlencode, urlparse, urlunsplit

from exomind import __version__
from exomind.mcp_server import ExoMindMCPServer, _sanitize_remote_text

MAX_BODY_BYTES = 65_536
_OAUTH_MAX_CLIENTS = 64
_RATE_LIMIT_MAX_BUCKETS = 4096
_CSRF_TTL_S = 600.0
_AUTH_CODE_TTL_S = 120.0
_ACCESS_TOKEN_TTL_S = 3600.0
_REFRESH_TOKEN_TTL_S = 30 * 24 * 3600.0


def _is_loopback_host(host: str) -> bool:
    """Return True only for loopback bind addresses (`127.0.0.1`, `localhost`, `::1`, or loopback IP)."""
    h = host.strip().lower()
    if h in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _validate_redirect_uri(uri: str) -> bool:
    """Allow `https://` URIs (with host) or loopback `http://127.0.0.1` / `http://localhost` / `http://[::1]`."""
    if not isinstance(uri, str) or not uri.strip():
        return False
    try:
        parsed = urlparse(uri.strip())
    except Exception:
        return False
    if parsed.scheme == "https" and bool(parsed.hostname):
        return True
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


def _verify_pkce_s256(code_verifier: str, code_challenge: str) -> bool:
    """Verify RFC 7636 PKCE S256 code_verifier against code_challenge in constant time."""
    if not code_verifier or not code_challenge:
        return False
    try:
        digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    except UnicodeEncodeError:
        return False
    computed = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return hmac.compare_digest(computed, code_challenge)


class _TokenBucketRateLimiter:
    """Thread-safe per-IP token-bucket rate limiter."""

    def __init__(self, rate_per_minute: int = 60) -> None:
        self.rate_per_minute = int(rate_per_minute)
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, client_ip: str, *, now: float | None = None) -> tuple[bool, int]:
        if self.rate_per_minute <= 0:
            return True, 0
        t = time.monotonic() if now is None else now
        capacity = float(max(1, self.rate_per_minute))
        refill_per_sec = self.rate_per_minute / 60.0
        with self._lock:
            if len(self._buckets) >= _RATE_LIMIT_MAX_BUCKETS:
                # a bucket idle for a minute is full again, so dropping it changes nothing for that client
                self._buckets = {ip: b for ip, b in self._buckets.items() if t - b[1] < 60.0}
            tokens, last_t = self._buckets.get(client_ip, (capacity, t))
            elapsed = max(0.0, t - last_t)
            tokens = min(capacity, tokens + elapsed * refill_per_sec)
            if tokens >= 1.0:
                self._buckets[client_ip] = (tokens - 1.0, t)
                return True, 0
            needed = 1.0 - tokens
            retry_after = max(1, int(math.ceil(needed / refill_per_sec)))
            self._buckets[client_ip] = (tokens, t)
            return False, retry_after


class _OAuthStore:
    """Strictly in-memory, thread-safe single-user OAuth 2.1 + PKCE + DCR store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.clients: dict[str, dict[str, Any]] = {}
        self.csrf_nonces: dict[str, float] = {}
        self.auth_codes: dict[str, dict[str, Any]] = {}
        self.access_tokens: dict[str, dict[str, Any]] = {}
        self.refresh_tokens: dict[str, dict[str, Any]] = {}

    def _prune_locked(self, now: float) -> None:
        for k in [k for k, exp in self.csrf_nonces.items() if exp <= now]:
            del self.csrf_nonces[k]
        for k in [k for k, v in self.auth_codes.items() if v["expires_at"] <= now]:
            del self.auth_codes[k]
        for k in [k for k, v in self.access_tokens.items() if v["expires_at"] <= now]:
            del self.access_tokens[k]
        for k in [k for k, v in self.refresh_tokens.items() if v["expires_at"] <= now]:
            del self.refresh_tokens[k]

    def register_client(
        self,
        *,
        client_name: str,
        redirect_uris: list[str],
        token_endpoint_auth_method: str = "none",
    ) -> dict[str, Any]:
        with self._lock:
            if len(self.clients) >= _OAUTH_MAX_CLIENTS:
                oldest_key = next(iter(self.clients))
                del self.clients[oldest_key]
            client_id = f"exo_cli_{secrets.token_urlsafe(16)}"
            client_secret = (
                f"exo_sec_{secrets.token_urlsafe(24)}"
                if token_endpoint_auth_method == "client_secret_post"
                else None
            )
            record: dict[str, Any] = {
                "client_id": client_id,
                "client_name": client_name or "ExoMind Client",
                "redirect_uris": list(redirect_uris),
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": token_endpoint_auth_method,
                "client_id_issued_at": int(time.time()),
            }
            if client_secret is not None:
                record["client_secret"] = client_secret
            self.clients[client_id] = record
            return dict(record)

    def get_client(self, client_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self.clients.get(client_id)
            return dict(rec) if rec is not None else None

    def issue_csrf_nonce(self) -> str:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            nonce = secrets.token_urlsafe(24)
            self.csrf_nonces[nonce] = now + _CSRF_TTL_S
            return nonce

    def consume_csrf_nonce(self, nonce: str) -> bool:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            exp = self.csrf_nonces.pop(nonce, None)
            return exp is not None and exp > now

    def issue_auth_code(
        self,
        *,
        client_id: str,
        redirect_uri: str,
        code_challenge: str,
        scope: str,
    ) -> str:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            code = f"exo_code_{secrets.token_urlsafe(24)}"
            self.auth_codes[code] = {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge,
                "scope": scope,
                "expires_at": now + _AUTH_CODE_TTL_S,
            }
            return code

    def consume_auth_code(self, code: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            entry = self.auth_codes.pop(code, None)
            if entry is None or entry["expires_at"] <= now:
                return None
            return entry

    def issue_token_pair(self, *, client_id: str, scope: str) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            access_token = f"exo_at_{secrets.token_urlsafe(32)}"
            refresh_token = f"exo_rt_{secrets.token_urlsafe(32)}"
            self.access_tokens[access_token] = {
                "client_id": client_id,
                "scope": scope,
                "expires_at": now + _ACCESS_TOKEN_TTL_S,
            }
            self.refresh_tokens[refresh_token] = {
                "client_id": client_id,
                "scope": scope,
                "expires_at": now + _REFRESH_TOKEN_TTL_S,
            }
            return {
                "access_token": access_token,
                "token_type": "Bearer",
                "expires_in": int(_ACCESS_TOKEN_TTL_S),
                "refresh_token": refresh_token,
                "scope": scope,
            }

    def validate_access_token(self, token: str) -> bool:
        if not token:
            return False
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            entry = self.access_tokens.get(token)
            return entry is not None and entry["expires_at"] > now

    def rotate_refresh_token(self, refresh_token: str, *, client_id: str | None = None) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            entry = self.refresh_tokens.pop(refresh_token, None)
            if entry is None or entry["expires_at"] <= now:
                return None
            if client_id and entry["client_id"] != client_id:
                return None
            cid = entry["client_id"]
            scope = entry["scope"]
            access_token = f"exo_at_{secrets.token_urlsafe(32)}"
            new_refresh = f"exo_rt_{secrets.token_urlsafe(32)}"
            self.access_tokens[access_token] = {
                "client_id": cid,
                "scope": scope,
                "expires_at": now + _ACCESS_TOKEN_TTL_S,
            }
            self.refresh_tokens[new_refresh] = {
                "client_id": cid,
                "scope": scope,
                "expires_at": now + _REFRESH_TOKEN_TTL_S,
            }
            return {
                "access_token": access_token,
                "token_type": "Bearer",
                "expires_in": int(_ACCESS_TOKEN_TTL_S),
                "refresh_token": new_refresh,
                "scope": scope,
            }


def build_openapi_spec(origin: str) -> dict[str, Any]:
    """Generate dynamic OpenAPI 3.1.0 specification for ChatGPT Actions and HTTP REST clients."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "ExoMind Remote Memory API",
            "version": __version__,
            "description": (
                "Local-first cognitive memory bridge exposing compiled context, MCDM recall, "
                "invariant rule capture, thread management, and session-end handoffs."
            ),
        },
        "servers": [{"url": origin}],
        "security": [{"bearerAuth": []}],
        "components": {
            "securitySchemes": {
                "bearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                }
            }
        },
        "paths": {
            "/v1/status": {
                "get": {
                    "operationId": "getWorkspaceStatus",
                    "summary": "Get ExoMind workspace status and active rule counts",
                    "responses": {"200": {"description": "Workspace status"}},
                }
            },
            "/v1/context": {
                "get": {
                    "operationId": "getContextBundle",
                    "summary": "Get compiled token-budgeted workspace context bundle",
                    "parameters": [
                        {"name": "budget", "in": "query", "schema": {"type": "integer", "default": 4000}},
                        {"name": "format", "in": "query", "schema": {"type": "string", "enum": ["md", "json"], "default": "md"}},
                        {"name": "query", "in": "query", "schema": {"type": "string", "default": ""}},
                        {
                            "name": "redact",
                            "in": "query",
                            "description": "Kept for compatibility: secrets are always redacted over HTTP.",
                            "schema": {"type": "boolean", "default": True},
                        },
                    ],
                    "responses": {"200": {"description": "Compiled context bundle"}},
                }
            },
            "/v1/recall": {
                "post": {
                    "operationId": "recallMemory",
                    "summary": "Recall ranked memory cards and pinned invariant rules via MCDM",
                    "x-openai-isConsequential": False,
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"},
                                        "budget": {"type": "integer", "default": 1000},
                                        "arm": {"type": "string", "default": "arm5"},
                                        "jev": {"type": ["boolean", "null"], "default": None},
                                    },
                                    "required": ["query"],
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "MCDM recall result"}},
                }
            },
            "/v1/remember": {
                "post": {
                    "operationId": "rememberFactOrRule",
                    "summary": "Store a new fact or pinned invariant rule (omega=5.0)",
                    "x-openai-isConsequential": False,
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "text": {"type": "string"},
                                        "rule": {"type": "boolean", "default": False},
                                        "speaker": {"type": "string", "default": "user"},
                                    },
                                    "required": ["text"],
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Stored memory card"}},
                }
            },
            "/v1/threads": {
                "get": {
                    "operationId": "listThreads",
                    "summary": "List open, closed, or all tracked work threads",
                    "parameters": [
                        {
                            "name": "filter",
                            "in": "query",
                            "schema": {"type": "string", "enum": ["open", "closed", "all"], "default": "open"},
                        }
                    ],
                    "responses": {"200": {"description": "Threads list"}},
                }
            },
            "/v1/threads/close": {
                "post": {
                    "operationId": "closeThread",
                    "summary": "Close an open thread with an optional resolution note",
                    "x-openai-isConsequential": False,
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "title": {"type": "string"},
                                        "note": {"type": "string", "default": ""},
                                    },
                                    "required": ["title"],
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Closed thread confirmation"}},
                }
            },
            "/v1/session-end": {
                "post": {
                    "operationId": "recordSessionEnd",
                    "summary": "Record a session-end handoff card, daily log, rules, facts, and receipt",
                    "x-openai-isConsequential": False,
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "summary": {"type": "string"},
                                        "tag": {"type": "string", "default": "session"},
                                        "rules": {"type": "array", "items": {"type": "string"}, "default": []},
                                        "threads": {"type": "array", "items": {"type": "string"}, "default": []},
                                        "facts": {"type": "array", "items": {"type": "string"}, "default": []},
                                        "decisions": {"type": "array", "items": {"type": "string"}, "default": []},
                                        "files": {"type": "array", "items": {"type": "string"}, "default": []},
                                        "session_id": {"type": ["string", "null"], "default": None},
                                    },
                                    "required": ["summary"],
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Session-end handoff record"}},
                }
            },
        },
    }


class _ExoMindHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Streamable HTTP MCP, OpenAPI 3.1 REST, and OAuth 2.1."""

    server: "ExoMindHTTPServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _resolve_origin(self) -> str:
        if self.server.public_url:
            return self.server.public_url.rstrip("/")
        xfp = (self.headers.get("X-Forwarded-Proto") or "").strip().lower()
        proto = xfp if xfp in ("http", "https") else "http"
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            bind_host, bind_port = self.server.server_address[:2]
            if ":" in bind_host:
                bind_host = f"[{bind_host}]"
            host_hdr = f"{bind_host}:{bind_port}"
        return f"{proto}://{host_hdr}"

    def _check_loopback_request(self) -> bool:
        if self.server.owner_token:
            return True
        hosts = self.headers.get_all("Host", [])
        authority = hosts[0].strip().lower() if len(hosts) == 1 else ""
        host = re.fullmatch(r"(\[[0-9a-f:.]*:[0-9a-f:.]*\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?", authority)
        if (
            not host
            or not _is_loopback_host(host[1].strip("[]"))
            or int(host[2] or 80) != self.server.server_address[1]
        ):
            self._send_json(403, {"error": "forbidden", "message": "Expected a loopback Host on the server port."})
            return False

        origins = self.headers.get_all("Origin", [])
        if not origins:
            return True
        if len(origins) == 1:
            origin = origins[0].strip().lower()
            match = re.fullmatch(r"(https?)://(\[[0-9a-f:.]*:[0-9a-f:.]*\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?", origin)
            if match:
                own_origin = (
                    match[1] == "http" and _is_loopback_host(match[2].strip("[]"))
                    and int(match[3] or 80) == self.server.server_address[1]
                )
                allowed = {item.lower() for item in self.server.cors_origins}
                if own_origin or "*" in allowed or origin in allowed:
                    return True
        self._send_json(403, {"error": "forbidden", "message": "Origin is not allowed."})
        return False

    def _cors_headers(self) -> dict[str, str]:
        origins = self.server.cors_origins
        if not origins:
            return {}
        if "*" in origins:
            return {
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type",
            }
        req_origin = (self.headers.get("Origin") or "").strip()
        if req_origin and req_origin.lower() in {origin.lower() for origin in origins}:
            return {
                "Access-Control-Allow-Origin": req_origin,
                "Vary": "Origin",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type",
            }
        return {}

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, content_type="application/json; charset=utf-8", extra_headers=extra_headers)

    def _send_empty(self, status: int, *, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()

    def _check_rate_limit(self) -> bool:
        client_ip = self.client_address[0] if self.client_address else "unknown"
        allowed, retry_after = self.server.rate_limiter.allow(client_ip)
        if not allowed:
            self._send_json(
                429,
                {"error": "rate_limit_exceeded", "retry_after": retry_after},
                extra_headers={"Retry-After": str(retry_after)},
            )
            return False
        return True

    def _check_auth(self) -> bool:
        # Loopback dev mode without token or public_url is allowed
        if not self.server.owner_token and not self.server.public_url:
            return True
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        bearer = ""
        if auth_hdr.lower().startswith("bearer "):
            bearer = auth_hdr[7:].strip()
        if bearer:
            if self.server.owner_token and hmac.compare_digest(bearer, self.server.owner_token):
                return True
            if self.server.oauth_store.validate_access_token(bearer):
                return True
        origin = self._resolve_origin()
        www_auth = f'Bearer resource_metadata="{origin}/.well-known/oauth-protected-resource"'
        self._send_json(
            401,
            {"error": "unauthorized", "message": "Valid Bearer token required."},
            extra_headers={"WWW-Authenticate": www_auth},
        )
        return False

    def _read_body_capped(self) -> bytes | None:
        cl_raw = self.headers.get("Content-Length")
        if cl_raw is not None:
            try:
                length = int(cl_raw.strip())
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return None
            if length < 0:
                self._send_json(400, {"error": "invalid_content_length"})
                return None
            if length > self.server.max_body_bytes:
                self._send_json(
                    413,
                    {
                        "error": "payload_too_large",
                        "max_body_bytes": self.server.max_body_bytes,
                    },
                )
                return None
            if length == 0:
                return b""
            return self.rfile.read(length)
        return b""

    def _read_json_body(self) -> tuple[bool, Any]:
        raw = self._read_body_capped()
        if raw is None:
            return False, None
        try:
            return True, json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": "invalid_json", "message": str(exc)})
            return False, None

    def _invoke_tool_rest(self, tool_name: str, arguments: dict[str, Any]) -> None:
        try:
            res = self.server.mcp_server._call_tool(tool_name, arguments)
            self._send_json(200, res)
        except PermissionError as exc:
            self._send_json(403, {"error": "forbidden", "message": _sanitize_remote_text(str(exc))})
        except ValueError as exc:
            self._send_json(400, {"error": "bad_request", "message": _sanitize_remote_text(str(exc))})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "message": _sanitize_remote_text(str(exc))})

    # ── HTTP Methods ──────────────────────────────────────────────────────────

    def do_OPTIONS(self) -> None:
        if self._check_loopback_request():
            self._send_empty(204)

    def do_GET(self) -> None:
        if not self._check_loopback_request() or not self._check_rate_limit():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query, keep_blank_values=True)

        # Public routes
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "name": "exomind",
                    "service": "exomind",
                    "version": __version__,
                    "read_only": self.server.read_only,
                },
            )
            return

        if path == "/openapi.json":
            self._send_json(200, build_openapi_spec(self._resolve_origin()))
            return

        if path == "/.well-known/oauth-protected-resource":
            origin = self._resolve_origin()
            self._send_json(
                200,
                {
                    "resource": f"{origin}/mcp",
                    "authorization_servers": [origin],
                    "bearer_methods_supported": ["header"],
                    "scopes_supported": ["exomind:read", "exomind:write"],
                },
            )
            return

        if path == "/.well-known/oauth-authorization-server":
            origin = self._resolve_origin()
            self._send_json(
                200,
                {
                    "issuer": origin,
                    "authorization_endpoint": f"{origin}/oauth/authorize",
                    "token_endpoint": f"{origin}/oauth/token",
                    "registration_endpoint": f"{origin}/oauth/register",
                    "response_types_supported": ["code"],
                    "grant_types_supported": ["authorization_code", "refresh_token"],
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["none", "client_secret_post"],
                    "scopes_supported": ["exomind:read", "exomind:write"],
                },
            )
            return

        if path == "/oauth/authorize":
            self._handle_oauth_authorize_get(qs)
            return

        # Authenticated routes
        if path == "/mcp":
            if not self._check_auth():
                return
            self._send_json(
                405,
                {"error": "method_not_allowed", "message": "Use POST /mcp for Streamable HTTP JSON-RPC."},
                extra_headers={"Allow": "POST, OPTIONS"},
            )
            return

        if path == "/v1/status":
            if not self._check_auth():
                return
            self._invoke_tool_rest("exomind_status", {})
            return

        if path == "/v1/context":
            if not self._check_auth():
                return
            try:
                budget = int((qs.get("budget") or ["4000"])[0])
            except ValueError:
                self._send_json(400, {"error": "bad_request", "message": "budget must be an integer"})
                return
            fmt = str((qs.get("format") or ["md"])[0]).strip().lower()
            query = str((qs.get("query") or [""])[0])
            redact_raw = str((qs.get("redact") or ["true"])[0]).strip().lower()
            redact = redact_raw not in ("false", "0", "no")
            self._invoke_tool_rest(
                "exomind_context",
                {"budget": budget, "format": fmt, "query": query, "redact": redact},
            )
            return

        if path == "/v1/threads":
            if not self._check_auth():
                return
            flt = str((qs.get("filter") or ["open"])[0]).strip().lower()
            self._invoke_tool_rest("exomind_threads", {"filter": flt})
            return

        self._send_json(404, {"error": "not_found", "path": path})

    def do_POST(self) -> None:
        if not self._check_loopback_request() or not self._check_rate_limit():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/mcp", "/v1/recall", "/v1/remember", "/v1/threads/close", "/v1/session-end", "/oauth/register"):
            types = self.headers.get_all("Content-Type", [])
            media_type = types[0].split(";", 1)[0].strip().lower() if len(types) == 1 else ""
            if media_type not in ("application/json", "application/json-rpc") and not re.fullmatch(
                r"application/[a-z0-9!#$%&'*+.^_\x60|~-]+\+json", media_type,
            ):
                self._send_json(415, {"error": "unsupported_media_type", "message": "Expected a JSON media type."})
                return

        # Public OAuth 2.1 endpoints
        if path == "/oauth/register":
            self._handle_oauth_register()
            return
        if path == "/oauth/authorize":
            self._handle_oauth_authorize_post()
            return
        if path == "/oauth/token":
            self._handle_oauth_token()
            return

        # Authenticated Streamable HTTP MCP
        if path == "/mcp":
            if not self._check_auth():
                return
            self._handle_mcp_post()
            return

        # Authenticated OpenAPI 3.1 REST endpoints
        if path == "/v1/recall":
            if not self._check_auth():
                return
            ok, body = self._read_json_body()
            if not ok:
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "bad_request", "message": "JSON object body required"})
                return
            self._invoke_tool_rest("exomind_recall", body)
            return

        if path == "/v1/remember":
            if not self._check_auth():
                return
            if self.server.read_only:
                self._send_json(403, {"error": "forbidden", "message": "Server is running in read-only mode."})
                return
            ok, body = self._read_json_body()
            if not ok:
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "bad_request", "message": "JSON object body required"})
                return
            self._invoke_tool_rest("exomind_remember", body)
            return

        if path == "/v1/threads/close":
            if not self._check_auth():
                return
            if self.server.read_only:
                self._send_json(403, {"error": "forbidden", "message": "Server is running in read-only mode."})
                return
            ok, body = self._read_json_body()
            if not ok:
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "bad_request", "message": "JSON object body required"})
                return
            self._invoke_tool_rest("exomind_thread_close", body)
            return

        if path == "/v1/session-end":
            if not self._check_auth():
                return
            if self.server.read_only:
                self._send_json(403, {"error": "forbidden", "message": "Server is running in read-only mode."})
                return
            ok, body = self._read_json_body()
            if not ok:
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "bad_request", "message": "JSON object body required"})
                return
            self._invoke_tool_rest("exomind_session_end", body)
            return

        self._send_json(404, {"error": "not_found", "path": path})

    # ── Streamable HTTP MCP ───────────────────────────────────────────────────

    def _handle_mcp_post(self) -> None:
        raw = self._read_body_capped()
        if raw is None:
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(
                400,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
            )
            return

        if isinstance(payload, dict):
            resp = self.server.mcp_server.handle_message(payload)
            if resp is None:
                self._send_empty(202)
            else:
                self._send_json(200, resp)
            return

        if isinstance(payload, list) and len(payload) > 0:
            responses: list[dict[str, Any]] = []
            for item in payload:
                if not isinstance(item, dict):
                    responses.append(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request"},
                        }
                    )
                    continue
                r = self.server.mcp_server.handle_message(item)
                if r is not None:
                    responses.append(r)
            if not responses:
                self._send_empty(202)
            else:
                self._send_json(200, responses)
            return

        self._send_json(
            400,
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            },
        )

    # ── Single-User OAuth 2.1 + PKCE (S256) + DCR ─────────────────────────────

    def _handle_oauth_register(self) -> None:
        ok, body = self._read_json_body()
        if not ok:
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "invalid_client_metadata", "error_description": "JSON object expected"})
            return
        redirect_uris = body.get("redirect_uris")
        if not isinstance(redirect_uris, list) or not redirect_uris:
            self._send_json(
                400,
                {"error": "invalid_redirect_uri", "error_description": "redirect_uris must be a non-empty list"},
            )
            return
        cleaned_uris: list[str] = []
        for u in redirect_uris:
            if not isinstance(u, str) or not _validate_redirect_uri(u):
                self._send_json(
                    400,
                    {
                        "error": "invalid_redirect_uri",
                        "error_description": f"Unsupported redirect_uri: {u!r}",
                    },
                )
                return
            cleaned_uris.append(u.strip())

        auth_method = str(body.get("token_endpoint_auth_method") or "none").strip()
        if auth_method not in ("none", "client_secret_post"):
            auth_method = "none"
        client_name = str(body.get("client_name") or "ExoMind Client").strip()[:120]
        rec = self.server.oauth_store.register_client(
            client_name=client_name,
            redirect_uris=cleaned_uris,
            token_endpoint_auth_method=auth_method,
        )
        self._send_json(201, rec)

    def _validate_authorize_params(
        self,
        *,
        response_type: str,
        client_id: str,
        redirect_uri: str,
        code_challenge: str,
        code_challenge_method: str,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        if response_type != "code":
            return False, "response_type must be 'code'", None
        client = self.server.oauth_store.get_client(client_id)
        if client is None:
            return False, "Unknown client_id", None
        if redirect_uri not in client["redirect_uris"]:
            return False, "redirect_uri does not match registered client", None
        if code_challenge_method != "S256" or not code_challenge:
            return False, "PKCE S256 code_challenge is required", None
        return True, "", client

    def _handle_oauth_authorize_get(self, qs: dict[str, list[str]]) -> None:
        response_type = (qs.get("response_type") or [""])[0].strip()
        client_id = (qs.get("client_id") or [""])[0].strip()
        redirect_uri = (qs.get("redirect_uri") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
        scope = (qs.get("scope") or ["exomind:read exomind:write"])[0].strip()
        code_challenge = (qs.get("code_challenge") or [""])[0].strip()
        code_challenge_method = (qs.get("code_challenge_method") or [""])[0].strip()

        valid, err, client = self._validate_authorize_params(
            response_type=response_type,
            client_id=client_id,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
        )
        if not valid or client is None:
            self._send_json(400, {"error": "invalid_request", "error_description": err})
            return

        nonce = self.server.oauth_store.issue_csrf_nonce()
        esc = html.escape
        page = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Authorize ExoMind</title></head>
<body style="font-family:system-ui,sans-serif;max-width:460px;margin:3rem auto;padding:1.5rem;">
  <h2>Authorize ExoMind Access</h2>
  <p>Client <strong>{esc(str(client.get("client_name", client_id)))}</strong> is requesting access to your ExoMind memory workspace.</p>
  <form method="POST" action="/oauth/authorize">
    <input type="hidden" name="csrf_nonce" value="{esc(nonce)}">
    <input type="hidden" name="response_type" value="{esc(response_type)}">
    <input type="hidden" name="client_id" value="{esc(client_id)}">
    <input type="hidden" name="redirect_uri" value="{esc(redirect_uri)}">
    <input type="hidden" name="state" value="{esc(state)}">
    <input type="hidden" name="scope" value="{esc(scope)}">
    <input type="hidden" name="code_challenge" value="{esc(code_challenge)}">
    <input type="hidden" name="code_challenge_method" value="{esc(code_challenge_method)}">
    <label for="owner_token">Owner Token (<code>EXOMIND_HTTP_TOKEN</code>):</label><br>
    <input id="owner_token" name="owner_token" type="password" required style="width:100%;padding:0.5rem;margin:0.5rem 0 1rem 0;"><br>
    <button type="submit" style="padding:0.6rem 1.2rem;cursor:pointer;">Approve Access</button>
  </form>
</body>
</html>
"""
        self._send_bytes(200, page.encode("utf-8"), content_type="text/html; charset=utf-8")

    def _handle_oauth_authorize_post(self) -> None:
        raw = self._read_body_capped()
        if raw is None:
            return
        form = parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
        csrf_nonce = (form.get("csrf_nonce") or [""])[0].strip()
        response_type = (form.get("response_type") or [""])[0].strip()
        client_id = (form.get("client_id") or [""])[0].strip()
        redirect_uri = (form.get("redirect_uri") or [""])[0].strip()
        state = (form.get("state") or [""])[0].strip()
        scope = (form.get("scope") or ["exomind:read exomind:write"])[0].strip()
        code_challenge = (form.get("code_challenge") or [""])[0].strip()
        code_challenge_method = (form.get("code_challenge_method") or [""])[0].strip()
        owner_token = (form.get("owner_token") or [""])[0].strip()

        if not self.server.oauth_store.consume_csrf_nonce(csrf_nonce):
            self._send_json(403, {"error": "invalid_csrf", "error_description": "Invalid or expired CSRF nonce"})
            return

        valid, err, _ = self._validate_authorize_params(
            response_type=response_type,
            client_id=client_id,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
        )
        if not valid:
            self._send_json(400, {"error": "invalid_request", "error_description": err})
            return

        if not self.server.owner_token or not hmac.compare_digest(owner_token, self.server.owner_token):
            self._send_json(403, {"error": "access_denied", "error_description": "Invalid owner token"})
            return

        code = self.server.oauth_store.issue_auth_code(
            client_id=client_id,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            scope=scope,
        )
        parsed_redir = urlparse(redirect_uri)
        q_params = parse_qs(parsed_redir.query, keep_blank_values=True)
        q_params["code"] = [code]
        if state:
            q_params["state"] = [state]
        location = urlunsplit(
            (
                parsed_redir.scheme,
                parsed_redir.netloc,
                parsed_redir.path,
                urlencode(q_params, doseq=True),
                parsed_redir.fragment,
            )
        )
        self._send_empty(302, extra_headers={"Location": location})

    def _handle_oauth_token(self) -> None:
        types = self.headers.get_all("Content-Type", [])
        ctype = types[0].split(";", 1)[0].strip().lower() if types else ""
        if len(types) > 1 or ctype not in ("", "application/x-www-form-urlencoded", "application/json"):
            self._send_json(415, {"error": "unsupported_media_type"})
            return
        raw = self._read_body_capped()
        if raw is None:
            return
        params: dict[str, str] = {}
        if ctype == "application/json":
            try:
                loaded = json.loads(raw.decode("utf-8"))
                if isinstance(loaded, dict):
                    params = {str(k): str(v) for k, v in loaded.items() if v is not None}
            except Exception:
                self._send_json(400, {"error": "invalid_request", "error_description": "Invalid JSON body"})
                return
        else:
            parsed = parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
            params = {k: v[0] for k, v in parsed.items() if v}

        grant_type = params.get("grant_type", "").strip()
        client_id = params.get("client_id", "").strip()

        if grant_type == "authorization_code":
            code = params.get("code", "").strip()
            redirect_uri = params.get("redirect_uri", "").strip()
            code_verifier = params.get("code_verifier", "").strip()
            if not code or not client_id or not redirect_uri or not code_verifier:
                self._send_json(
                    400,
                    {"error": "invalid_request", "error_description": "Missing required authorization_code parameters"},
                )
                return
            entry = self.server.oauth_store.consume_auth_code(code)
            if entry is None:
                self._send_json(400, {"error": "invalid_grant", "error_description": "Invalid or expired code"})
                return
            if entry["client_id"] != client_id or entry["redirect_uri"] != redirect_uri:
                self._send_json(400, {"error": "invalid_grant", "error_description": "Client or redirect_uri mismatch"})
                return
            if not _verify_pkce_s256(code_verifier, entry["code_challenge"]):
                self._send_json(400, {"error": "invalid_grant", "error_description": "PKCE S256 verification failed"})
                return
            client = self.server.oauth_store.get_client(client_id)
            if client and client.get("token_endpoint_auth_method") == "client_secret_post":
                sec = params.get("client_secret", "")
                if not hmac.compare_digest(sec, str(client.get("client_secret") or "")):
                    self._send_json(400, {"error": "invalid_grant", "error_description": "Invalid client_secret"})
                    return
            tokens = self.server.oauth_store.issue_token_pair(client_id=client_id, scope=entry["scope"])
            self._send_json(200, tokens)
            return

        if grant_type == "refresh_token":
            refresh_token = params.get("refresh_token", "").strip()
            if not refresh_token:
                self._send_json(400, {"error": "invalid_request", "error_description": "Missing refresh_token"})
                return
            tokens = self.server.oauth_store.rotate_refresh_token(refresh_token, client_id=client_id or None)
            if tokens is None:
                self._send_json(400, {"error": "invalid_grant", "error_description": "Invalid or expired refresh_token"})
                return
            self._send_json(200, tokens)
            return

        self._send_json(
            400,
            {
                "error": "unsupported_grant_type",
                "error_description": f"Unsupported grant_type: {grant_type!r}",
            },
        )


class ExoMindHTTPServer(ThreadingHTTPServer):
    """Multi-threaded stdlib HTTP server hosting Streamable HTTP MCP, OpenAPI 3.1 REST, and OAuth 2.1."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        mcp_server: ExoMindMCPServer,
        owner_token: str = "",
        public_url: str | None = None,
        read_only: bool = False,
        cors_origins: Sequence[str] = (),
        rate_limit_rpm: int = 60,
        max_body_bytes: int = MAX_BODY_BYTES,
    ) -> None:
        self.mcp_server = mcp_server
        self.owner_token = owner_token
        self.public_url = public_url.rstrip("/") if public_url else None
        self.read_only = bool(read_only)
        self.cors_origins = tuple(o.strip() for o in cors_origins if o and o.strip())
        self.rate_limiter = _TokenBucketRateLimiter(rate_per_minute=rate_limit_rpm)
        self.oauth_store = _OAuthStore()
        self.max_body_bytes = int(max_body_bytes)
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, _ExoMindHTTPHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def create_http_server(
    base_dir: Path | str = ".",
    *,
    project_slug: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str = "",
    public_url: str | None = None,
    read_only: bool = False,
    cors_origins: Sequence[str] = (),
    rate_limit_rpm: int = 60,
    max_body_bytes: int = MAX_BODY_BYTES,
) -> ExoMindHTTPServer:
    """Validate security invariants and construct an ``ExoMindHTTPServer`` instance."""
    resolved_token = (token or "").strip()
    resolved_public = (public_url or "").strip() or None
    if (not _is_loopback_host(host) or resolved_public is not None) and not resolved_token:
        raise ValueError(
            "Security error: binding to a non-loopback host or setting --public-url requires "
            "a bearer token via --token, EXOMIND_HTTP_TOKEN, or --generate-token."
        )

    mcp_server = ExoMindMCPServer(
        base_dir=base_dir,
        project_slug=project_slug,
        remote_mode=True,
        read_only=read_only,
        default_source="remote-http",
    )
    return ExoMindHTTPServer(
        (host, int(port)),
        mcp_server=mcp_server,
        owner_token=resolved_token,
        public_url=resolved_public,
        read_only=read_only,
        cors_origins=cors_origins,
        rate_limit_rpm=rate_limit_rpm,
        max_body_bytes=max_body_bytes,
    )


def serve_http(
    base_dir: Path | str = ".",
    *,
    project_slug: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str = "",
    public_url: str | None = None,
    read_only: bool = False,
    cors_origins: Sequence[str] = (),
    rate_limit_rpm: int = 60,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Create and run the blocking ExoMind HTTP server until interrupted."""
    server = create_http_server(
        base_dir=base_dir,
        project_slug=project_slug,
        host=host,
        port=port,
        token=token,
        public_url=public_url,
        read_only=read_only,
        cors_origins=cors_origins,
        rate_limit_rpm=rate_limit_rpm,
    )
    bind_host, bind_port = server.server_address[:2]
    origin = server.public_url or f"http://{bind_host}:{bind_port}"
    output_fn(
        f"ExoMind HTTP bridge v{__version__} listening on http://{bind_host}:{bind_port} "
        f"(origin={origin}, read_only={server.read_only}, auth={'enabled' if server.owner_token else 'loopback-open'})"
    )
    output_fn(f"  MCP endpoint:     {origin}/mcp")
    output_fn(f"  OpenAPI schema:   {origin}/openapi.json")
    output_fn(f"  OAuth metadata:   {origin}/.well-known/oauth-authorization-server")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
