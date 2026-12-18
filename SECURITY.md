# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release of **ExoMind**:

| Version | Supported |
| --- | --- |
| `0.6.x` | Yes |
| `< 0.6.0` | No (please upgrade via `pip install -U exomind`) |

## Security Model Overview

ExoMind is designed to be **local-first with zero outbound telemetry**:

- **Local Workspace:** Memory cards and indexes stay on your machine under `.exomind/`.
- **Self-Hosted HTTP Bridge (`exomind serve`):**
  - Binds to `127.0.0.1:8765` (loopback) by default.
  - Refuses to bind to non-loopback interfaces or advertise `--public-url` without a configured Bearer token (`--token`, `EXOMIND_HTTP_TOKEN`, or `--generate-token`).
  - Uses constant-time token comparison (`hmac.compare_digest`), 64 KB request body limits (`413`), per-IP rate limiting (`429`), optional `--read-only` mode (`403`), and strictly in-memory OAuth 2.1 + PKCE (`S256`) state.
  - Always place `exomind serve` behind TLS (e.g., Cloudflare Tunnel, Tailscale Funnel, or a reverse proxy with HTTPS) when exposing it to mobile clients.
- **Secret Redaction (`exomind export` & `exomind_context`):** Redacts common token patterns (`Bearer`, `sk-`, `ghp_`, `github_pat_`, `AIza`, `xox*`, and generic secret assignments) by default before exporting context bundles. Treat redaction as defense-in-depth—never intentionally store production credentials in memory cards.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

1. Use [GitHub Private Vulnerability Reporting](https://github.com/cemyildizcy/exomind/security/advisories/new) on `cemyildizcy/exomind`.
2. Include a clear description of the issue, affected version, reproduction steps, and potential impact.
3. You can expect an initial acknowledgment within 72 hours and a coordinated fix/disclosure timeline once confirmed.
