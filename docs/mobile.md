# Use the same memory on your phone

Save a rule or decision in your desktop IDE once—and query or update the exact same Markdown vault from your phone seconds later. Zero new runtime dependencies; `exomind serve` runs on Python's stdlib `ThreadingHTTPServer` with mandatory token auth, 64 KB body cap, per-IP rate limiting, `--read-only` mode, and automatic secret redaction.

## 1. Mobile Claude (iOS / Android — Streamable HTTP MCP + OAuth 2.1)

```bash
# Start the local bridge and print a one-time owner token
exomind serve --public-url https://memory.yourdomain.com --generate-token
```

1. Expose `http://127.0.0.1:8765` over HTTPS using **Cloudflare Tunnel** (`cloudflared tunnel --url http://127.0.0.1:8765`) or **Tailscale Funnel** (`tailscale funnel 8765`).
2. In `claude.ai` → **Settings → Connectors → Add custom connector**, enter `https://memory.yourdomain.com/mcp`.
3. Complete the built-in **OAuth 2.1 + PKCE (`S256`)** consent screen with your owner token. Claude automatically syncs the connector to Claude iOS and Android, where `exomind_context` loads your rules, goals, and open threads in a single call.

## 2. Mobile ChatGPT (iOS / Android — Custom GPT OpenAPI 3.1 Action)

1. Run `exomind serve --public-url https://memory.yourdomain.com --generate-token` behind Cloudflare Tunnel or Tailscale Funnel.
2. Create a private **Custom GPT** → **Configure → Actions → Import from URL**: `https://memory.yourdomain.com/openapi.json`.
3. Set Authentication to **API Key → Bearer** and paste your token. Every endpoint sets `x-openai-isConsequential: false` so ChatGPT Mobile supports **"Always Allow"** without constant tap confirmations.

## 3. Mobile Gemini (iOS / Android — Two Modes)

- **Option A — Zero-Server Mode (Google Drive + Gemini Skill):**
  ```bash
  # Export a secret-redacted, token-budgeted context bundle directly to Google Drive
  exomind export --out "~/Google Drive/ExoMind-Context.md" --budget 12000

  # Optional: auto-refresh on every `exomind sync` and `session-end`
  # Set EXOMIND_EXPORT_PATH or `export_path` in .exomind/<project>/profile.yaml

  # Pull quick mobile notes (supports RULE: and THREAD: prefixes, SHA-256 deduped) back into your vault
  exomind ingest "~/Google Drive/ExoMind-Inbox.md" --clear
  ```
- **Option B — Live Remote MCP (Connected Apps Platform):** Connect `https://memory.yourdomain.com/mcp` using the built-in OAuth 2.1 + Dynamic Client Registration endpoints (pre-configured to allow Google's `vertexaisearch.cloud.google.com` OAuth redirect).
