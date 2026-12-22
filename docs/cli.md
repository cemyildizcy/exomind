# Commands and MCP tools

All commands work from the repo root or any nested subdirectory (upward `.exomind/` discovery) and via `python -m exomind`.

```bash
# Workspace setup (plain Markdown + SQLite by default; optional Obsidian scaffolding & rule auto-import)
exomind init
exomind init --import-existing
exomind init --obsidian

# Import existing CLAUDE.md, AGENTS.md, .cursorrules, .cursor/rules/*.mdc, .windsurfrules, .clinerules
exomind import
exomind import --dry-run
exomind import --files CLAUDE.md .cursorrules --json

# Pin invariant rules (omega = 5.0) & store memories. A clearly contradicted older one is superseded; an uncertain
# one stays active and is printed as [possible conflict]
exomind remember "Always use PostgreSQL in production." --rule
exomind remember "Stripe webhook idempotency keys use a 72-hour TTL."
exomind remember "Use pathlib instead of os.path." --paths "src/**/*.py"   # path-scoped rule (v0.7.0)
exomind remember "Staging DB is read-only this week." --ttl 7d            # or --expires 2027-01-15
exomind remember "Deploy key: <private>sk-...</private> rotates monthly"  # <private> spans become [private]

# Keep the rule lane clean: rules are short durable constraints, status/knowledge goes to normal cards
exomind rules lint
exomind demote <card_id>                  # alias for: exomind retier <card_id> --to semantic
exomind retier <card_id> --to rule

# Recall ranked memories within a strict token budget
exomind recall "Which database should we use in production?" --budget 1000
exomind list --tier rule --inactive
exomind inspect <card_id>
exomind supersede <card_id> "Never use PostgreSQL in production; use MySQL instead."
exomind forget <card_id>

# Tracked work threads & session continuity
exomind threads
exomind thread close "Billing" --note "Webhook retries shipped and verified"
exomind thread close --stale-days 14 --dry-run     # or --match "LOBİ*" (Turkish-aware matching)
exomind hook session-end --summary "Shipped billing retries" --decision "72h TTL" --file src/billing.py

# Desktop-to-mobile bridge, portable export, mobile inbox ingest & setup prompts
exomind serve --host 127.0.0.1 --port 8765 --generate-token
exomind export --budget 12000 --format md --out exomind-context.md
exomind ingest mobile-inbox.md --clear
exomind prompt --agent cursor --lang en

# Git-sync-safe index reconciliation, read-only truth audit, deep diagnostics & safe updates
exomind sync
exomind audit
exomind doctor --fix
exomind compact --keep 5
exomind compact --closed-days 30 --expired
exomind update --check
exomind rollback --list
```

## Rule Lane & Hook Output (`v0.7.0`)

- Session-start and pre-compact inject **every** active rule in full, highest-priority/newest first, **on top of** the dynamic budget (Core, latest handoff, open threads and recall keep their own `1,000` / `600` tokens).
- To cap the lane, set `rule_lane_tokens: 400` in `.exomind/<project>/profile.yaml` (omit or `null` = unlimited). ExoMind never writes this key on its own, but **ExoMind <= 0.6.5 cannot load a profile that contains it** (`TypeError` on unknown keys): upgrade every machine that syncs the vault to `0.7.0` before setting it. `exomind doctor` warns while such keys are present.
- Total hook output stays under `9,500` characters (Claude Code replaces longer hook strings with a file preview). Overflow rules collapse into one compact index line plus `[+N more rules: exomind list --tier rule]`; any cut section shows `[+N more lines truncated: …]` and is reported by `exomind status`.
- Path-scoped rules (`--paths`) are skipped at session start and injected once per session when a matching file is edited or named in a prompt.
- `B_rule <= 250` stays the **benchmark/paper invariant** (`gating/`, `pipeline.py`, `scripts/`); only the product lane is configurable.

## Exposed MCP Tools (13 — `stdio` & Streamable HTTP)

| Tool | Purpose |
| --- | --- |
| `exomind_context` | Compiled, secret-redacted workspace bundle (rules, core, goals, threads, recent sessions, top cards) in 1 call |
| `exomind_session_end` | Record structured session handoff, rules, threads, decisions, and work receipt |
| `exomind_recall` | Budgeted hybrid FTS5 + semantic + temporal decay + causal PPR recall |
| `exomind_remember` | Store a memory card or pin an invariant rule (`rule=true`); optional `expires_at` / `ttl` / `paths` |
| `exomind_status` | Inspect active workspace stats, rule counts, and tier breakdown |
| `exomind_list` | Filter active or superseded cards by tier |
| `exomind_supersede` | Replace an outdated rule or memory while preserving audit history |
| `exomind_forget` | Soft-archive a memory card |
| `exomind_retier` | Move a card between `rule` and `semantic` tiers (keeps Rules.md <-> SQLite parity) |
| `exomind_threads` | List open, closed, or all tracked work threads |
| `exomind_thread_close` | Close a tracked thread with a resolution note |
| `exomind_audit` | Strictly read-only (`?mode=ro`) truth audit for drift, stale threads, and missing file refs |
| `exomind_doctor` | Deep health diagnostics (optional `fix=true` disabled automatically in remote/read-only mode) |
