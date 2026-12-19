# ExoMind

**A `<50 MB`, `$0`, plain-Markdown + SQLite second brain for desktop AI coding agents and native mobile Claude, ChatGPT, and Gemini.**

[![PyPI version](https://img.shields.io/pypi/v/exomind?label=PyPI&color=0ea5e9)](https://pypi.org/project/exomind/)
[![CI](https://github.com/cemyildizcy/exomind/actions/workflows/ci.yml/badge.svg)](https://github.com/cemyildizcy/exomind/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](https://github.com/cemyildizcy/exomind/blob/master/LICENSE)

ExoMind keeps your project rules, decisions, open threads, and session handoffs locally in plain UTF-8 Markdown and SQLite FTS5—no cloud lock-in, no Docker, no external vector DB, and no `$19–$399/mo` memory subscription. Wire it into desktop coding agents via 6 lifecycle hooks + a 12-tool `stdio` MCP server, and bridge the exact same vault to your phone with `exomind serve` (Streamable HTTP MCP + OAuth 2.1 + OpenAPI 3.1) or zero-server `exomind export` / `exomind ingest`.

- **Website:** [https://www.exomind.tr](https://www.exomind.tr) · **Docs:** [https://www.exomind.tr/docs](https://www.exomind.tr/docs)
- **Changelog:** [CHANGELOG.md](https://github.com/cemyildizcy/exomind/blob/master/CHANGELOG.md) · **Benchmarks:** [BENCHMARK_REPORT.md](https://github.com/cemyildizcy/exomind/blob/master/BENCHMARK_REPORT.md) · **Paper (PDF):** [paper/main.pdf](https://github.com/cemyildizcy/exomind/blob/master/paper/main.pdf)

![ExoMind Terminal Demo](https://raw.githubusercontent.com/cemyildizcy/exomind/master/assets/exomind-demo.gif)

<!-- mcp-name: io.github.cemyildizcy/exomind -->

---

## Zero-Terminal Quickstart (Paste 1 Prompt to Your Agent)

Using **Claude Code**, **Cursor**, **Antigravity**, or **Codex**? Paste this directly into your agent chat and let it walk you through the setup wizard:

```text
Install and wire ExoMind v0.6.3 cleanly for me:
1. Verify Python 3.11+ and install ExoMind globally via `uv tool install exomind` (or `pip install -U exomind` — do not trap it inside a temporary chat `.venv`).
2. Run the setup wizard in chat — NEVER silently skip it with defaults, and NEVER create `.exomind/` inside a disposable/dated chat folder (like `Documents/Codex/2026-...` or `work/...`)! Ask me step-by-step and offer helpful suggestions at each step:
   - Language (`en` / `tr`), my name, and short context (with examples).
   - Agent name (e.g. `Oryen` / `Nova` / `Atlas`), role, tone, 2-3 tailored primary goals, 2-3 starter invariant rules (`omega=5.0`), and optional Obsidian Vault mode.
3. Set my main personal folder cleanly inside Documents as `~/Documents/<NameSurname>OS` (ASCII PascalCase + `OS`, e.g. `~/Documents/CemYildizOS` or `~/Documents/AliceSmithOS`), confirm the path, create it, and initialize once with my real answers:
   `exomind init --dir "<main_folder>" ... --import-existing --non-interactive` (adding `--obsidian` if requested).
4. Inside `<main_folder>`, run `exomind hooks install --auto --mcp --dir "<main_folder>"` (if using Codex, also mark `<main_folder>` as `trust_level = "trusted"` in `~/.codex/config.toml`), then verify with `exomind doctor --dir "<main_folder>"` and `exomind audit --dir "<main_folder>"`.
5. Finish by showing the exact path of `<main_folder>` and `<main_folder>/.exomind/<project>/`, and tell me to close this setup chat, open `<main_folder>` in my agent, and start a NEW CHAT there so all ExoMind memory accumulates cleanly in one place.
```

Prefer to run it yourself? (Works identically in bash, zsh, and Windows PowerShell 5.1+):

```bash
# Recommended isolated CLI install (or: pip install exomind)
uv tool install exomind

# Initialize plain Markdown + SQLite workspace & auto-import existing CLAUDE.md / AGENTS.md / .cursorrules
exomind init --import-existing

# Or run the first-60-second importer anytime (supports --dry-run, --files, --json)
exomind import

# Auto-detect Claude Code, Cursor, Codex, Antigravity, OpenCode, Hermes & wire hooks + MCP
exomind hooks install --auto --mcp

# Verify workspace health, MCP handshake, and hooks
exomind doctor
```

Need a tailored setup prompt for any of 9 desktop or mobile apps? Run:

```bash
exomind prompt --agent claude
exomind prompt --agent chatgpt-mobile --public-url https://memory.example.com
exomind prompt --agent gemini-mobile --lang en
```

---

## Why ExoMind?

| Capability | Flat `CLAUDE.md` / `.cursorrules` | Mem0 / Supermemory / Basic Memory Cloud | Zep / Graphiti | **ExoMind `v0.6.3`** |
| --- | --- | --- | --- | --- |
| **Price & Storage** | `$0`, local text file | `$10–$399/mo` cloud SaaS or paywalled mobile sync | Heavy Neo4j/FalkorDB + LLM extraction cost | **`$0` MIT, `<50 MB`, plain Markdown + SQLite (`git diff`-able)** |
| **Rule Persistence** | Entire file dumped every turn; rules buried after compaction | Top-k vector search can drop or contradict constraints | Graph extraction without strict rule-lane budget | **Deterministic rule lane (`B_rule <= 250`, `CR = 0.000`, auto-supersession)** |
| **Retrieval Speed & Compression** | None (unbounded context bloat) | Network round-trip + LLM extraction latency | Multi-hop DB + LLM latency per write | **`19.8 ms` local FTS5 + causal PPR + Ebbinghaus decay (`94.77%` LoCoMo compression)** |
| **Desktop Coding Agents** | Manual copy-paste per tool | SDK wiring or separate proxy | API/SDK integration | **1-command 6 hooks + 12-tool `stdio` MCP (`exomind hooks install --auto --mcp`)** |
| **Native Mobile Apps** | Trapped on laptop | Paywalled (`$19+/mo`) or broken browser extensions | Enterprise B2B focus, no consumer mobile bridge | **Built-in stdlib `exomind serve` (OAuth 2.1 MCP + OpenAPI 3.1) + zero-server `export`/`ingest`** |

---

## Desktop + Mobile Continuity (`v0.6.0`)

Save a rule or decision in your desktop IDE once—and query or update the exact same Markdown vault from your phone seconds later. Zero new runtime dependencies; `exomind serve` runs on Python's stdlib `ThreadingHTTPServer` with mandatory token auth, 64 KB body cap, per-IP rate limiting, `--read-only` mode, and automatic secret redaction.

### 1. Mobile Claude (iOS / Android — Streamable HTTP MCP + OAuth 2.1)

```bash
# Start the local bridge and print a one-time owner token
exomind serve --public-url https://memory.yourdomain.com --generate-token
```

1. Expose `http://127.0.0.1:8765` over HTTPS using **Cloudflare Tunnel** (`cloudflared tunnel --url http://127.0.0.1:8765`) or **Tailscale Funnel** (`tailscale funnel 8765`).
2. In `claude.ai` → **Settings → Connectors → Add custom connector**, enter `https://memory.yourdomain.com/mcp`.
3. Complete the built-in **OAuth 2.1 + PKCE (`S256`)** consent screen with your owner token. Claude automatically syncs the connector to Claude iOS and Android, where `exomind_context` loads your rules, goals, and open threads in a single call.

### 2. Mobile ChatGPT (iOS / Android — Custom GPT OpenAPI 3.1 Action)

1. Run `exomind serve --public-url https://memory.yourdomain.com --generate-token` behind Cloudflare Tunnel or Tailscale Funnel.
2. Create a private **Custom GPT** → **Configure → Actions → Import from URL**: `https://memory.yourdomain.com/openapi.json`.
3. Set Authentication to **API Key → Bearer** and paste your token. Every endpoint sets `x-openai-isConsequential: false` so ChatGPT Mobile supports **"Always Allow"** without constant tap confirmations.

### 3. Mobile Gemini (iOS / Android — Two Modes)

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

---

## Core CLI & 12-Tool MCP Reference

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

# Pin invariant rules (omega = 5.0; auto-supersedes conflicting rules) & store memories
exomind remember "Always use PostgreSQL in production." --rule
exomind remember "Stripe webhook idempotency keys use a 72-hour TTL."

# Recall ranked memories within a strict token budget
exomind recall "Which database should we use in production?" --budget 1000
exomind list --tier rule --inactive
exomind inspect <card_id>
exomind supersede <card_id> "Never use PostgreSQL in production; use MySQL instead."
exomind forget <card_id>

# Tracked work threads & session continuity
exomind threads
exomind thread close "Billing" --note "Webhook retries shipped and verified"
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
exomind update --check
exomind rollback --list
```

### Exposed MCP Tools (12 — `stdio` & Streamable HTTP)

| Tool | Purpose |
| --- | --- |
| `exomind_context` | **New in `v0.6.0`:** Compiled, secret-redacted workspace bundle (rules, core, goals, threads, recent sessions, top cards) in 1 call |
| `exomind_session_end` | **New in `v0.6.0`:** Record structured session handoff, rules, threads, decisions, and work receipt |
| `exomind_recall` | Budgeted hybrid FTS5 + semantic + temporal decay + causal PPR recall |
| `exomind_remember` | Store a memory card or pin an invariant rule (`force_rule=true`) |
| `exomind_status` | Inspect active workspace stats, rule counts, and tier breakdown |
| `exomind_list` | Filter active or superseded cards by tier |
| `exomind_supersede` | Replace an outdated rule or memory while preserving audit history |
| `exomind_forget` | Soft-archive a memory card |
| `exomind_threads` | List open, closed, or all tracked work threads |
| `exomind_thread_close` | Close a tracked thread with a resolution note |
| `exomind_audit` | Strictly read-only (`?mode=ro`) truth audit for drift, stale threads, and missing file refs |
| `exomind_doctor` | Deep health diagnostics (optional `fix=true` disabled automatically in remote/read-only mode) |

---

## Installation & Optional Extras

Requires **Python 3.11+** (Linux, macOS, or Windows PowerShell 5.1+). The core install is `<50 MB` (`numpy`, `pyyaml`, `tiktoken`, and Python stdlib SQLite FTS5).

```bash
# Core install
pip install exomind

# Optional extras
pip install "exomind[dense]"     # FAISS HNSW + BAAI/bge-m3 dense embeddings
pip install "exomind[nlp]"       # Stanza + zemberek-python morphological analyzers
pip install "exomind[research]"  # NetworkX, SciPy, Optuna, Statsmodels, plotting
pip install "exomind[all]"       # Full dense + NLP + research stack
```

---

## Verified Benchmarks & Honest Engineering Boundaries

Evaluated on an 80% `dialogue_id`-disjoint hold-out split (`N = 464` dialogues, `3,257` queries, 3 seeds, `B = 1000`). Full 5-arm ablation tables, Wilcoxon signed-rank tests, Holm-Bonferroni corrections, Bootstrap 95% CIs, and hardware logs live in [BENCHMARK_REPORT.md](https://github.com/cemyildizcy/exomind/blob/master/BENCHMARK_REPORT.md) and [paper/main.pdf](https://github.com/cemyildizcy/exomind/blob/master/paper/main.pdf).

| Metric | Verified Result | Exact Scope |
| --- | --- | --- |
| **FTS5 + Causal PPR Latency** | **`19.8 ms`** mean (`19.83 ms`) | Overall 80% hold-out ablation (`N = 464`, `3,257` queries, cached embeddings, `B = 1000`) |
| **Retrieval Gain vs. Semantic-Only** | **`+0.1876` MRR** (`0.8584` vs. `0.6708`) | Full Cognitive MCDM (Arm 4) vs. Semantic-Only (Arm 2), Wilcoxon `p_holm = 3.08e-55`, `r_rb = +0.896` |
| **Long-Horizon Token Compression** | **`94.77%` TCR** | LoCoMo long-horizon dialogues at `B = 1000` (`46.28%` pooled overall TCR at `B = 500` with `0.8567` MRR) |
| **Deterministic Rule-Lane Protection** | **`CR = 0.000`** (`ω = 5.0`) | Hard-pinned `RULE` lane (`B_rule <= 250`), write-time supersession, `0` budget/leakage violations across `116,553` logged rows |
| **Honest Limit — Frozen 7B–8B Local LLMs** | `62.64%` (`llama3:8b`) / `71.25%` (`qwen2.5:7b`) external CR | End-to-end `tr_rules` (`N = 40`, `-5.90 pp` pooled vs. Arm 4, `p_holm = 0.7055`): memory retrieval fixes context, not weak base model instruction-following |

**Publication Figures (`figures/`):**
- [fig1_ablation_mrr_recall.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig1_ablation_mrr_recall.png) — 5-Arm retrieval ablation (MRR & Recall@5)
- [fig2_rule_contradiction_cr.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig2_rule_contradiction_cr.png) — External Rule Contradiction Rate across Arms 1–5
- [fig3_pareto_budget_sensitivity.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig3_pareto_budget_sensitivity.png) — Token Budget Sensitivity & MRR–TCR Pareto frontier
- [fig4_explainable_mcdm_eta.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig4_explainable_mcdm_eta.png) — Explainable MCDM criterion attribution (`η_sem`, `η_temp`, `η_graph`)
- [fig5_ebbinghaus_consolidation_ppr.png](https://github.com/cemyildizcy/exomind/blob/master/figures/fig5_ebbinghaus_consolidation_ppr.png) — Ebbinghaus retention curves & sparse CSR PPR scaling

---

## Reproducibility & Architecture

Built originally as a TÜBİTAK 2209-A undergraduate research project, ExoMind stores memories in a three-tier causal store (`EPISODIC`, `SEMANTIC`, `RULE`) and scores strictly past cards (`t_i < t_q`) by combining lexical+semantic relevance (`C_sem`), wall-clock Ebbinghaus retention (`C_temp`), and sparse CSR Personalized PageRank over a causal concept graph (`C_graph`) inside a hard token budget (`L_used <= B`).

- **Reproduce all benchmarks:** `powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1` (Windows) or `bash scripts/reproduce_all.sh` (Linux/macOS).
- **Full paper sources:** [paper/main.pdf](https://github.com/cemyildizcy/exomind/blob/master/paper/main.pdf) · [paper/main.tex](https://github.com/cemyildizcy/exomind/blob/master/paper/main.tex) · [paper/manuscript_tr.md](https://github.com/cemyildizcy/exomind/blob/master/paper/manuscript_tr.md)

## Contributing, Security & Licensing

- **Contributing:** See [CONTRIBUTING.md](https://github.com/cemyildizcy/exomind/blob/master/CONTRIBUTING.md)
- **Security Policy:** See [SECURITY.md](https://github.com/cemyildizcy/exomind/blob/master/SECURITY.md)
- **Source Code:** MIT License ([LICENSE](https://github.com/cemyildizcy/exomind/blob/master/LICENSE))
- **Third-Party Evaluation Datasets:** Governed by upstream dataset licenses; see [DATA_LICENSE.md](https://github.com/cemyildizcy/exomind/blob/master/DATA_LICENSE.md)
