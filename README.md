# ExoMind

**Say it once, and your AI agent remembers.**

[![PyPI version](https://img.shields.io/pypi/v/exomind?label=PyPI&color=2F5BFF)](https://pypi.org/project/exomind/)
[![CI](https://github.com/cemyildizcy/exomind/actions/workflows/ci.yml/badge.svg)](https://github.com/cemyildizcy/exomind/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2F5BFF)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-E9A23B)](https://github.com/cemyildizcy/exomind/blob/master/LICENSE)

Every new chat starts from zero. You explain the project again, repeat the decisions again, and say where you left off again.

ExoMind gives Claude Code, Codex, Cursor and other agents one shared memory. It keeps your rules, decisions and unfinished work as plain Markdown files on your own computer, and hands them to the agent when a chat starts. Free, open source, no account.

[![ExoMind film: three weeks later, in a new chat, the agent still knows how payments work](https://raw.githubusercontent.com/cemyildizcy/exomind/master/assets/exomind-recall.webp)](https://www.exomind.tr/?lang=en#film)

[Watch the one-minute film](https://www.exomind.tr/?lang=en#film) · [Website](https://www.exomind.tr) · [Documentation](https://www.exomind.tr/docs) · [Türkçe](https://www.exomind.tr/?lang=tr)

<!-- mcp-name: io.github.cemyildizcy/exomind -->

## Install

**Let your agent do it.** Paste this into Claude Code, Codex, Cursor or Antigravity:

```text
Read https://www.exomind.tr/setup.md and set up ExoMind for me.
```

It installs what is missing, asks a few questions and connects itself. Then open a new chat.

**Or run it yourself.** You need Python 3.11 or newer, on Linux, macOS or Windows:

```bash
uv tool install exomind                 # or: pip install exomind
cd your-project
exomind init --import-existing          # also reads CLAUDE.md, AGENTS.md and .cursorrules
exomind hooks install --auto --mcp      # finds your agents and connects them
exomind doctor                          # checks that everything works
```

## What changes

| You | Your agent |
| --- | --- |
| "We're taking payments with Stripe, and the design stays simple." | Saves the decision. |
| Three weeks later, in a new chat: "How are we handling payments?" | "With Stripe. You also wanted the design to stay simple." |
| "Where were we?" | Lists what is done and what comes next. |
| Switch from Claude Code to Codex | Same memory, same rules. |

## Your memory is a folder

```text
.exomind/your-project/
├── Core.md            who you are and what the project is
├── Rules.md           what the agent must always follow
├── Goals.md           what you are working towards
├── Threads.md         work that is still open
├── Last-Session.md    where you left off
├── cards/             one small Markdown file per memory
└── memory.sqlite      a search index that can be rebuilt from the files
```

Open it, edit it, commit it, delete it. The Markdown is the source of truth.

## How it works

1. **When a chat starts**, a hook gives the agent your rules, goals, open work and last session.
2. **While you work**, the agent looks up related memories within a fixed token budget. New decisions become cards. When a decision changes, ExoMind replaces the old one automatically if the contradiction is clear: between English rules, and between Turkish rules or memories ("Stripe'tan vazgeçtik, iyzico kullanacağız"). When it is not sure, it keeps both, reports a possible conflict, and the agent settles it with `exomind supersede`.
3. **When a chat ends**, a short handoff is saved for the next one, in whichever agent you open.

Rules have their own lane: every active rule is delivered in full by default, so it does not compete with other memories for space. Search combines SQLite full-text search, how recent a memory is, and how memories are linked. The core package needs no server, no Docker and no external database.

## Works with

| | Connection |
| --- | --- |
| Claude Code, Codex, Cursor, OpenCode, Hermes, Antigravity | `exomind hooks install --auto --mcp` |
| Any other MCP client | local `stdio` server with 13 tools |
| Claude, ChatGPT and Gemini on your phone | [extra setup](https://github.com/cemyildizcy/exomind/blob/master/docs/mobile.md) with your own HTTPS address, or a file export |

[All commands and MCP tools](https://github.com/cemyildizcy/exomind/blob/master/docs/cli.md)

## Measured, with limits

Tested on a hold-out split of 464 dialogues and 3,257 queries, with 3 seeds and a budget of 1,000 tokens.

| | Result |
| --- | --- |
| Ranking quality compared with semantic search alone | MRR `0.8584` vs. `0.6708` |
| Tokens saved on long conversations (LoCoMo) | `94.77%` |
| Search time in the benchmark, with cached embeddings | `19.8 ms` on average |

What it does not fix: a small model can still ignore a rule it was given. With frozen 7B to 8B local models, answers contradicted the rules in `62.64%` to `71.25%` of our test cases, and the improvement there was not statistically significant. ExoMind puts the right context in front of the model. Following it is up to the model.

Method, ablations and confidence intervals: [scope of each number](https://github.com/cemyildizcy/exomind/blob/master/docs/benchmarks.md) · [benchmark report](https://github.com/cemyildizcy/exomind/blob/master/BENCHMARK_REPORT.md) · [paper](https://github.com/cemyildizcy/exomind/blob/master/paper/main.pdf). To reproduce them, run `scripts/reproduce_all.sh` or `scripts/reproduce_all.ps1`.

## Stability

ExoMind follows [Semantic Versioning](https://semver.org). Within `1.x`, the commands, MCP tools, HTTP API and vault format stay compatible. Vaults written by `0.3` or later are backed up and migrated. Every release is tested on Linux, Windows and macOS.

The Python import API, the exact wording of command output and the `[research]` extra are not covered.

```bash
exomind update --yes                    # upgrade

exomind hooks uninstall --mcp           # remove the hooks and MCP entries
uv tool uninstall exomind               # then the package; your .exomind folder stays
```

If you installed the global bridge, also run `exomind bridge uninstall`.

<details>
<summary>Optional extras</summary>

```bash
pip install "exomind[dense]"     # FAISS and BAAI/bge-m3 embeddings
pip install "exomind[nlp]"       # Turkish and multilingual word analysis
pip install "exomind[research]"  # everything needed to rerun the benchmarks
pip install "exomind[all]"
```

</details>

## Contributing

Questions and ideas are welcome in [Discussions](https://github.com/cemyildizcy/exomind/discussions), bugs in [Issues](https://github.com/cemyildizcy/exomind/issues). Start with [CONTRIBUTING.md](https://github.com/cemyildizcy/exomind/blob/master/CONTRIBUTING.md). Please report vulnerabilities privately, as described in [SECURITY.md](https://github.com/cemyildizcy/exomind/blob/master/SECURITY.md).

ExoMind began as an undergraduate research project by [Cem Yıldız](https://github.com/cemyildizcy) at Eskişehir Osmangazi University. If it saves you from explaining your project one more time, a star helps other people find it.

[Changelog](https://github.com/cemyildizcy/exomind/blob/master/CHANGELOG.md) · [MIT License](https://github.com/cemyildizcy/exomind/blob/master/LICENSE) · [Dataset licenses](https://github.com/cemyildizcy/exomind/blob/master/DATA_LICENSE.md)
