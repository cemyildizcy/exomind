# Contributing to ExoMind

Thanks for your interest in contributing to **ExoMind**. Bug reports, documentation improvements, mobile/agent integration guides, and pull requests are welcome.

## Development Setup

ExoMind requires **Python 3.11+**.

```bash
git clone https://github.com/cemyildizcy/exomind.git
cd exomind
python -m venv .venv
```

Activate your virtual environment:
- **Linux / macOS:** `source .venv/bin/activate`
- **Windows (PowerShell 5.1+):** `.venv\Scripts\Activate.ps1`

Install in editable mode with test dependencies:

```bash
pip install -e ".[dev]"
pytest -q
```

## Core Engineering Invariants

Please keep these constraints in mind before opening a PR:

1. **Zero new core runtime dependencies:** Core `exomind` must remain `<50 MB` and depend only on `numpy`, `pyyaml`, `tiktoken`, and the Python 3.11+ standard library. Heavy ML/NLP packages belong in optional extras (`[dense]`, `[nlp]`, `[research]`).
2. **Plain Markdown is the source of truth:** SQLite FTS5 (`memory.sqlite`) is a rebuildable local index. Never store irrecoverable user memory exclusively in binary state.
3. **Strict cross-platform support:** All CLI commands, hooks, and tests must pass on both Linux (`ubuntu-latest`) and Windows (`windows-latest`, including PowerShell 5.1 where `&&` is unsupported).
4. **Backward compatibility:** Preserve existing `.exomind/` workspace schemas and keep existing CLI commands and flags backward-compatible.
5. **Security & privacy:** Never commit secrets, personal local paths, or outbound telemetry. Any remote HTTP/MCP changes must preserve loopback defaults, token auth, rate limiting, and secret redaction.

## Submitting a Pull Request

1. Fork the repository and create a focused feature or fix branch.
2. Add or update unit tests under `tests/` covering your change.
3. Run `pytest -q` locally and confirm all tests pass.
4. Open a concise PR explaining **what changed**, **why**, and **how you verified it**.
