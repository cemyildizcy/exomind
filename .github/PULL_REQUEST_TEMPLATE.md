## Summary
Briefly explain what this PR changes and why.

## Changes
- [ ] Code changes in `src/exomind/`
- [ ] Unit / integration tests added or updated in `tests/`
- [ ] Documentation / `CHANGELOG.md` updated (if user-facing)

## Verification
- [ ] `pytest -q` passes locally (Linux/macOS/Windows)
- [ ] No new heavy core runtime dependencies added (`pyproject.toml`)
- [ ] Plain Markdown + SQLite local-first invariants preserved (`CR = 0.000`; `B_rule <= 250` is the benchmark/paper invariant in `gating/`, `pipeline.py`, `scripts/` — the product rule lane is configurable via `rule_lane_tokens`, default unlimited)
- [ ] No secrets, personal paths, or unredacted tokens in diff
