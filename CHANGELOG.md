# Changelog

All notable changes to **ExoMind** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.6] - 2026-12-24

Security release. Please update, above all if you open repositories you do not know or run `exomind serve`.

### Security
- **A repository can no longer choose what ExoMind runs or where it writes.** `exomind doctor` checks agent configs
  without starting the commands written in them. `exomind rollback`, `export_path` in `profile.yaml` and the active
  project name are limited to the project. Notes, cards and memory files that lead out of the project through a link are
  not read.
- **`exomind serve` without a token accepts requests only from your own machine's address.** It checks `Host` and `Origin`
  and wants a JSON content type, so a web page in your browser can no longer write to or read your memory.
- **Secrets in automatically captured session text are redacted before they are stored.** Redaction also covers names
  such as `GITHUB_TOKEN`, `JWT_SECRET` and `openaiApiKey`, JWTs, Slack app tokens and PGP private keys.

### Fixed
- **Two agents can no longer overwrite each other when the memory is busy.** After the wait ran out, a write went on
  without the lock. Now nothing is written and you get an error. A session handoff that could not be stored is kept in
  `session-state/pending/`; it is not replayed automatically.
- **Installing hooks no longer wipes a config it cannot read.** A file with a UTF-8 BOM keeps its other entries, and an
  invalid file is left untouched with an error that names it. This covers JSON configs and Codex `config.toml`.
- One `exomind doctor` call in a long-running server no longer shortens all later lock waits.
- Hooks no longer wait for the lock when no Markdown file changed.

### Changed
- `exomind hook session-end` run by hand exits with 1 when the memory is busy. Hooks started by an agent still exit with 0.
- A `cards` folder linked to a place outside the project is refused. Link the whole `.exomind` folder instead.
- An `export_path` outside the project is refused with a message. Set `EXOMIND_EXPORT_PATH` to export elsewhere.

## [1.0.5] - 2026-12-22

### Fixed
- **A rule about something else no longer switches off a valid rule.** Rules in a shared domain (database, language,
  format, framework, ...) replaced each other without a look at what they apply to: "Always use SQLite for the mobile
  app" deactivated "Always use PostgreSQL for the billing service". Now a rule is replaced only when both apply to the
  same thing. A different or narrower scope is reported as a possible conflict, and both stay active.
- "Never use MongoDB" and "Always use PostgreSQL" agree with each other, so neither replaces the other. The same goes for
  tools that can be used together, such as React and FastAPI.
- **`exomind import` never replaces a stored memory.** An old line in `CLAUDE.md` could switch off your current decision,
  because an import looked like something you had just said. Contradictions are now listed after the import and both stay
  active. A line that a newer memory already replaced is not brought back.
- "Never use X." at the end of a sentence was stored as both forbidden and required.
- A temporary, path-scoped or assistant-written rule no longer replaces a general rule of the user.

### Added
- `exomind import --json` returns `conflicts` and `skipped_replaced`.

To look for rules that an earlier version switched off by mistake, run `exomind list --inactive`. To bring one back, save
its text again with `exomind remember --rule "<text>"`.

## [1.0.4] - 2026-12-22

### Fixed
- **A changed Turkish decision now replaces the old one.** After "Ödemeleri her zaman Stripe ile al", the rule
  "Ödemeleri artık Stripe ile alma, iyzico kullan" left both active, because Turkish puts the negation inside the verb.
  These shapes are now understood: "X ile alma", "X kullanmıyoruz", "X'ten vazgeçtik", "X'i bıraktık", "X yerine Y" and
  "X'ten Y'ye geçtik". The language chosen in `exomind init` does not matter.
- **This also works for normal memories.** After "Ödemelerde Stripe'tan vazgeçtik, iyzico kullanacağız", the question
  "Ödemeyi nasıl yapıyorduk?" is answered with iyzico. Before, the old Stripe card came first. The old card is archived
  with a pointer to its successor, not deleted (`exomind list --inactive`).

### Changed
- `exomind remember` can report `superseded_card_ids` and `possible_conflict_card_ids` for normal memories too, not only
  for rules. An older text is replaced only when both are about the same subject, tool and action. A narrower scope, a
  second instruction or an unknown word is reported as a possible conflict, and both stay active. A normal memory never
  replaces a pinned rule, and an assistant's remark never replaces the user's decision.

## [1.0.3] - 2026-12-22

### Fixed
- **Text with non-English letters is stored correctly on Windows.** When an agent such as Codex started the MCP server
  without `PYTHONUTF8`, the server read its input with the Windows code page: "Ödeme" was saved as "Ã–deme", and later
  questions could not find it. Input is now always read as UTF-8, as the protocol requires. Hooks and the CLI were not
  affected.
- `Content-Length` framed messages with non-English text no longer lose their place. The length is counted in bytes.

### Changed
- The README no longer says that every newer rule replaces the one it contradicts. That happens automatically for clear
  English rules. In other cases the agent uses `exomind supersede`.

If older cards show text like "Ã¶": ask your agent to save them again with `exomind supersede`.

## [1.0.2] - 2026-12-22

### Fixed
- **Short questions about a stored decision are answered from memory.** After "We're taking payments with Stripe", the
  question "how are we handling payments?" recalled nothing: the automatic recall counted "how" and "handling" as topics,
  so "payments" was only one word out of three. English question and helper words no longer count.
- **Turkish questions match across suffixes.** "ödemeyi nasıl yapıyorduk?" finds "Ödemeleri Stripe ile alacağız", and
  "kardeşime ne alsam?" finds "Kardeşimin doğum günü". Two forms of one word match when they share a stem of at least four
  letters and both endings are real Turkish suffixes, so "soru" (question) and "sorun" (problem) stay apart.
- Found while preparing the product film: its questions are now part of the test suite, next to prompts that must stay
  silent.

### Changed
- The README now starts with what ExoMind does and how to install it. The phone setup, the command reference and the
  scope of each benchmark number moved to `docs/`.

## [1.0.1] - 2026-12-22

### Fixed
- **An upgrade no longer puts one machine's paths into configs that you sync.** The migration re-wires the installed
  hooks and MCP entries. When `exomind` was not on the PATH of that shell (a plain `ssh host command`, a cron job), it
  replaced the portable `exomind` command with the absolute path of the local Python, for example in
  `.cursor/mcp.json` and `.hermes/exomind-hooks.yaml`. In a vault synced with Git this broke the hooks on every other
  machine. A config that calls plain `exomind` now stays that way. Configs with an absolute path are still refreshed.

If 1.0.0 already changed your configs: run `exomind hooks install --auto --mcp` in a normal terminal, where
`exomind --version` works, and commit the result.

### Added
- Each release is registered in the official MCP Registry as `io.github.cemyildizcy/exomind`.

## [1.0.0] - 2026-12-21

First stable release. The CLI, MCP tools, HTTP API and vault format now follow Semantic Versioning (see
"Stability, Upgrades & Uninstall" in the README). Nothing has to be changed by hand when upgrading from 0.7.x.

### Fixed
- **Agents that finish at the same time no longer erase each other's memory.** `Last-Session.md`, `Threads.md`,
  `Rules.md` and `profile.yaml` were updated by read-modify-write without a lock, so the last writer won. When 8
  `session-end` calls ran in parallel, 0.7.5 lost 1 to 6 of the 8 handoffs in each of three runs, without any
  error; 1.0.0 lost none. All vault writers
  (CLI, hooks, MCP, HTTP) now share one operating-system file lock per vault. It is released by the kernel when a
  process dies, so a crash cannot leave a stale lock.
- **A memory that was recalled twice can be forgotten, replaced or re-tiered again.** `forget`, `supersede` and
  `retier` stopped with "Refusing to overwrite", the memory came back at the next sync, and every sync could add
  another copy of it. Vaults already in this state work again after the upgrade.
- **The first index of a large vault is much faster** and no longer makes other writers fail with "database is
  locked" (2,500 notes: 47 s before, 5 s now).
- **A crash or a full disk cannot leave a half-written memory file.** Cards, rules, threads, handoffs and the
  profile are written to a temporary file and swapped in.
- **A damaged search index is explained.** `memory.sqlite` damage printed a Python traceback. The CLI and MCP now
  say that the memories are safe in Markdown and that `exomind doctor --fix` rebuilds the index. File errors (full
  disk, missing permission) are reported in one line too.

### Security
- **Everything returned by `exomind serve` is redacted.** Only the context bundle was; `recall` and `list` sent
  stored API keys to the phone app as they were. `redact=false` is accepted but has no effect over HTTP. Local CLI
  and `stdio` MCP output is unchanged.
- Redaction also covers Stripe, AWS, GitLab, npm, PyPI and Hugging Face tokens, PEM private keys, and passwords in
  connection URLs.
- The rate limiter forgets idle clients, so many different addresses cannot grow its memory without limit.

### Changed
- `recall` is faster on small and medium vaults: it used to open and commit the database once per returned card.
  A recall can also no longer bring back a card that another agent forgot at the same moment.

### Added
- CI on macOS and on Python 3.13 and 3.14, and a smoke test that installs the built wheel with core dependencies
  only. A release is published only when all of it passes and the tag matches the package version.
- Uninstall steps and the stability promise in the README.

## [0.7.5] - 2026-12-21

Findings from a natural-use E2E: real everyday Turkish prompts against a real 78-card vault, as a user types
them, not as tests phrase them.

### Fixed
- **Everyday prompts no longer pull unrelated cards into the chat.** "kanka exomindte sürekli sorunlar
  çıkıyor analiz et" injected an exam-analysis card, and "uçtan uca test etmeni istiyorum, hook'lar düzgün
  çalışıyor mu" injected a rover field-test card.
  - A prefix match now counts only when the leftover is a real Turkish/English inflection: `vize`~`vizesi`,
    `analiz`~`analizi` and `hook`~`hooks` match, but `soru`~`sorunlar` (question vs problems) does not.
  - Present-continuous verbs ("istiyorum", "çalışıyor") and verbal nouns of common verbs ("etmeni",
    "yapmanı") are not topic words, and neither are "uçtan uca", "sürekli", "tamamen" or "sadece".
  - Turkish apostrophe suffixes are dropped ("hook'lar" -> "hook").
  - Compiled knowledge notes no longer match through their storage path: every note lives under
    `.exomind/<project>/knowledge/`, so the word "exomind" in a prompt used to match all of them.
  - Real topics still recall: "rover'da gps ne durumda", "vize sınavım ne zaman", "son durum nedir tez
    danışmanı ile".
- **Asking your AI "is there an update? then update" works right after a release.** `exomind update` read a
  24-hour cache, so for a day after a release it answered "up to date". An explicit `exomind update` now always
  asks PyPI. The cache remains for passive hook notices. A cached "latest" older than the running version is
  treated as stale (it used to show `current=0.7.4 | latest=0.7.3`). When offline, the command falls back to a
  cached "update available", never to "up to date".

- **Your AI no longer tells you about its own bookkeeping.** After a memory write, the Stop gate asked the
  agent for a handoff, and the agent's last message became "Devir kaydı yazıldı." in place of its real answer.
  Test users had added a rule just to stop it. The gate now says the handoff is silent background work. The
  first-message "Memory hygiene" notice is marked agent-only, so the AI does not ask the user to run maintenance
  commands.
- **Notes are found through Turkish plurals.** "akşam çalışma saatleri" missed a note that said "Çalışma saati:
  her gün 21:00-23:00", so the AI answered "no exact time in memory". Vault-note search now also tries the
  Turkish stem (`saatleri` -> `saat*`).

## [0.7.4] - 2026-12-21

### Upgrading from 0.7.3 on Windows (pip installs)
The 0.7.3 updater replaces the package from inside `exomind.exe`, which Windows keeps locked, so on a **pip**
install `exomind update --yes` fails with WinError 32 and leaves exomind uninstalled (reproduced). Upgrade once
with the interpreter instead; this works even while agents and the MCP server are running:

```powershell
python -m pip install -U exomind
exomind update --yes   # migrates the workspace
```

The same `python -m pip install -U exomind` repairs an install that a 0.7.3 update already broke. uv tool
installs (`uv tool install exomind`) are not affected. From 0.7.4 on, `exomind update --yes` is safe on every
installer.

### Fixed
- **`exomind update` no longer reports a false success (U1, high).** Right after a release, `pip install
  --upgrade exomind` could resolve the previous version from a stale index/CDN cache and exit 0 as a no-op;
  ExoMind then printed "Upgraded exomind to X" and ran the migration under the old code. Now:
  - every installer pins the target: `pip install --upgrade exomind==X`, `uv pip install --python <tool env python> exomind==X`,
    `pipx runpip exomind install --upgrade exomind==X`, and the `uv pip` fallback (never `--force`, see below);
  - after the installer exits, a fresh process of the upgraded environment's own interpreter verifies the
    installed version (`importlib.metadata`);
  - on a mismatch or a stale-index error it retries once with the cache bypassed (`--no-cache-dir` /
    `--refresh`), then returns `status=failed` with the installed vs expected
    version and the exact manual command;
  - "Upgraded" is printed, and the post-upgrade migration runs (in the new package), only after verification;
  - on Windows, a locked `exomind.exe` (running MCP server or hook) gets a clear "close your agents and retry"
    message.
- **Upgrades never break the install (gate B1/B2).**
  - Never rebuild the tool env. uv tool installs are upgraded in place with `uv pip install --python <tool env
    python> --upgrade exomind[extras]==X` (extras read from `uv-receipt.toml`; `--with` packages stay because
    the env is kept), and pipx uses `pipx runpip exomind install --upgrade exomind==X`. Both `uv tool install
    --force` and a plain pinned `uv tool install exomind==X` recreate the env: with an MCP server holding
    `Scripts\python.exe`, uv deleted `site-packages`, failed on the locked Scripts dir (os error 5), and the
    rollback could not run either. The receipt stays unpinned, so a later `uv tool upgrade` keeps working.
  - The installer is detected from `uv-receipt.toml` / `pipx_metadata.json` in the running env, not from the
    path. The Windows default uv tool dir (`%APPDATA%\uv\data\tools`) and a custom `UV_TOOL_DIR` were
    detected as pip, so the update ran `python -m pip` in a pip-less env and failed. A pip-less plain venv
    now uses `uv pip` when `uv` is on PATH.
  - On Windows, when running from the environment's own `exomind.exe` (pip, uv tool or pipx), the package is
    never replaced in-process. That process locks `Scripts\exomind.exe`, so pip uninstalled the old
    version and then hit WinError 32.
  - Instead, `exomind update` schedules a detached stdlib helper on the base interpreter. The helper waits for
    the parent to exit, checks the exe is free, runs the pinned install (plus one cache-bypass retry), verifies
    the version in a fresh process, and runs `--migrate-only` with the new package.
  - The parent exits 0 with `status=scheduled`. Each step is logged to `.exomind/update.log`.
  - If the upgrade cannot be verified, the helper reinstalls the previous version (a downloaded wheel is
    used when available) and logs a clear "close your agents and run `exomind update --yes` again"
    message. `exomind doctor` reports the last background update failure.
  - Verified on real Windows sandboxes, each with a live `exomind.exe mcp` server holding the launcher open
    (as Claude Code / Codex do): a pip venv and an isolated uv tool, both 0.7.2 with this updater overlaid,
    both end at a working, verified 0.7.3 with the workspace migrated. With an unreachable index the install
    stays intact, still imports and doctor passes.
  - Subprocess output is decoded as UTF-8 (cp1254 garbled uv output, so lock markers never matched), and the
    lock markers now include `os error 5/32`. The version probe and the post-upgrade migration always use the
    upgraded environment's interpreter, never a PATH lookup of `exomind`.
- **`exomind doctor` / `audit` no longer flood a synced vault with false "missing file" warnings.** A vault
  synced between a Linux VPS and Windows carries `/home/<user>/...` refs on Windows (and `C:\Users\...` refs
  on Linux). They were joined onto the vault root and reported as missing (30 warnings on a real vault). Now
  another machine's home path is remapped onto this machine's home and checked there, and skipped when it
  cannot be verified. Missing refs of one receipt are grouped into a single finding.
- **Test suite is isolated from the agent shell.** Run inside Claude Code, `EXOMIND_SESSION_ID` leaked into
  the tests and bound CLI closeouts to the developer's live session (1 failure). `tests/conftest.py` clears
  harness variables per test.
- **Repository line endings normalized to LF** (`.gitattributes`); mixed CRLF/LF made every Windows edit a
  whole-file diff.
- **Imperative acks inject nothing (U2).** "Evet, düzelt" injected an unrelated card. "düzelt" counted as a
  topic word, and v0.7.3's single-keyword prefix pass matched it against "düzeltme" in that card. Bare
  imperatives (düzelt, hallet, güncelle, tamamla, fix, run, proceed, ...) are now ack words. ("geç" stays a topic word: it also means "late".) "evet düzelt",
  "tamam yap", "olur devam", "ok fix it" inject nothing, and they never overwrite the last real topic's anchor.

## [0.7.3] - 2026-12-21

v0.7.2 ported AvenoxBeyin v3.29.0 hook behaviour in "8 pillars". An independent review and a fresh-PC end-to-end
test (PyPI 0.7.2, real Claude Code) showed that several pillars made memory worse than v0.7.0: real questions
lost their recall and sessions stopped leaving a trace. 0.7.3 keeps what matches AvenoxBeyin's working behaviour
and fixes the rest. The guiding goals: real questions always get relevant recall; every meaningful session
leaves a trace; rules are never silently cut; noise is filtered only when a prompt is truly topicless.

### Pillar decisions (keep / fix / revert)

| Pillar (v0.7.2) | Decision | What 0.7.3 does |
| --- | --- | --- |
| 1. Strict prompt gating, continuity routing, topicless/deictic abstention, overlap gate | **Fix** | Only a continuity prompt with no topic ("nerede kaldık?") is routed to handoff-only. Continuity plus a topic ("Docker konusunda ne yaptık?") gets the handoff and normal recall (F1). The overlap gate is Turkish-inflection aware: question particles and request words are stripped; card `concept_roots` and buffer-vowel suffixes match; a card that is both an FTS hit and scored well by MCDM passes with one shared term when that term covers half the topic (F3/E2). The 20-minute topic anchor is now read: "bunu yap"/"devam et" re-inject the anchored cards (F4). Precision is unchanged (unrelated cards are still filtered). |
| 2. Passive SessionEnd non-pollution + 7-day missing-receipt notice | **Fix** (v0.7.0 capture restored) | A passive SessionEnd records a handoff again when the transcript has a real exchange, or when the session stored memory through MCP or the shell. Greeting/ack-only, opted-out, unattended and already-receipted sessions are still skipped (F2/E3). Missing-receipt notice is kept. |
| 3. Antigravity deferred notices, step-indexed non-human turns, own handoff card | **Keep** | The final output now respects the 9,500-char ceiling, including prepended notices (L2). |
| 4. Shell-edit detection at Stop, receipt closes gate, deferred reminder mode | **Keep** | The Stop gate also nudges once when memory was written without a receipt (E3). Session ids are quoted when needed. |
| 5. Project-scoped rules (`[kapsam: X]`, project `Kurallar.md`) | **Keep** | No change. |
| 6/7. PostToolUse hygiene, OpenCode 2.x, Hermes, Windows timeouts, BOM | **Keep + fix** | PreCompact on Claude Code/Codex returns `{}` (Claude Code rejected `hookSpecificOutput` for PreCompact on every compaction, E1). SessionEnd timeout is 10 s (Claude Code's default budget is 1.5 s, E8). The Claude PostToolUse matcher also sees ExoMind MCP memory writes. |
| 8. Global cross-project bridge | **Keep, strictly opt-in** | Never installed by `init`/`update`. Install now requires an ExoMind vault (F7). The rule lane is exempt from `--context-chars`, with an explicit "[+N more rules]" pointer (F6). Session ids are quoted (L1). The CLI hints use valid argv order (`exomind --dir <vault> receipt --project <slug>`). |

### Fixed
- **Rule auto-supersede (F13, high):** sharing one target term with opposite polarity (e.g. "gemini" in an agy
  privacy rule vs. an Antigravity Gemini-Neon routing rule) no longer deactivates an unrelated rule. Auto-supersede
  now needs the same subject: subject-word Jaccard >= 0.3, or the same canonical bucket. Weak overlaps are reported as
  `[possible conflict] <id> stays active ... exomind supersede <id>` (`possible_conflict_card_ids` in JSON/MCP).
- **SessionStart Goals (E4):** open items from `Goals.md` are injected as "Active Goals".
- **Live handoff threads (E5):** a handoff's frozen `Open:` items are re-checked against `Threads.md` at injection;
  threads closed since then show as `Closed since:`.
- **No duplicate handoff (E6):** a continuity first prompt does not repeat the handoff SessionStart already injected
  (reset on compaction).
- **Previous handoff (E7):** SessionStart also shows the previous handoff compactly, so a trivial closeout no longer
  hides the meaningful one. The protocol text says handoffs are for meaningful work only.
- **Labels/sources (E9):** `exomind supersede` prints "New semantic card:" for non-rule cards. Local stdio MCP
  writes are tagged `source=agent-mcp`.
- **Last-Session titles (L3):** "ExoMind v0.7.2 ..." no longer becomes "ExoMind v0".
- **`exomind doctor`** runs a hook-output schema probe for every event x claude/codex/antigravity.

### Gate review + E2E re-run fixes (G1-G8, N1-N9)
- **Passive handoffs carry real content:** small talk ("selam nasılsın", "iyiyim sağol", "thanks, see you") and
  recap-only sessions ("nerede kalmıştık, açık konular neler?") no longer write handoffs. Titles come from the
  user's topic words (never greetings or the user's name). Decision sentences ("HiveMQ Cloud kullanacağız",
  "we decided ...") are stored as `Decision:`. The summary pairs the user's ask with the answer. Refs come only
  from the session's own edits (no Read/Grep paths, no other session's files, no abs/rel duplicates) (G1/G5/N2/N6).
- **One handoff per session:** SessionStart exports `EXOMIND_SESSION_ID` (via `CLAUDE_ENV_FILE`) and writes a
  current-session pointer. `exomind hook session-end` / `exomind receipt` without `--session-id` bind to the live
  session, so the passive SessionEnd dedupes. `exomind audit` reports `duplicate_session_handoff` (N1).
- **Recall:** temporal/function words and the user/agent names never make a continuity prompt topical ("dün akşam
  ne yaptık" is handoff-only) (G2). The top-ranked FTS hit needs one >= 4-char shared word on short questions.
  4-char concept roots are allowed, all-caps acronyms (CAN) survive stopwords, and a prefix FTS pass finds
  inflected single keywords ("vize" -> "vizesi") (G4/N3). The topic anchor follows the latest concrete turn and
  never repeats cards still in context (G3). Empty/template vault notes are not injected (N9).
- **SessionStart:** a memory-writes-only handoff stays compact and the last meaningful handoff keeps the full
  slot (G6). The goals sub-budget fits three full goals (N9).
- **Threads stay current:** `exomind receipt --thread "<Topic>: <state>"`, and `--decision` on session-end updates
  the matching open thread (N4).
- **Rules:** repeatable `exomind init --rule "<rule with ; inside>"` (N5). The rule-intent hint also catches
  "kalıcı olsun", "... deyip durma", "asla ... -ma/-me", "her zaman ... yap/ver/kullan", "always/never <verb>" (N7).
- **Stop gate:** the memory-write nudge fires at most once per session. MCP `exomind_session_end` /
  `exomind_receipt` and shell `exomind receipt` / `hook session-end` close the gate. Shell `exomind ...` commands
  reach PostToolUse through `if`-filtered Bash/PowerShell hook groups (N8). Prior-session "edited without
  receipt" notices honour recorded receipts (N6).
- **Performance:** recall loads its throwaway index in one SQLite transaction (G7). Hash embeddings are cached in
  the gitignored `session-state/embed-cache/`. Trivial or opt-out prompts skip the tokenizer load. Measured
  UserPromptSubmit at 600 cards, end to end as a hook process (interpreter start included): ~3.6-3.9 s before,
  ~1.0-1.5 s now on Windows; trivial prompts ~0.5 s. In-process repeat calls take ~0.3-0.6 s. What remains is
  interpreter start plus the one-time cl100k tokenizer load (~0.4 s each).
- The bridge header truncates on line boundaries (G8).

### Final gate fixes (B1-B3, S1-S5)
- **No cross-session receipts (B1):** CLI closeouts without `--session-id` bind to a live session only when
  exactly one session is live (env `EXOMIND_SESSION_ID` first). With parallel sessions nothing is guessed, so one
  session's receipt can never mark another as receipted and swallow its handoff. A harness SessionEnd marks
  its session ended. The exported `EXOMIND_SESSION_ID='<id>'` is a plain assignment, so Claude Code
  (>= 2.1.296) also passes it to PowerShell tool commands.
- **Inflected single keywords (B2):** prefix FTS hits that differ only by inflection ("vize" -> "vizesi",
  "vizem" -> "vizesi") are tracked separately (top 3). They are admitted for one- or two-keyword questions even
  when MCDM under-scores them or they fall outside the selected cards. They never feed the exact-FTS agreement
  rules (S4: "aralık ayı tatilleri", "sıcaklık kaç derece", "proje fikri ver" inject nothing). The one-shared-word
  relaxation for top FTS hits is limited to <= 2-term questions.
- **Transcript hygiene (B3):** only real user/assistant records are read. Non-turn records (`api-request-blob`,
  attachments), "Tool loaded." text next to tool results, and `<system-reminder>` envelopes never become
  handoff titles or summaries.
- **Receipts leave a trace (S1):** `exomind receipt` for a known session refreshes that session's Last-Session
  card. A decision updates the matching open thread. The Stop gate recommends `hook session-end ... --thread`.
- **One-turn lookups (S2):** a single question with no edits, decisions or memory writes writes no passive handoff.
- **Audit (S3):** two distinct harness session UUIDs are never reported as a duplicate handoff.
- **Shell hook patterns (S5):** Claude `if` patterns cover `exomind *` and the resolved CLI form (absolute
  path / `uvx exomind`).

### Re-gate fixes
- **Unbound closeouts never sweep parallel sessions (F1):** `exomind receipt`, `hook session-end` and MCP
  `exomind_session_end` without a resolvable session mark only `default`. With 2+ live sessions they never
  clear another live session's dirty state or touched list, so its passive handoff is kept. The MCP tool's
  optional `session_id` is documented.
- Up to 3 exact FTS hits outside MCDM's selection are considered at large vault sizes, still through the
  overlap gate.
- The embedding cache is versioned (`hash-ngram-128-v1.db`) and pruned to active cards on `exomind sync` /
  `exomind compact` (hard cap 50k rows).
- Shell `if` patterns keep quoted paths that contain spaces.
- The live-session registry is updated under a short file lock.
- Suggestion sentences ("önerildi", "önerilir", "öneriyorum", "suggested") are not recorded as decisions.

### Release hygiene
- `NOTICE` with the upstream MIT notice for AvenoxBeyin v3.29.0, plus attribution headers in ported modules (F11).
- The PyPI publish workflow runs only after the full CI matrix (ubuntu/windows x py3.11/3.12) passes (F12).

## [0.7.2] - 2026-12-21

### Added
- **Global Cross-Project Lifecycle Bridge (`exomind.bridge`, `exomind bridge`, `exomind hooks install --global`):** Opt-in global bridge connecting external code repositories under configured `--project-root` directories to your ExoMind vault across Claude Code (`~/.claude/settings.json`), Codex (`~/.codex/hooks.json` + `[features] hooks = true`), Antigravity (`~/.gemini/config/hooks.json` + path-free `GEMINI.md` block), and OpenCode (`~/.config/opencode/plugins/exomind-bridge.js` + dynamic `exomind-bridge.json`). Creates numbered `0600` `.bak` backups before modifying global files, refuses overly broad roots (`/` / `$HOME` / vault itself) while allowing `vault.parent` (automatically skipping the vault and repos with local `.exomind/`), namespaces external sessions, and surfaces read-only health in `exomind doctor`.
- **Shell Edit Detection at `Stop` (`exomind.shell_edits`):** Bounded transcript tail scanner (`<= 2 MB`, `<= 200` commands, `<= 256` `os.stat` calls) for Claude (`Bash`/`PowerShell`) and Antigravity (`run_command`, including JSON-quoted and `<truncated N bytes>` prefixes) detecting workspace `.md` edits modified during command execution. `exomind receipt` now closes the Stop gate, `SessionStart` emits `session=<id>`, and Claude supports deferred `EXOMIND_RECEIPT_REMINDER=context`.
- **Project-Scoped Rules (`[kapsam: <proje>]` / `[scope: <proje>]` + Project `Kurallar.md`/`Rules.md`):** Filters other-project scoped rules at `SessionStart` and delivers matching project rules + `🏰 300-Projects/<proje>/Kurallar.md` (or `Rules.md`, clipped to 1200 chars) once per session on `UserPromptSubmit`.
- **Antigravity Deferred Post-Edit Notices & Step-Indexed Detection (`exomind.hooks`, `exomind.cli`):** Queues PostToolUse path-scoped rules and continuity hygiene warnings into `session-state/antigravity-notices/` with a stdlib-only `lstat()` fast-exit on mid-turn `PreInvocation`, upgrades non-human turn and `CHECKPOINT` compaction detection to bounded head+tail `step_index` parsing, wires `SessionStart` + `PreInvocation` + `PostToolUse` + `Stop`, and recovers the session's own handoff card (`· <sid[:8]>`) on compaction.

### Fixed
- **Strict Prompt Gating & Lexical Overlap (`exomind.hooks`):** Empty `SessionStart` queries no longer dump random semantic cards; Turkish/English first-person continuity prompts route cleanly to `Latest Session Handoff` + `Active Threads`; topicless/ack/meta-control/deictic prompts (e.g. `"kaldıgın yerden devam et limiti fulledim"`, `"bunu yap"`) abstain cleanly; candidate cards & vault hits require multi-term lexical overlap (`MIN_SHARED=2`, `COVERAGE_CAP=4`, `FLOOR=0.20`, long-paste `> 1500` chars `>= 4` rare terms) or exact hyphenated/dotted identifier match; supports `[nosave]`, Claude Desktop voice-call `<system-reminder>` stripping, output tag sanitization, and `HOOK_BUDGET = 3.8s`.
- **Passive `SessionEnd` Non-Pollution (`exomind.hooks`):** Passive harness `SessionEnd` events without explicit `--summary`/flags no longer fabricate `"SessionEnd checkpoint (...)"` cards in `Last-Session.md`, `daily/`, or `receipts/`; instead they finalize session state quietly and track 7-day unreceipted dirty sessions in `missing-receipts.json` (excluding unattended platforms).
- **Windows Timeouts, UTF-8 BOM Tolerance, OpenCode 2.x & Hermes Parity (`exomind.hooks`):** Uses `3s` for `SessionEnd` and `20s` (Windows) / `5s` (POSIX) for other hook events, adds `commandWindows` on Windows Codex path commands, tolerates UTF-8 BOM in hook JSON/stdin, emits PostToolUse context + OpenCode 2.x `setup(ctx)` in `.opencode/plugins/exomind.js`, and adds platform forwarding + 15-turn interactive receipt nudges in the Hermes plugin.

## [0.7.1] - 2026-12-21

### Fixed
- **Python 3.11 syntax compatibility (`exomind.hooks`):** Replaced a Python 3.12+ PEP 701 backslash inside an f-string expression in `render_rule_lane()` (`hooks.py`) that caused `SyntaxError` on Python 3.11 imports, and added a `tokenize`-based PEP 701 regression guard test across `src/exomind/` and `tests/` so Python 3.12 dev machines catch Python 3.11 f-string incompatibilities locally.

## [0.7.0] - 2026-12-21

### Fixed
- **Rule lane no longer starved by a 250-token cap (`exomind.hooks`, `exomind.onboarding`):** Session-start and pre-compact now inject every active rule in full, highest-priority/newest first, as a lane **on top of** the dynamic budget instead of carving 250 tokens out of it (a 28-rule vault previously surfaced only 2 rules). Product recall (`exomind recall`, MCP `exomind_recall`) pins rules in a separate lane so they never starve dynamic cards.
- **Hook output ceiling (`exomind.memory_policy`):** Total injected context stays under 9,500 characters (Codex: 8,000, plus its 10,000-byte cap). Overflow rules collapse into a compact index line and `[+N more rules: exomind list --tier rule]`; the Codex installer sets `additionalContextLimit: 0`.
- **Visible truncation:** Cut sections end with `[+N more lines truncated: <hint>]`; hooks return `truncated_sections` and `exomind status` shows the last injection.
- **Profile forward compatibility:** Unknown `profile.yaml` keys are preserved instead of raising `TypeError`; new keys are written only when set explicitly. ExoMind <= 0.6.5 still cannot load a profile that contains them, so upgrade every synced machine before setting `rule_lane_tokens` (`exomind doctor` warns).
- **Turkish thread titles:** Thread upsert/close match titles Turkish-aware (`LOBİ` == `lobi` == `LOBI`); near-duplicate titles (fuzzy ratio >= 0.85) are only reported as `similar_to` and never overwrite another thread; updates keep the previous State (and, on reopen, the previous Resolution) as a history line; reopening moves a closed thread back to Open Threads; section headings are matched exactly like `parse_threads`.
- **Git-synced vaults & cross-machine sync safety:** Session-start and pre-compact run an mtime-gated Markdown -> SQLite reconcile (`cards/` + `Rules.md`, skipped on merge-conflict markers), so rules pulled from another machine or hand-edited in `Rules.md` apply without `exomind sync`. New cards use collision-safe cross-machine IDs (`card_<turn_id>_<machine4><rand4>`) with overwrite protection, legacy collision re-keying, and monotonic multi-machine `recall()` ingestion. `Rules.md` reconciliation is now `cards/`-authoritative via a three-way view marker + snapshot check so stale, `git -X theirs`, or ExoMind <= 0.6.5 copies never deactivate or resurrect rules while genuine hand edits still apply cleanly.
- **Rules.md metadata:** Expiry and path scopes are written as indented `<!-- exomind: ... -->` comments under each bullet (ignored by older parsers); the Rules.md fallback is used only when SQLite has no rule rows and honours them.
- **Rule-reminder nagging:** The user-prompt notice fires only for imperative durable directives (≤ 300 chars) and tells agents to store facts with plain `exomind remember`.
- **Vault scan per hook:** The vault sync TTL is persisted in SQLite across hook processes, and an unchanged directory-mtime fingerprint skips the walk; the user-prompt hook skips full MCDM recall when the FTS5 gate finds nothing.

### Added
- **Rule-shape lint, retier & demote:** Status-shaped text (> 60 tokens, or > 100 for Turkish text; > 2 sentences, dates, versions, `durum`/`status`, `tamamlandı`, `PASS`, bullet lists) is stored as `SEMANTIC` (`rule_shape_demoted`) unless `--rule` is explicit (then a warning; `--force` silences it). New `exomind retier <id> --to semantic|rule`, `exomind demote <id>`, `exomind rules lint`, and MCP `exomind_retier` (13 tools). `doctor` lists offending rules with ready commands.
- **Expiring memories:** `exomind remember --expires YYYY-MM-DD | --ttl 7d`, MCP `expires_at`/`ttl`; expired cards are hidden from recall and session-start (`--show-expired` to include), listed by `audit`/`doctor`, and archived by `exomind compact --expired`.
- **`<private>` tags:** `<private>…</private>` spans are replaced with `[private]` in prompts, tool payloads, summaries, remembered text, receipts, threads, daily/journal/knowledge notes, the mobile inbox and the vault-note index before anything is persisted or indexed.
- **Path-scoped rules:** `exomind remember "<rule>" --paths "src/**/*.py,docs/*.md"` (MCP `paths`); injected once per session via post-tool or a prompt naming a matching file, never at session start.
- **Thread hygiene commands:** `exomind thread close --stale-days N | --match <glob> [--dry-run]`, `exomind compact --closed-days N`; hygiene notices name the exact fix command.
- **Configurable product rule lane:** `rule_lane_tokens` in `profile.yaml` (default unlimited), shared by hooks, recall, importer, export and doctor.

### Changed
- `exomind remember` prints the chosen tier and how to change it; `exomind status` shows the rule lane, MCP tool count and the last injection report.
- Codex `hooks.json` handlers for context-bearing events carry `additionalContextLimit: 0`.
- **Research invariant unchanged:** `B_rule <= 250` (`gating.budget.DEFAULT_MAX_RULE_TOKENS`, `BudgetConfig.budget_rule_cap`, `pipeline.py`, `scripts/`, `audits/`, `paper/`) and all benchmark results are untouched. No new runtime dependencies; no SQLite schema version bump (new data lives in card metadata and an additive `exomind_meta` table).

## [0.6.5] - 2026-12-19

### Added
- **Native Hermes Agent Plugin Installer (`exomind.hooks`):** `exomind hooks install --agent hermes` now writes portable `.hermes/exomind-hooks.yaml` and installs a portable NousResearch `hermes-agent` plugin (`~/.hermes/plugins/exomind/plugin.yaml` + `__init__.py` registering `pre_llm_call` and `on_session_finalize`).
- **Antigravity Subagent Suppression & Compaction Detection (`exomind.hooks`, `exomind.cli`):** Suppresses hooks on Antigravity subagent/non-human turns (empty `lastUserInput` or `PLANNER_RESPONSE` without `USER_INPUT` in `transcriptPath`) and detects `CHECKPOINT` compaction in `transcriptPath` to reset session dedupe and re-inject context.
- **Atomic State Writes (`exomind.hooks`):** Uses temp file + `fsync` + retried `os.replace` (handling Windows AV/indexer `WinError 5/32/33`) for session state and touched-file persistence.
- **Installer-Aware Self-Updater (`exomind.updater`):** `exomind update --yes` now detects `uv tool` and `pipx` installs (`detect_package_installer()`) and upgrades via `uv tool upgrade exomind` / `pipx upgrade exomind`, otherwise `python -m pip install --upgrade exomind` with an automatic `uv pip install --python <exe>` retry on `No module named pip`. The result JSON records `installer`, and the post-upgrade `--migrate-only` step prefers the `exomind` shim for uv/pipx installs.
- **Agent Update Protocol (`exomind.hooks`):** All rendered protocol templates (`AGENTS.md`, `CLAUDE.md`, `.agents/skills/exomind/SKILL.md`, `.cursor/rules/exomind.mdc`, EN + TR) now teach agents to run `exomind update --yes` and `exomind rollback`.

### Fixed
- **Cross-OS Portable Hook & MCP Resolution (`exomind.hooks`, `exomind.doctor`):** `resolve_exomind_command()` now returns portable `"exomind"` whenever `exomind` is on PATH (including `uv tool` / `pipx` shims) unless running from a project-local venv inside `base_dir`. Protocol Markdown (`AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `exomind.mdc`), MCP configs (`.mcp.json`, `.cursor/mcp.json`, `.codex/config.toml`), and OpenCode plugins (`.opencode/plugins/exomind.js`) now emit portable commands with zero hardcoded machine paths.
- **Antigravity 0-Indexed Lifecycle Fixes (`exomind.cli`, `exomind.hooks`):** Fast-exits on `invocationNum != 0` before loading SQLite, uses `executionNum > 0` for continuation Stop detection, adds `code_action` to `PostToolUse` matcher, and emits official `{"systemMessage": {"systemMessage": ...}}` instead of deprecated `ephemeralMessage`.
- **Vault-External Edit Suppression & Synthetic Prompt Filters (`exomind.hooks`):** `_normalize_touched_file()` ignores paths outside `base_dir` so external edits never mark the workspace dirty; expanded synthetic prompt filtering with `<local-command-caveat>`, `<command-name>`, `<local-command-stdout>`, `"Another Claude session sent a message:"`, and `"This is an app-generated request for a suggested next user message."`.

## [0.6.4] - 2026-12-19

### Added
- **Cross-Agent Hook Parity (`exomind.hooks`, `exomind.cli`):** Added `beyin-v3` parity across all supported agents, including the one-shot stop receipt gate, per-turn recall with abstention/deduplication, and harness-specific envelopes (including 10 KB Codex truncation and fail-open handling).
- **Native Antigravity & Codex Lifecycle Hooks (`exomind.hooks`, `exomind.cli`, `exomind.doctor`, `exomind.updater`):** Added native lifecycle hook installation, pre-invocation/turn handling, and doctor verification for Antigravity and Codex.
- **Interactive Agent Setup Wizard & Vault Defaults (`exomind.onboarding`, `exomind.prompts`, `exomind.cli`):** Added interactive in-chat setup wizard guidance with `<NameSurname>OS` / `~/Documents/<Name>OS` personal vault defaults, Codex `trust_level = "trusted"` guidance, and first-launch new-chat instructions.

### Changed
- **Zero-Terminal Desktop Prompts (`exomind.prompts`, `README.md`):** Pointed 3-line desktop setup prompts to `exomind.tr/setup.md` and `exomind.tr/kurulum.md` with offline fallback, instructing agents to auto-install missing `uv`, Python 3.12, and `exomind` and run all setup commands directly.

## [0.6.3] - 2026-12-18

### Added
- **Top-Level LLM Backend Exports (`exomind`):** Re-exported `OllamaLlamaCppBackend` and `HuggingFaceNF4Backend` via lazy exports in `exomind.__init__` / `__all__`.

### Fixed
- **Tier-Preserving `supersede_card` (`exomind.onboarding`):** Preserves the original card's memory tier when superseding (`RULE` -> `force_rule=True`, `SEMANTIC` -> `force_semantic=True`, `EPISODIC` -> classifier default without promoting to `RULE`), guards against self-deactivation on identical text, and only syncs `Rules.md` when a `RULE` card is involved.
- **UTF-8 BOM & `THREAD:` Metadata in `ingest_inbox` (`exomind.portable`):** Reads inbox files with `utf-8-sig` and strips leading `\ufeff` per line (fixing Windows PowerShell 5.1 BOM interference with `RULE:` prefixes). Parses optional pipe-separated `status=open|closed`, `owner=...`, and `next=...` / `next_step=...` metadata on `THREAD:` / `KONU:` items instead of leaving them in thread titles.
- **Exact Duplicate Rule Idempotency & Strict Parity (`exomind.onboarding`, `exomind.doctor`):** `ExoMindWorkspace.remember()` updates `last_access_ts_hours` (and `source` if provided) in place when an active `RULE` card matches the normalized text instead of inserting duplicate rows. `run_doctor()` enforces strict `len(md_rules) == len(db_rule_texts)` parity and reports duplicate rule counts; `sync_workspace()` deduplicates duplicate active DB rule rows (`superseded_by="duplicate_rule_dedup"`).
- **Interactive `exomind init` CLI Defaults (`exomind.onboarding`, `exomind.cli`):** `interactive_onboarding()` accepts optional `default_lang`, `default_obsidian`, `default_project`, `default_user`, and `default_agent` parameters (including `[E/h]` / `[Y/n]` when `default_obsidian=True`) and `_cmd_init` forwards passed CLI flags.

### Changed
- **Turkish Localization & Hygiene Polish:** Localized non-interactive `exomind init` fallback/summary lines for `--lang tr` (English unchanged); updated the Turkish Obsidian `Dashboard.md` link label to `[[knowledge/index|Bilgi Dizini]]`; ensured `.exomind/.gitignore` idempotently includes `session-touched.json`, `*.sqlite-wal`, and `*.sqlite-shm`.
- **Rule Token Parity (`exomind.importer`):** Included the `"- "` Markdown bullet prefix when counting rule tokens so `rule_tokens_used` aligns with `exomind doctor`.
- **Agent Detection, Path Quoting & Setup Prompts (`exomind.hooks`, `exomind.prompts`):** Added `"antigravity": "agy"` to `detect_workspace_agents()` PATH CLI discovery; always quoted full Python executable paths in `resolve_exomind_command()`; added `--non-interactive --import-existing` and `exomind audit` to desktop `build_setup_prompt()` templates.

## [0.6.2] - 2026-12-18

### Added
- **Incremental Vault & Knowledge Markdown FTS5 Recall (`exomind.vault_index`):**
  - Added `vault_docs` and `vault_docs_fts` (`tokenize='unicode61 remove_diacritics 2'`) SQLite FTS5 tables in `SQLiteFTSStore` with weighted BM25 scoring across path/title/headings/body/folded text.
  - Added `discover_vault_markdown_files`, `sync_vault_docs` (incremental `mtime_ns` + `size_bytes` skip so unchanged files are never re-read from disk, with in-place pruning of `.git`, `.exomind`, `node_modules`, `.venv`, build/cache artifacts, and `archive`/`arşiv`/`900-Archive` folders), and `search_vault_docs` with 15s TTL auto-sync.
  - Implemented `fold_turkish_ascii` (NFC/NFKD diacritic stripping plus Turkish `ç/ğ/ı/İ/ö/ş/ü/â/î/û` folding), EN/TR filler-word filtering, FTS5 prefix & Turkish inflection matching, and enhanced `_build_fts_query` for `cards_fts`.
  - Exposed `VaultDocHit` on `GateDecision.vault_hits` and wired `vault_notes` into `ExoMindWorkspace.recall()`, `sync_workspace()`, `exomind recall` (text + `--json`), MCP `exomind_recall` (and `/v1/recall`), `UserPromptSubmit` hook context, and the generated agent memory protocol.

### Fixed
- **Windows Backslash Regex Safety (`exomind.continuity`):** Replaced raw string replacement in `upsert_thread` and `close_thread` `pattern.sub(...)` calls with a lambda replacement so Windows paths containing `\U`, `\t`, `\n`, or `\x` never raise `re.error`.

## [0.6.1] - 2026-12-18

### Added
- **First-60-Second PLG Auto-Importer (`exomind import` & `exomind init --import-existing`):**
  - Automatically scans existing project instruction files (`CLAUDE.md`, `AGENTS.md`, `.cursorrules`, `.cursor/rules/*.mdc`, `.windsurfrules`, `.clinerules`, `.github/copilot-instructions.md`), stripping YAML frontmatter and ExoMind's own managed `<!-- exomind:hooks:start -->...<!-- exomind:hooks:end -->` blocks.
  - Classifies EN/TR constraint rules as pinned `RULE` cards (respecting the `<=250` token rule lane) and substantive context bullets as `SEMANTIC` cards with idempotent deduplication against active cards.
  - Computes exact raw instruction file tokens (`TiktokenCounter`) vs. ExoMind budgeted recall (`<=1,000` tok) and renders a shareable Unicode summary box with estimated per-turn token savings.
  - Prints a 1-line `exomind import` tip at the end of `exomind init` whenever existing instruction files are detected.
- **Shareable `exomind status` Summary Card:** Upgraded human CLI output of `exomind status` to a crisp Unicode summary card showing version, workspace slug, pinned rules (`CR=0.000`), semantic/episodic card breakdown, open threads, token budget (`1,000 tok / <=250 rule lane`), and `12 MCP tools` (while keeping `--json` 100% unchanged).
- **GitHub Community Templates:** Added `.github/ISSUE_TEMPLATE/bug_report.md`, `.github/ISSUE_TEMPLATE/feature_request.md`, and `.github/PULL_REQUEST_TEMPLATE.md`, and enabled GitHub Discussions.

## [0.6.0] - 2026-12-18

### Added
- **Self-Hosted Desktop-to-Mobile Bridge (`exomind serve`):** Pure Python stdlib `ThreadingHTTPServer` (zero new runtime dependencies) exposing:
  - **Streamable HTTP MCP (`/mcp`)** with single-request, batch, and notification (`202 Accepted`) JSON-RPC 2.0 support for Claude Mobile and Gemini Mobile.
  - **OpenAPI 3.1 REST API (`/openapi.json`, `/health`, `/v1/status`, `/v1/context`, `/v1/recall`, `/v1/remember`, `/v1/threads`, `/v1/threads/close`, `/v1/session-end`)** with `x-openai-isConsequential: false` for frictionless ChatGPT Mobile Custom GPT Actions.
  - **Single-User OAuth 2.1 + PKCE (`S256`) + Dynamic Client Registration** (`/.well-known/oauth-protected-resource`, `/.well-known/oauth-authorization-server`, `/oauth/register`, `/oauth/authorize`, `/oauth/token`) stored strictly in memory.
  - **Security & Hardening:** Loopback-only default (`127.0.0.1:8765`), mandatory Bearer token guard on non-loopback or `--public-url` binds, 64 KB request cap (`413`), per-IP token-bucket rate limiter (`429`), `--read-only` mode (`403`), host-path error sanitization, and `source="remote-http"` audit tagging.
- **Portable Context Export & Mobile Inbox Ingestion (`exomind export`, `exomind ingest`):**
  - Token-budgeted Markdown/JSON context bundles (`Rules.md`, `Core.md`, `Goals.md`, `Threads.md`, `Last-Session.md`, and ranked memory cards) with automatic regex secret redaction (`Bearer`, `sk-`, `ghp_`, `github_pat_`, `AIza`, `xox*`, generic key/secret pairs) and atomic writes.
  - Optional fail-open auto-export via `EXOMIND_EXPORT_PATH` or `profile.yaml` (`export_path`) during `exomind sync` and `exomind hook session-end` (ideal for zero-server Gemini Mobile Drive Skills).
  - Idempotent mobile inbox ingestion (`exomind ingest`) with SHA-256 deduplication and `RULE:`/`KURAL:` and `THREAD:`/`KONU:` prefix routing.
- **12-Tool Native MCP Server:** Added `exomind_context` (1-call compiled context bundle for mobile/remote clients) and `exomind_session_end` (structured session handoff tool), plus `RLock` thread safety, `remote_mode`, and `read_only` enforcement.
- **Copy-Paste Agent Setup Prompts (`exomind prompt`):** Generates EN/TR setup prompts for 9 desktop and mobile targets (`claude`, `codex`, `cursor`, `opencode`, `hermes`, `antigravity`, `chatgpt-mobile`, `gemini-mobile`, `claude-mobile`).
- **OSS Trust & CI Infrastructure:** Added GitHub Actions CI (`ubuntu-latest` & `windows-latest`, Python 3.11 & 3.12; 156 passing tests), `CHANGELOG.md`, `CONTRIBUTING.md`, and `SECURITY.md`.

### Changed
- Overhauled `README.md` with absolute GitHub asset/doc URLs for PyPI rendering, live CI and unversioned PyPI badges, zero-terminal paste-to-agent quickstart, desktop-to-mobile continuity workflows, and a competitive comparison table.
- Updated `pyproject.toml` and `server.json` to `0.6.0` with 12-tool MCP and remote/mobile metadata.
- Sanitized local paths and legacy branding across `audits/`, `BENCHMARK_REPORT.md`, and `DATA_LICENSE.md`, and removed duplicate workflow template clutter.

## [0.5.0] - 2026-12-17

### Added
- **6 Lifecycle Hooks:** Expanded agent lifecycle automation to `session-start`, `user-prompt`, `post-tool`, `pre-compact`, `stop`, and `session-end`, plus native Antigravity hook wiring.
- **Git-Sync-Safe Recall & Incremental Sync (`exomind sync`):** Reconciles Markdown `cards/` and `Rules.md` with SQLite FTS5 cleanly after `git pull`.
- **Optional Fail-Open Jev Integration:** Added `--jev` / `EXOMIND_JEV_ENABLED` hook for optional prompt-injection screening and reranking with fail-open fallback.

## [0.4.0] - 2026-12-16

### Added
- **Read-Only Truth Audit (`exomind audit` & `exomind_audit`):** Opens SQLite with `?mode=ro` to flag missing file references, stale threads, broken hook paths, and git drift without mutating state.
- **Deep Health Diagnostics (`exomind doctor`):** Validates schema version, live `stdio` MCP initialize+ping, hook probes, conflict markers, and the 250-token `Rules.md` cap.
- **Tracked Work Threads (`exomind threads`, `exomind thread close`):** Structured open/closed thread tracking via CLI and MCP (`10` tools).
- **Safe Self-Update & Rollback (`exomind update`, `exomind rollback`):** SHA-256 verified pre-migration snapshots that never touch user memory files.

## [0.3.1] - 2026-12-15

### Added
- Human-readable session and receipt slugs, non-TTY `exomind init` fallback, and `.codex/config.toml` MCP wiring.

## [0.3.0] - 2026-12-14

### Added
- **Native Pure-Stdlib `stdio` MCP Server (`exomind mcp`):** JSON-RPC 2.0 MCP server with zero external server dependencies.
- **Lean Core Packaging (`<50 MB`):** Core package requires only `numpy`, `pyyaml`, `tiktoken`, and Python stdlib SQLite FTS5; dense/NLP/research stacks moved to optional extras.
- Hybrid SQLite FTS5 + wall-clock Ebbinghaus decay recall and Windows PowerShell 5.1 E2E compatibility.

## [0.2.0] - 2026-12-13

### Added
- Automatic agent hooks (`exomind hooks install --auto`), continuity layer (`Last-Session.md`, `Threads.md`, `Journal.md`), `exomind compact`, and optional Obsidian Vault scaffolding (`exomind init --obsidian`).
- Unified **ExoMind** (`exomind`) package and CLI identity.

## [0.1.0] - 2026-12-12

### Added
- Initial verified release of the three-tier (`EPISODIC`, `SEMANTIC`, `RULE`) causal MCDM cognitive memory engine, sparse CSR Personalized PageRank, Ebbinghaus retention, deterministic rule-lane protection (`B_rule <= 250`), interactive onboarding wizard, and reproducible TÜBİTAK 2209-A benchmark suite.
