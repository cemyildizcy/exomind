"""Cross-machine sync safety (v0.7.0 re-review N1-N5): cards/ is the source of truth, Rules.md is a view."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from exomind.cli import main as cli_main
from exomind.contracts import MemoryCard, MemoryTier
from exomind.doctor import reconcile_markdown_if_changed, run_doctor, sync_workspace
from exomind.hooks import collect_live_rules, run_session_start
from exomind.memory_policy import parse_rules_md_bullets
from exomind.onboarding import ExoMindProfile, _card_raw_rule_text, init_exomind_workspace, load_active_workspace
from exomind.storage.markdown_cards import CardIdCollisionError
from exomind.storage.sqlite_fts import infer_card_turn_index


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXOMIND_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("EXOMIND_NO_RECEIPT_REMINDER", "1")


def _live(ws) -> set[str]:
    g, s = collect_live_rules(ws)
    return {_card_raw_rule_text(c) for c in [*g, *s]}


def _ws(root: Path, project: str = "Shared"):
    return init_exomind_workspace(root, ExoMindProfile(language="en", user_name="Cem", project_name=project))


def _strip_view_marker(text: str) -> str:
    """What ExoMind <= 0.6.5 writes: same bullets, no ExoMind comment lines."""
    return "\n".join(ln for ln in text.splitlines() if "<!-- exomind" not in ln) + "\n"


# ---------------------------------------------------------------------------
# N1 / N5: two real git clones, `pull --rebase --autostash -X theirs` + `exomind sync` (the vault's script)
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    res = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false",
         "-c", "commit.gpgsign=false", *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", env=env, check=False,
    )
    assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stdout}\n{res.stderr}"
    return res.stdout


def _vault_sync(root: Path) -> None:
    """Mirror of oryen-beyin-git-sync.ps1: commit, pull --rebase --autostash -X theirs, push, exomind sync."""
    _git(root, "add", "-A")
    if _git(root, "status", "--porcelain").strip():
        _git(root, "commit", "-q", "-m", "auto-sync")
    if _git(root, "ls-remote", "--heads", "origin", "master").strip():
        _git(root, "pull", "-q", "--rebase", "--autostash", "-X", "theirs", "origin", "master")
    _git(root, "push", "-q", "origin", "HEAD:master")
    assert cli_main(["sync", "--dir", str(root)], output_fn=lambda _s: None) == 0


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_two_clones_rebase_theirs_keeps_both_rules_and_cards(tmp_path: Path) -> None:
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "master", str(remote))
    pc, vps = tmp_path / "pc", tmp_path / "vps"
    _git(tmp_path, "clone", "-q", str(remote), str(pc))
    _ws(pc)
    (pc / ".gitignore").write_text("*.sqlite\n*.sqlite-wal\n*.sqlite-shm\nsession-state/\nsession-touched.json\n", encoding="utf-8")
    _git(pc, "checkout", "-q", "-b", "master")
    _vault_sync(pc)
    _git(tmp_path, "clone", "-q", str(remote), str(vps))
    assert cli_main(["sync", "--dir", str(vps)], output_fn=lambda _s: None) == 0  # VPS builds its own DB

    # Same next turn index on both machines: VPS stores a fact + rule A, PC stores rule B
    ws_v = load_active_workspace(vps)
    fact = ws_v.remember("The VPS runs Ubuntu 24.04 with 8 GB RAM.", force_semantic=True)
    rule_a = ws_v.remember("Rule A: never deploy on Fridays.", force_rule=True)
    _vault_sync(vps)
    ws_p = load_active_workspace(pc)
    rule_b = ws_p.remember("Rule B: always run tests before pushing.", force_rule=True)
    assert rule_b.card_id != rule_a.card_id and rule_b.card_id != fact.card_id  # N5: collision-resistant ids
    _vault_sync(pc)  # pulls A with -X theirs, then `exomind sync`

    for root in (pc, vps):
        if root == vps:
            _vault_sync(vps)
        ws = load_active_workspace(root)
        run_session_start(ws, budget=1000)
        live = _live(ws)
        assert "Rule A: never deploy on Fridays." in live, root.name
        assert "Rule B: always run tests before pushing." in live, root.name
        assert set(parse_rules_md_bullets(ws.rules_path.read_text(encoding="utf-8"))) >= {
            "Rule A: never deploy on Fridays.",
            "Rule B: always run tests before pushing.",
        }
        texts = {c.text for c in ws.list_cards()}
        assert "user: The VPS runs Ubuntu 24.04 with 8 GB RAM." in texts  # nothing silently overwritten
        card_a = ws.markdown_store.load_card(ws.dialogue_id, rule_a.card_id)
        assert card_a is not None and card_a.rule_prop.active is True, root.name
        assert "removed_in_rules_md" not in json.dumps([c.metadata for c in ws.list_cards(include_inactive=True)])
        decision = ws.recall("Ubuntu RAM")
        assert "user: The VPS runs Ubuntu 24.04 with 8 GB RAM." in {c.text for c in decision.selected_cards}, root.name
        pinned_texts = {_card_raw_rule_text(c) for c in decision.pinned_rules}
        assert "Rule A: never deploy on Fridays." in pinned_texts, root.name
        assert "Rule B: always run tests before pushing." in pinned_texts, root.name


# ---------------------------------------------------------------------------
# N1 (0.6.5 regenerated a stale Rules.md) and N2 (stale view resurrects a demoted rule)
# ---------------------------------------------------------------------------


def test_stale_rules_md_regenerated_by_065_never_deactivates_rules(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    a = ws.remember("Rule A: keep answers short.", force_rule=True)
    ws.remember("Rule B: write tests first.", force_rule=True)
    run_session_start(ws, budget=1000)  # reconciled snapshot contains A and B
    # A 0.6.5 machine with a stale DB (no A) regenerates Rules.md and git brings it here
    view = ws.rules_path.read_text(encoding="utf-8")
    ws.rules_path.write_text(_strip_view_marker(view).replace("- Rule A: keep answers short.\n", ""), encoding="utf-8")

    res = sync_workspace(ws)
    assert res["rules_deactivated_in_db"] == 0
    assert "Rule A: keep answers short." in _live(ws)
    assert "Rule A: keep answers short." in parse_rules_md_bullets(ws.rules_path.read_text(encoding="utf-8"))
    assert ws.markdown_store.load_card(ws.dialogue_id, a.card_id).rule_prop.active is True


@pytest.mark.parametrize("strip_marker", [False, True])
def test_stale_rules_md_does_not_resurrect_demoted_rule(tmp_path: Path, strip_marker: bool) -> None:
    ws = _ws(tmp_path)
    lobi = ws.remember("Mention LOBI 6 status in every report.", force_rule=True)
    ws.remember("Keep answers short.", force_rule=True)
    stale = ws.rules_path.read_text(encoding="utf-8")
    ws.retier_card(lobi.card_id, "semantic")
    ws.rules_path.write_text(_strip_view_marker(stale) if strip_marker else stale, encoding="utf-8")

    ws = load_active_workspace(tmp_path)
    res = run_session_start(ws, budget=1000)
    assert res["markdown_reconcile"]["rules_added"] == 0
    assert "Mention LOBI 6 status in every report." not in _live(ws)
    assert sync_workspace(ws)["rules_added_to_db"] == 0
    assert "Mention LOBI 6 status in every report." not in _live(ws)
    assert "Mention LOBI 6" not in res["context_block"].split("### Invariant Rules", 1)[-1].split("###", 1)[0]


def test_hand_edits_to_generated_view_still_apply(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Rule one stays.", force_rule=True)
    ws.remember("Rule two goes.", force_rule=True)
    run_session_start(ws, budget=1000)
    text = ws.rules_path.read_text(encoding="utf-8").replace("- Rule two goes.\n", "- Rule three was hand-added.\n")
    ws.rules_path.write_text(text, encoding="utf-8")
    res = run_session_start(ws, budget=1000)["markdown_reconcile"]
    assert res["rules_added"] == 1 and res["rules_deactivated"] == 1
    assert _live(ws) == {"Rule one stays.", "Rule three was hand-added."}
    assert run_doctor(ws, tmp_path)["checks"]["rules_parity_ok"] is True


# ---------------------------------------------------------------------------
# N3: multi-line rules
# ---------------------------------------------------------------------------


def test_multiline_rules_are_normalized_and_never_truncated(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    card = ws.remember("Line one of rule.\nSecond line continues the rule.", force_rule=True)
    assert _card_raw_rule_text(card) == "Line one of rule. Second line continues the rule."

    # Legacy multi-line rule written by an older version directly into the DB/card
    legacy = ws.remember("Legacy rule placeholder.", force_rule=True)
    legacy.rule_prop.raw_text = "Legacy first line\n  legacy second line"
    legacy.text = "user: Legacy first line\n  legacy second line"
    ws.sqlite_store.upsert_card(legacy)
    ws.markdown_store.save_card(legacy)
    ws.sync_rules_files()
    assert "Legacy first line legacy second line" in parse_rules_md_bullets(ws.rules_path.read_text(encoding="utf-8"))
    # A hand-wrapped continuation line in Rules.md is part of the same bullet
    assert parse_rules_md_bullets("- Alpha starts\n  and continues\n- Beta\n") == ["Alpha starts and continues", "Beta"]

    res = sync_workspace(ws)
    assert res["rules_added_to_db"] == 0 and res["rules_deactivated_in_db"] == 0
    rules = sorted(_live(ws))
    assert len(rules) == 2 and not any(r.strip() == "Legacy first line" for r in rules)
    assert run_doctor(ws, tmp_path)["checks"]["rules_parity_ok"] is True


# ---------------------------------------------------------------------------
# N4: no churn - Rules.md is not rewritten just to restore ExoMind comments
# ---------------------------------------------------------------------------


def test_foreign_view_with_same_rule_set_is_not_rewritten(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.remember("Pin deploys this week.", force_rule=True, expires_at="2099-01-01T00:00:00Z")
    foreign = _strip_view_marker(ws.rules_path.read_text(encoding="utf-8"))
    ws.rules_path.write_text(foreign, encoding="utf-8")
    run_session_start(ws, budget=1000)
    sync_workspace(ws)
    assert ws.rules_path.read_text(encoding="utf-8") == foreign
    assert reconcile_markdown_if_changed(ws) is None


# ---------------------------------------------------------------------------
# N5: card ids, overwrite guard and legacy collision re-keying
# ---------------------------------------------------------------------------


def test_new_card_id_shape_and_turn_index_parsing(tmp_path: Path) -> None:
    ws = _ws(tmp_path, project="Ids")
    c = ws.remember("Fact one about ids.", force_semantic=True)
    assert re.fullmatch(r"card_ids_t\d+_[0-9a-f]{8}", c.card_id)
    assert c.source_turn_ids == (c.card_id.rsplit("_", 1)[0].removeprefix("card_"),)
    stripped = MemoryCard(**{**c.__dict__, "metadata": {k: v for k, v in c.metadata.items() if k != "turn_index"}})
    assert infer_card_turn_index(stripped) == int(c.metadata["turn_index"])  # same parser 0.6.5 ships
    reloaded = ws.markdown_store.load_card(ws.dialogue_id, c.card_id)
    assert reloaded is not None and reloaded.text == c.text


def test_card_store_refuses_to_overwrite_a_different_card(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    c = ws.remember("Original fact.", force_semantic=True)
    imposter = MemoryCard(**{**c.__dict__, "tier": MemoryTier.RULE, "created_ts_hours": c.created_ts_hours + 3.0})
    with pytest.raises(CardIdCollisionError):
        ws.markdown_store.save_card(imposter)
    # Legit in-place updates of the same card (flags, metadata, hand-edited text) are still allowed
    c.metadata["note"] = "ok"
    ws.markdown_store.save_card(c)


def test_legacy_id_collision_from_git_is_rekeyed_not_lost(tmp_path: Path) -> None:
    ws = _ws(tmp_path, project="P")
    local = MemoryCard(
        card_id="card_p_t1", dialogue_id=ws.dialogue_id, tier=MemoryTier.SEMANTIC,
        text="user: VPS semantic fact.", token_count=5, created_ts_hours=1.0, last_access_ts_hours=1.0,
        source_turn_ids=("p_t1",), metadata={"turn_index": 1, "speaker": "user"},
    )
    ws.sqlite_store.upsert_card(local)
    ws.markdown_store.save_card(local)
    # git (-X theirs) replaces the file with the other machine's DIFFERENT card under the same legacy id
    pulled = ws.remember("PC rule with legacy id.", force_rule=True)
    pulled_file = ws.markdown_store._card_path(ws.dialogue_id, pulled.card_id)
    data = pulled_file.read_text(encoding="utf-8").replace(pulled.card_id, "card_p_t1")
    ws.sqlite_store.upsert_card(local)  # this machine's DB still has its own card_p_t1
    pulled_file.unlink()
    ws.markdown_store._card_path(ws.dialogue_id, "card_p_t1").write_text(data, encoding="utf-8")

    sync_workspace(ws)
    texts = {c.text for c in ws.list_cards()}
    assert "user: VPS semantic fact." in texts and "user: PC rule with legacy id." in texts
    rekeyed = [c for c in ws.list_cards() if c.metadata.get("rekeyed_from") == "card_p_t1"]
    assert len(rekeyed) == 1 and rekeyed[0].text == "user: VPS semantic fact."
    assert ws.markdown_store.load_card(ws.dialogue_id, rekeyed[0].card_id) is not None
