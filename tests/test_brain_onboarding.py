"""Tests for brAIn (brain-in-ai) onboarding wizard (TR & EN), workspace persistence, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from brain_in_ai.cli import main as brain_cli_main
from brain_in_ai.onboarding import (
    BrainProfile,
    init_brain_workspace,
    load_active_workspace,
    slugify_project,
)
from cogmem.contracts import MemoryTier


def test_slugify_project_turkish_and_english() -> None:
    assert slugify_project("TÜBİTAK 2209-A Bilişsel Hafıza!") == "tubitak-2209-a-bilissel-hafiza"
    assert slugify_project("  My AI Project  ") == "my-ai-project"
    assert slugify_project("!!!") == "default-project"


def test_non_interactive_onboarding_turkish_and_recall(tmp_path: Path) -> None:
    captured: list[str] = []
    rc = brain_cli_main(
        [
            "init",
            "--dir",
            str(tmp_path),
            "--non-interactive",
            "--lang",
            "tr",
            "--user",
            "Cem",
            "--context",
            "ESOGÜ Matematik ve Bilgisayar Bilimleri",
            "--agent",
            "Oryen",
            "--role",
            "Düşünme Ortağı",
            "--tone",
            "doğrudan, yüksek sinyal",
            "--project",
            "Bilişsel Bellek",
            "--goal",
            "TÜBİTAK 2209-A makalesini tamamla; PyPI paketini yayınla",
            "--rules",
            "Asla MySQL kullanma, her zaman PostgreSQL kullan; Fıstık içeren tarif önerme",
            "--json",
        ],
        output_fn=captured.append,
    )
    assert rc == 0
    init_data = json.loads(captured[-1])
    assert init_data["project_slug"] == "bilissel-bellek"
    assert init_data["tier_counts"]["rule"] == 2
    assert init_data["total_cards"] == 2

    ws_dir = tmp_path / ".brain" / "bilissel-bellek"
    assert (ws_dir / "profile.yaml").exists()
    assert (ws_dir / "Core.md").exists()
    assert (ws_dir / "Rules.md").exists()
    assert (ws_dir / "Goals.md").exists()
    assert (ws_dir / "memory.sqlite").exists()
    assert len(list((ws_dir / "cards").glob("*/*.md"))) == 2

    # Verify omega=5.0 RULE persistence
    ws = load_active_workspace(tmp_path)
    assert ws is not None
    cards = ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)
    assert all(c.tier == MemoryTier.RULE and math.isclose(c.omega, 5.0) for c in cards)

    # Remember a factual memory and recall with explainable MCDM
    captured.clear()
    assert (
        brain_cli_main(
            ["remember", "PostgreSQL analitik veritabanı Eskişehir sunucusunda çalışıyor.", "--dir", str(tmp_path), "--json"],
            output_fn=captured.append,
        )
        == 0
    )
    rem_data = json.loads(captured[-1])
    assert rem_data["tier"] in ("semantic", "episodic", "rule")

    captured.clear()
    assert (
        brain_cli_main(
            ["recall", "Analitik veritabanı için hangi sistemi kullanmalıyız?", "--dir", str(tmp_path), "--arm", "arm5", "--json"],
            output_fn=captured.append,
        )
        == 0
    )
    rec_data = json.loads(captured[-1])
    assert len(rec_data["pinned_rules"]) == 2
    assert len(rec_data["selected_cards"]) >= 1
    top = rec_data["selected_cards"][0]
    if top["score"] > 0:
        assert math.isclose(top["eta_sem"] + top["eta_temp"] + top["eta_graph"], 1.0, abs_tol=1e-3)


def test_interactive_onboarding_english_and_no_subcommand(tmp_path: Path) -> None:
    answers = iter(
        [
            "en",
            "Alice",
            "ML Researcher",
            "Nova",
            "Research Partner",
            "concise",
            "Memory Lab",
            "Publish paper; Release package",
            "Never use mock metrics",
        ]
    )
    out: list[str] = []
    # Calling `brAIn --dir <tmp>` with no subcommand in uninitialized dir launches interactive init!
    rc = brain_cli_main(
        ["--dir", str(tmp_path)],
        input_fn=lambda _prompt: next(answers),
        output_fn=out.append,
    )
    assert rc == 0
    assert (tmp_path / ".brain" / "memory-lab" / "Core.md").exists()

    # Calling `brAIn --dir <tmp>` again now shows status!
    out.clear()
    assert brain_cli_main(["--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "Memory Lab" in "\n".join(out)

    # Text-mode status, remember --rule, and recall
    out.clear()
    assert brain_cli_main(["status", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "rule=1" in "\n".join(out)

    out.clear()
    assert (
        brain_cli_main(
            ["remember", "Always pin active rules within 250 tokens.", "--dir", str(tmp_path), "--rule"],
            output_fn=out.append,
        )
        == 0
    )
    assert "tier=rule" in "\n".join(out)

    out.clear()
    assert (
        brain_cli_main(
            ["recall", "How should we handle active rules?", "--dir", str(tmp_path)],
            output_fn=out.append,
        )
        == 0
    )
    assert "PINNED RULES" in "\n".join(out)


def test_uninitialized_errors_and_demo_info(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out: list[str] = []
    assert brain_cli_main(["status", "--dir", str(tmp_path)], output_fn=out.append) == 1
    assert brain_cli_main(["remember", "hello", "--dir", str(tmp_path)], output_fn=out.append) == 1
    assert brain_cli_main(["recall", "hello", "--dir", str(tmp_path)], output_fn=out.append) == 1

    assert brain_cli_main(["info"]) == 0
    info_data = json.loads(capsys.readouterr().out)
    assert "version" in info_data

    assert brain_cli_main(["demo", "--arm", "arm5", "--lang", "en"]) == 0
    demo_data = json.loads(capsys.readouterr().out)
    assert demo_data[0]["arm_id"] == "arm5"

    # Also test empty recall on freshly initialized workspace with zero rules/cards
    ws = init_brain_workspace(tmp_path / "empty_ws", BrainProfile(language="en", project_name="Empty"))
    dec = ws.recall("anything")
    assert dec.selected_cards == [] and dec.pinned_rules == []
