"""Tests for ExoMind (`exomind`) onboarding wizard (TR & EN), workspace persistence, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from exomind.contracts import MemoryTier
from exomind.cli import main as exomind_cli_main
from exomind.onboarding import (
    ExoMindProfile,
    init_exomind_workspace,
    interactive_onboarding,
    load_active_workspace,
    slugify_project,
    suggest_os_folder_name,
)


def test_slugify_project_turkish_and_english() -> None:
    assert slugify_project("TÜBİTAK 2209-A Bilişsel Hafıza!") == "tubitak-2209-a-bilissel-hafiza"
    assert slugify_project("  My AI Project  ") == "my-ai-project"
    assert slugify_project("!!!") == "default-project"


def test_suggest_os_folder_name() -> None:
    assert suggest_os_folder_name("Cem Yıldız") == "CemYildizOS"
    assert suggest_os_folder_name("Ahmet Şahin") == "AhmetSahinOS"
    assert suggest_os_folder_name("Elif") == "ElifOS"
    assert suggest_os_folder_name("CemYildizOS") == "CemYildizOS"
    assert suggest_os_folder_name("Kullanıcı") == "ExoMindOS"
    assert suggest_os_folder_name("User") == "ExoMindOS"
    assert suggest_os_folder_name("") == "ExoMindOS"


def test_non_interactive_onboarding_turkish_and_recall(tmp_path: Path) -> None:
    captured: list[str] = []
    rc = exomind_cli_main(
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

    ws_dir = tmp_path / ".exomind" / "bilissel-bellek"
    assert (ws_dir / "profile.yaml").exists()
    assert (ws_dir / "Core.md").exists()
    assert (ws_dir / "Rules.md").exists()
    assert (ws_dir / "Goals.md").exists()
    assert (ws_dir / "memory.sqlite").exists()
    assert len(list((ws_dir / "cards").glob("*/*.md"))) == 2

    ws = load_active_workspace(tmp_path)
    assert ws is not None
    cards = ws.sqlite_store.get_causal_cards(ws.dialogue_id, 1e12, 10**9)
    assert all(c.tier == MemoryTier.RULE and math.isclose(c.omega, 5.0) for c in cards)

    captured.clear()
    assert (
        exomind_cli_main(
            ["remember", "PostgreSQL analitik veritabanı Eskişehir sunucusunda çalışıyor.", "--dir", str(tmp_path), "--json"],
            output_fn=captured.append,
        )
        == 0
    )
    rem_data = json.loads(captured[-1])
    assert rem_data["tier"] in ("semantic", "episodic", "rule")

    captured.clear()
    assert (
        exomind_cli_main(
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
            "1",
            "Nova",
            "Research Partner",
            "concise",
            "Memory Lab",
            "Publish paper; Release package",
            "Never use mock metrics",
            "y",
        ]
    )
    out: list[str] = []
    rc = exomind_cli_main(
        ["--dir", str(tmp_path)],
        input_fn=lambda _prompt: next(answers),
        output_fn=out.append,
    )
    assert rc == 0
    assert (tmp_path / ".exomind" / "memory-lab" / "Core.md").exists()
    joined_out = "\n".join(out)
    assert "Main folder (open a new chat here):" in joined_out
    assert "Where memory files are stored:" in joined_out
    assert "First-launch guide:" in joined_out
    assert "NEW CHAT" in joined_out

    out.clear()
    assert exomind_cli_main(["--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "Memory Lab" in "\n".join(out)

    out.clear()
    assert exomind_cli_main(["status", "--dir", str(tmp_path)], output_fn=out.append) == 0
    assert "rule=1" in "\n".join(out)

    out.clear()
    assert (
        exomind_cli_main(
            ["remember", "Always pin active rules within 250 tokens.", "--dir", str(tmp_path), "--rule"],
            output_fn=out.append,
        )
        == 0
    )
    assert "tier=rule" in "\n".join(out)

    out.clear()
    assert (
        exomind_cli_main(
            ["recall", "How should we handle active rules?", "--dir", str(tmp_path)],
            output_fn=out.append,
        )
        == 0
    )
    assert "PINNED RULES" in "\n".join(out)


def test_interactive_onboarding_creates_personal_os_folder_tr(tmp_path: Path) -> None:
    fake_docs = tmp_path / "Documents"
    fake_docs.mkdir()
    scratch_cwd = tmp_path / "temp_chat"
    scratch_cwd.mkdir()
    answers = iter(
        [
            "tr",
            "Ahmet Yılmaz",
            "Bilgisayar Mühendisliği",
            "2",
            "Oryen",
            "Düşünme Ortağı",
            "doğrudan, öz",
            "",
            "AI projelerini yönet",
            "Asla varsayılanla geçme",
            "h",
        ]
    )
    out: list[str] = []
    ws = interactive_onboarding(
        scratch_cwd,
        documents_dir=fake_docs,
        input_fn=lambda _prompt: next(answers),
        output_fn=out.append,
    )
    expected_root = (fake_docs / "AhmetYilmazOS").resolve()
    assert ws.project_root.resolve() == expected_root
    assert ws.profile.project_name == "AhmetYilmazOS"
    assert (expected_root / ".exomind" / "ahmetyilmazos" / "Core.md").exists()
    assert not (scratch_cwd / ".exomind").exists()
    joined = "\n".join(out)
    assert "AhmetYilmazOS" in joined
    assert "Ana klasörün (yeni sohbet açacağın yer):" in joined
    assert "YENİ BİR SOHBET" in joined
    assert "İlk açılış yönergesi:" in joined


def test_uninitialized_errors_and_demo_info(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out: list[str] = []
    assert exomind_cli_main(["status", "--dir", str(tmp_path)], output_fn=out.append) == 1
    assert exomind_cli_main(["remember", "hello", "--dir", str(tmp_path)], output_fn=out.append) == 1
    assert exomind_cli_main(["recall", "hello", "--dir", str(tmp_path)], output_fn=out.append) == 1

    assert exomind_cli_main(["info"]) == 0
    info_data = json.loads(capsys.readouterr().out)
    assert "version" in info_data

    assert exomind_cli_main(["demo", "--arm", "arm5", "--lang", "en"]) == 0
    demo_data = json.loads(capsys.readouterr().out)
    assert demo_data[0]["arm_id"] == "arm5"

    ws = init_exomind_workspace(tmp_path / "empty_ws", ExoMindProfile(language="en", project_name="Empty"))
    dec = ws.recall("anything")
    assert dec.selected_cards == [] and dec.pinned_rules == []
