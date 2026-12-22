"""v1.0.5: a rule is replaced only by one about the same thing, and an import never replaces a stored memory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exomind.cli import main as cli_main
from exomind.importer import import_existing_rules
from exomind.onboarding import ExoMindProfile, ExoMindWorkspace, init_exomind_workspace


def _ws(path: Path, lang: str = "en") -> ExoMindWorkspace:
    return init_exomind_workspace(path, ExoMindProfile(project_name="Shop", language=lang))


def _active(ws: ExoMindWorkspace) -> set[str]:
    return {c.text.split(": ", 1)[1] for c in ws.list_cards()}


@pytest.mark.parametrize(
    ("lang", "old", "new"),
    [
        ("en", "Always use PostgreSQL for the billing service.", "Always use SQLite for the mobile app."),
        ("en", "Always use PostgreSQL for the production database.", "Always use SQLite for unit test databases."),
        ("en", "Always use PostgreSQL.", "Always use SQLite in unit tests."),
        ("en", "Always use PostgreSQL in service A.", "Always use SQLite in service B."),
        ("en", "Always use PostgreSQL in production.", "Never use PostgreSQL in local development."),
        ("en", "Always use pytest for backend tests.", "Never use pytest for frontend tests."),
        ("en", "Always use JSON format for API responses.", "Always use Markdown format for reports."),
        ("en", "Never use MongoDB.", "Always use PostgreSQL."),
        ("en", "Always use React.", "Always use FastAPI."),
        ("en", "Never store passwords in plain text.", "Always use TLS for connections."),
        ("tr", "Backend servisinde her zaman PostgreSQL kullan.", "Mobil uygulamada her zaman SQLite kullan."),
        ("tr", "Benimle her zaman Türkçe konuş.", "README dosyalarını her zaman İngilizce yaz."),
        ("tr", "API yanıtlarında her zaman JSON kullan.", "Raporlarda her zaman Markdown kullan."),
        ("tr", "Şeker içeren tarif önerme.", "Her zaman vegan tarif öner."),
    ],
)
def test_rule_about_something_else_stays_active(tmp_path: Path, lang: str, old: str, new: str) -> None:
    for i, (first, second) in enumerate([(old, new), (new, old)]):
        ws = _ws(tmp_path / str(i), lang)
        ws.remember(first, force_rule=True)
        card = ws.remember(second, force_rule=True)
        assert "superseded_card_ids" not in card.metadata
        assert _active(ws) == {old, new}


@pytest.mark.parametrize(
    ("lang", "old", "new"),
    [
        ("en", "Always use PostgreSQL.", "Always use SQLite."),
        ("en", "Always use PostgreSQL for the production database.", "Always use MySQL for the production database."),
        ("en", "Always use PostgreSQL in production.", "Always use MySQL in production because it is cheaper."),
        ("en", "Always use PostgreSQL in production.", "Never use PostgreSQL, always use MySQL instead."),
        ("en", "Never use Redis for sessions.", "Always use Redis for sessions."),
        ("tr", "Veritabanı olarak her zaman PostgreSQL kullan.", "Her zaman SQLite kullan."),
        ("tr", "Her zaman Türkçe yanıt ver.", "Her zaman İngilizce yanıt ver."),
        ("tr", "API yanıtlarında her zaman JSON kullan.", "API yanıtlarında artık her zaman YAML kullan."),
    ],
)
def test_changed_choice_for_the_same_thing_still_replaces(tmp_path: Path, lang: str, old: str, new: str) -> None:
    ws = _ws(tmp_path, lang)
    ws.remember(old, force_rule=True)
    ws.remember(new, force_rule=True)
    assert _active(ws) == {new}


def test_different_scope_is_reported(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    old = ws.remember("Always use PostgreSQL for the billing service.", force_rule=True)
    new = ws.remember("Always use SQLite for the mobile app.", force_rule=True)
    assert new.metadata["possible_conflict_card_ids"] == [old.card_id]


@pytest.mark.parametrize(
    "extra", [{"paths": "mobile/**"}, {"expires_at": "2099-01-01T00:00:00Z"}, {"speaker": "assistant"}]
)
def test_rule_with_less_authority_does_not_replace(tmp_path: Path, extra: dict[str, str]) -> None:
    ws = _ws(tmp_path)
    old = ws.remember("Always use PostgreSQL.", force_rule=True)
    new = ws.remember("Always use SQLite.", force_rule=True, **extra)  # type: ignore[arg-type]
    assert new.metadata["possible_conflict_card_ids"] == [old.card_id]
    assert len(ws.list_cards()) == 2


def test_forbidden_target_before_a_full_stop_is_not_mandatory(tmp_path: Path) -> None:
    prop = _ws(tmp_path).remember("Never use MongoDB.", force_rule=True).rule_prop
    assert prop is not None
    assert (prop.mandatory_terms, prop.forbidden_terms) == ((), ("mongodb",))


@pytest.mark.parametrize(
    ("lang", "rule", "current", "line"),
    [
        ("en", True, "Always use MySQL in production.", "Always use PostgreSQL in production."),
        (
            "tr",
            False,
            "Ödemelerde Stripe'tan vazgeçtik, iyzico kullanacağız.",
            "Ödemelerde iyzico'dan vazgeçtik, Stripe kullanacağız.",
        ),
    ],
)
def test_import_reports_instead_of_replacing(tmp_path: Path, lang: str, rule: bool, current: str, line: str) -> None:
    ws = _ws(tmp_path, lang)
    kept = ws.remember(current, force_rule=rule, force_semantic=not rule)
    (tmp_path / "CLAUDE.md").write_text(f"- {line}\n", encoding="utf-8")
    res = import_existing_rules(ws)
    assert _active(ws) == {current, line}
    assert [(c["text"], c["existing_card_id"]) for c in res["conflicts"]] == [(line, kept.card_id)]


def test_import_does_not_bring_back_a_replaced_line(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("- Always use PostgreSQL in production.\n", encoding="utf-8")
    import_existing_rules(ws)
    ws.remember("Always use MySQL in production.", force_rule=True)
    res = import_existing_rules(ws)
    assert _active(ws) == {"Always use MySQL in production."}
    assert (res["skipped_replaced"], res["rules_pinned"], res["conflicts"]) == (1, 0, [])


def test_import_cli_lists_conflicts(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    kept = ws.remember("Always use MySQL in production.", force_rule=True)
    (tmp_path / "AGENTS.md").write_text("- Always use PostgreSQL in production.\n", encoding="utf-8")
    out: list[str] = []
    assert cli_main(["import", "--dir", str(tmp_path)], output_fn=out.append) == 0
    text = "\n".join(out)
    assert "[possible conflict]" in text and kept.card_id in text and "exomind forget" in text
    out.clear()
    assert cli_main(["import", "--dir", str(tmp_path), "--json"], output_fn=out.append) == 0
    assert json.loads(out[-1])["conflicts"] == []  # the second run finds only duplicates
