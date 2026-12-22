"""v1.0.4: a changed Turkish decision replaces the old one; pairs that only look similar stay untouched."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from exomind.cli import main
from exomind.hooks import run_user_prompt
from exomind.onboarding import ExoMindProfile, ExoMindWorkspace, init_exomind_workspace
from exomind.turkish_change import decision_change

RULE = "Ödemeleri her zaman Stripe ile al."
NEW_RULE = "Ödemeleri artık Stripe ile alma, iyzico kullan."
CARD = "Ödemeleri Stripe ile alacağız."
NEW_CARD = "Ödemelerde Stripe'tan vazgeçtik, iyzico kullanacağız."


@pytest.fixture(params=["en", "tr"])
def ws(request: pytest.FixtureRequest, tmp_path: Path) -> ExoMindWorkspace:
    # `exomind init` defaults to English, so Turkish text must work in both kinds of workspace
    return init_exomind_workspace(tmp_path, ExoMindProfile(project_name="Shop", language=request.param))


def _active(ws: ExoMindWorkspace) -> list[str]:
    return [c.text.split(": ", 1)[1] for c in ws.list_cards()]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (RULE, NEW_RULE),
        (CARD, NEW_CARD),
        (CARD, NEW_CARD.replace("'", "’")),
        (CARD, "Ödemeleri Stripe yerine iyzico ile alacağız."),
        (CARD, "Ödemelerde Stripe'tan iyzico'ya geçtik."),
        (CARD, "Ödemeler için Stripe kullanmıyoruz, iyzico kullanıyoruz."),
        (CARD, "Ödemelerde Stripe kullanmayı bıraktık."),
        (CARD, "Ödemelerde Stripe kullanmamaya karar verdik."),
        (CARD, "Ödemelerde Stripe'tan vazgeçtik, iyzico kullanacağız çünkü komisyonu daha düşük."),
        ("Ödemeler için Stripe kullanmaya karar verdik.", "Ödemelerde Stripe'tan vazgeçtik."),
        ("Ödemeleri Google Pay ile alacağız.", "Ödemelerde Google Pay'den vazgeçtik."),
        ("Her zaman Redux kullan.", "Artık Redux kullanma, Zustand kullan."),
        # a decision can change more than once, and back again
        (NEW_CARD, "Ödemelerde iyzico'dan vazgeçtik, PayPal kullanacağız."),
        (NEW_CARD, "Ödemeleri tekrar Stripe ile alacağız."),
    ],
)
def test_changed_decision_replaces_the_old_one(old: str, new: str) -> None:
    assert decision_change(new, old) == "strong"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (RULE, "Testlerde Stripe ile ödeme alma, iyzico kullan."),  # narrower scope
        (RULE, "İadeleri artık Stripe ile alma, iyzico kullan."),  # other subject
        (RULE, "Ödemeleri artık sadece Stripe ile alma, iyzico da kullan."),  # adds, does not replace
        (RULE, "Stripe'tan vazgeçtik."),  # scope unknown
        ("Ödemeleri Stripe ile al, PayPal kullanma.", "Ödemeleri artık Stripe ile alma."),  # second ban would be lost
        ("Ödemeleri Stripe ile al ve faturaları PDF olarak gönder.", NEW_RULE),  # second instruction would be lost
        ("Ödemeleri Stripe ve PayPal ile al.", "Ödemeleri artık PayPal ile alma."),
        ("Raporları Excel ile gönder.", "Raporları artık Excel ile açma."),  # other action
        ("Raporlar için Excel kullan.", "Raporları artık Excel ile açma."),
        ("Blog projesinde Redux kullan.", "Mağaza projesinde artık Redux kullanma."),
    ],
)
def test_uncertain_change_is_only_reported(old: str, new: str) -> None:
    assert decision_change(new, old, imperative=True) == "weak"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Stripe webhook imzalarını her zaman doğrula.", NEW_RULE),  # mentions the tool, does not choose it
        ("Ödemeleri Google Drive ile al.", "Ödemeleri artık Google Pay ile alma."),
        (CARD, "Stripe ile ödeme alma"),  # a title: "taking payments with Stripe"
        (CARD, "Ödemelerde Stripe'tan vazgeçtik mi?"),
        (CARD, "Ödemelerde Stripe'tan vazgeçmedik."),
        (CARD, "Ödemelerde Stripe'tan vazgeçebiliriz."),
        (CARD, "Rakibimiz ödemelerde Stripe'tan vazgeçti."),
        (CARD, "Kargoda Aras'tan vazgeçtik, Yurtiçi kullanacağız."),
        ("We take payments with Stripe.", "We no longer take payments with Stripe."),  # English has its own path
        ("Always use PostgreSQL in production.", "Never use PostgreSQL in production; use MySQL instead."),
    ],
)
def test_unrelated_text_has_no_relation(old: str, new: str) -> None:
    assert decision_change(new, old) is None


def test_only_the_same_subject_and_tool_is_replaced() -> None:
    subjects = ["Ödemeleri", "İadeleri", "Kargoları", "Faturaları", "Yedekleri", "Raporları", "Toplantı notlarını"]
    tools = ["Stripe", "iyzico", "Excel", "Google Drive", "Notion", "n8n"]
    olds = list(itertools.product(subjects, tools))
    for new_subject, new_tool in olds:
        new = f"{new_subject} artık {new_tool} ile gönderme, Paraşüt kullan."
        for subject, tool in olds:
            got = decision_change(new, f"{subject} her zaman {tool} ile gönder.")
            if tool != new_tool:
                assert got is None, (new, subject, tool)
            else:
                assert got == ("strong" if subject == new_subject else "weak"), (new, subject, tool)


def test_rule_is_superseded_and_unrelated_rules_stay(ws: ExoMindWorkspace) -> None:
    old = ws.remember(RULE, force_rule=True)
    keep = ["Stripe webhook imzalarını her zaman doğrula.", "İadeleri her zaman Stripe ile yap."]
    for text in keep:
        ws.remember(text, force_rule=True)
    new = ws.remember(NEW_RULE, force_rule=True)

    assert new.metadata["superseded_card_ids"] == [old.card_id]
    assert sorted(_active(ws)) == sorted([*keep, NEW_RULE])
    stored = ws.sqlite_store.get_card(old.card_id)
    assert stored is not None and stored.rule_prop is not None and new.rule_prop is not None
    assert stored.rule_prop.superseded_by == new.rule_prop.rule_id
    active_view = ws.rules_path.read_text(encoding="utf-8").split("~~")[0]
    assert NEW_RULE in active_view and RULE not in active_view


def test_uncertain_rule_change_is_reported_and_stays_active(ws: ExoMindWorkspace) -> None:
    old = ws.remember(RULE, force_rule=True)
    new = ws.remember("Testlerde Stripe ile ödeme alma.", force_rule=True)
    assert new.metadata["possible_conflict_card_ids"] == [old.card_id]
    assert "superseded_card_ids" not in new.metadata
    assert RULE in _active(ws)


def test_recall_returns_the_new_decision(ws: ExoMindWorkspace, tmp_path: Path) -> None:
    old = ws.remember(CARD)
    ws.remember("Kargoları Aras ile göndereceğiz.")
    new = ws.remember(NEW_CARD)
    assert new.metadata["superseded_card_ids"] == [old.card_id]

    question = "Ödemeyi nasıl yapıyorduk?"
    recalled = [c.text for c in ws.recall(question).selected_cards]
    assert recalled[0].endswith(NEW_CARD)
    assert not any(CARD in t for t in recalled)
    hook = json.dumps(run_user_prompt(ws, prompt=question), ensure_ascii=False)
    assert "iyzico" in hook and CARD not in hook

    # nothing is deleted: the old card stays in the vault with a pointer to its successor
    archived = ws.sqlite_store.get_card(old.card_id)
    assert archived is not None and archived.metadata["archived_reason"].startswith("superseded_by:")


def test_cards_with_less_authority_do_not_replace(ws: ExoMindWorkspace) -> None:
    rule = ws.remember(RULE, force_rule=True)
    plain = ws.remember(NEW_CARD, force_semantic=True)
    assert plain.metadata["possible_conflict_card_ids"] == [rule.card_id]
    assert RULE in _active(ws)  # a plain memory never removes a pinned rule


def test_assistant_remark_and_temporary_note_do_not_replace(ws: ExoMindWorkspace) -> None:
    ws.remember(CARD)
    ws.remember(NEW_CARD, speaker="assistant", force_semantic=True)
    ws.remember(NEW_CARD, expires_at="2999-01-01T00:00:00Z", force_semantic=True)
    assert CARD in _active(ws)


def test_auto_supersede_off_and_retier_keep_older_cards(ws: ExoMindWorkspace) -> None:
    first = ws.remember(NEW_CARD, force_semantic=True)
    ws.remember("Ödemeleri tekrar Stripe ile alacağız.", auto_supersede=False, force_semantic=True)
    assert len(_active(ws)) == 2
    ws.retier_card(first.card_id, "rule")  # moving an old card is not a new decision
    assert "Ödemeleri tekrar Stripe ile alacağız." in _active(ws)


def test_cli_names_what_was_replaced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    init_exomind_workspace(tmp_path, ExoMindProfile(project_name="Shop"))
    assert main(["remember", CARD, "--dir", str(tmp_path)]) == 0
    assert main(["remember", NEW_CARD, "--dir", str(tmp_path)]) == 0
    assert "Superseded 1 conflicting memory card(s)" in capsys.readouterr().out
    assert main(["recall", "Ödemeyi nasıl yapıyorduk?", "--json", "--dir", str(tmp_path)]) == 0
    cards = json.loads(capsys.readouterr().out)["selected_cards"]
    assert [c["text"] for c in cards] == [f"user: {NEW_CARD}"]
