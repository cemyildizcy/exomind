"""v1.0.2: short everyday questions about a stored decision must recall it, without pulling unrelated cards."""

from __future__ import annotations

from pathlib import Path

import pytest

from exomind.hooks import _inflection_siblings, extract_substantive_topic_tokens, run_user_prompt
from exomind.onboarding import ExoMindProfile, init_exomind_workspace

EN = [
    "We're taking payments with Stripe, and the design stays simple.",
    "My sister's birthday is March 14 and she loves ceramics.",
    "The demo for Northwind is on Friday at 10.",
    "I am allergic to peanuts, keep that in mind for recipes.",
]
TR = [
    "Ödemeleri Stripe ile alacağız, tasarım sade kalsın.",
    "Kardeşimin doğum günü 14 Mart, seramiğe bayılıyor.",
    "Northwind sunumu cuma saat 10'da.",
    "Çıkmış sorular üzerinden sınav analizi yapıldı.",
]


def _ask(tmp_path: Path, lang: str, prompt: str) -> str:
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language=lang, user_name="Deniz", project_name="Kasa"))
    for text in EN if lang == "en" else TR:
        ws.remember(text)
    return str(run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": "s"}))


@pytest.mark.parametrize(
    ("lang", "prompt", "expected"),
    [
        ("en", "how are we handling payments?", "Stripe"),
        ("en", "what should I get my sister?", "ceramics"),
        ("en", "when is the Northwind demo?", "Friday"),
        ("tr", "ödemeyi nasıl yapıyorduk?", "Stripe"),
        ("tr", "ödemelerimizi nasıl alıyorduk", "Stripe"),
        ("tr", "kardeşime ne alsam?", "seramiğe"),
        ("tr", "sunumumuz ne zamandı", "cuma"),
    ],
)
def test_short_question_recalls_the_decision(tmp_path: Path, lang: str, prompt: str, expected: str) -> None:
    assert expected in _ask(tmp_path, lang, prompt)


@pytest.mark.parametrize(
    ("lang", "prompt"),
    [
        ("en", "can you make this shorter"),
        ("en", "what do you think about it"),
        ("en", "write a haiku about the sea"),
        ("en", "make it a simpler demon please"),
        ("tr", "bunu nasıl yapıyorduk"),
        ("tr", "sürekli sorunlar çıkıyor bak"),
        ("tr", "deniz hakkında kısa bir şiir yaz"),
    ],
)
def test_unrelated_prompts_stay_silent(tmp_path: Path, lang: str, prompt: str) -> None:
    out = _ask(tmp_path, lang, prompt)
    assert not any(t[:18] in out for t in (*EN, *TR)), out


def test_sibling_inflections_and_question_words() -> None:
    assert _inflection_siblings("odemeyi", "odemeleri") and _inflection_siblings("tasarimin", "tasarimlar")
    assert not _inflection_siblings("sorunlar", "soruyu") and not _inflection_siblings("kararlar", "karanlik")
    assert not _inflection_siblings("shorter", "shorts")
    assert extract_substantive_topic_tokens("how are we handling payments") == ["payments"]


def test_possessive_suffixes_keep_false_friends_apart() -> None:
    from exomind.hooks import _inflection_prefix

    assert _inflection_prefix("vize", "vizem") and _inflection_prefix("sunum", "sunumumuz")
    assert not _inflection_prefix("soru", "sorun") and not _inflection_prefix("soru", "sorunlar")
