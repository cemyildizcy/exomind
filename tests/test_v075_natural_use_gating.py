"""v0.7.5: natural-use E2E findings on a real 78-card vault (unrelated cards injected on everyday prompts)."""

from __future__ import annotations

from pathlib import Path

from exomind.hooks import _inflection_prefix, extract_substantive_topic_tokens, run_user_prompt
from exomind.onboarding import ExoMindProfile, init_exomind_workspace

CARDS = [
    "ÖSYM Dil Sınavları Adli Analizi: 4.619 çıkmış soru üzerinden backtest edilmiş taktik kartı ve soru tipi ROI sıralaması.",
    "Mini Rover uçtan uca saha hazırlık özeti: ESP32 flaşlandı, pusula sentezi ve GY-521 canlı doğrulandı.",
    "Rover GPS durumu: M8N GPS + pusula geçişi yapıldı, açık hava fix testi bekliyor.",
    "Vize sınavı takvimi: Analiz III vizesi 24 Kasım, Diferansiyel Denklemler 26 Kasım.",
]


def _ws(tmp_path: Path):
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Deniz", project_name="Kasa"))
    for c in CARDS:
        ws.remember(c, force_semantic=True)
    return ws


def _ctx(ws, prompt: str, sid: str) -> str:
    res = run_user_prompt(ws, prompt=prompt, stdin_payload={"session_id": sid})
    return str(res.get("context") or res.get("additional_context") or res)


def test_inflection_prefix_rejects_false_friends() -> None:
    assert _inflection_prefix("vize", "vizesi") and _inflection_prefix("analiz", "analizi")
    assert _inflection_prefix("hook", "hooks") and _inflection_prefix("secim", "secimler")
    assert not _inflection_prefix("soru", "sorunlar")  # question != problems


def test_filler_verbs_idioms_and_apostrophe_suffixes_are_not_topics() -> None:
    assert extract_substantive_topic_tokens("uçtan uca test etmeni istiyorum, hook'lar düzgün çalışıyor mu") == [
        "test", "hook", "duzgun"
    ]
    assert "danismani" in extract_substantive_topic_tokens("son durum nedir tez danışmanı ile")


def test_everyday_prompts_do_not_pull_unrelated_cards(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    assert "ÖSYM" not in _ctx(ws, "kanka exomindte sürekli sorunlar çıkıyor analiz et", "s1")
    assert "Rover" not in _ctx(ws, "uçtan uca test etmeni istiyorum, hook'lar düzgün çalışıyor mu", "s2")
    assert "GPS" in _ctx(ws, "rover'da gps ne durumda", "s3")
    assert "Vize" in _ctx(ws, "vize sınavım ne zaman", "s4")


def test_explicit_update_always_asks_pypi_and_ignores_stale_cache(tmp_path: Path) -> None:
    """'güncelleme var mı? varsa güncelle' right after a release must see the new version, not a 24h cache."""
    from unittest.mock import patch

    from exomind import __version__
    from exomind.updater import read_version_state, run_update, write_version_state

    init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Deniz", project_name="Kasa"))
    st = read_version_state(tmp_path)
    st.setdefault("update_check", {}).update({"latest_version": __version__, "checked_at_utc": "2099-01-01T00:00:00Z"})
    write_version_state(tmp_path, st)
    seen = {}

    def fake_check(root, force=False, **kw):
        seen["force"] = force
        return {"status": "up_to_date", "latest_version": __version__, "current_version": __version__}

    with patch("exomind.updater.check_pypi_update", side_effect=fake_check):
        run_update(tmp_path, yes=True, no_migrate=True)
    assert seen["force"] is True


def test_vault_note_found_through_turkish_plural(tmp_path: Path) -> None:
    """'akşam çalışma saatleri' must find a note that says 'Çalışma saati: her gün 21:00-23:00'."""
    from exomind.vault_index import _tr_stem, search_vault_docs

    assert _tr_stem("saatleri") == "saat" and _tr_stem("vizesi") == "vize" and _tr_stem("aksam") == "aksam"
    ws = init_exomind_workspace(tmp_path, ExoMindProfile(language="tr", user_name="Ece", project_name="Kasa"))
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "ders-plani.md").write_text(
        "# Ders Planı\n\n> Çalışma saati: her gün 21:00-23:00 (gece verimli)\n", encoding="utf-8"
    )
    hits = search_vault_docs(ws, "akşam çalışma saatleri", limit=3)
    assert any(h.path.endswith("ders-plani.md") for h in hits)
