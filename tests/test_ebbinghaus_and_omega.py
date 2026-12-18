"""Unit tests for Eq. (2) Ebbinghaus decay and Eq. (3) importance weighting omega(m_i)."""

from __future__ import annotations

import math

import pytest

from exomind.cognitive.ebbinghaus import (
    compute_card_retention,
    compute_retention,
    compute_stability,
    effective_half_life_hours,
    half_life_hours,
    maybe_consolidate_to_semantic,
    reinforce_card,
)
from exomind.cognitive.importance import (
    OMEGA_CASUAL,
    OMEGA_RULE,
    OMEGA_SEMANTIC,
    OMEGA_SUBTASK,
    VALID_OMEGA_VALUES,
    build_rule_proposition,
    classify_importance,
    classify_turn,
    extract_entities_and_roots,
    tr_lower,
)
from exomind.contracts import DialogueTurn, MemoryCard, MemoryTier


def _make_card(
    *,
    tier: MemoryTier = MemoryTier.EPISODIC,
    last_access: float = 10.0,
    retrieval_count: int = 0,
    omega: float = 1.0,
) -> MemoryCard:
    return MemoryCard(
        card_id="card_1",
        dialogue_id="dlg_1",
        tier=tier,
        text="Test memory card",
        token_count=4,
        created_ts_hours=last_access,
        last_access_ts_hours=last_access,
        retrieval_count=retrieval_count,
        omega=omega,
    )


class TestEbbinghausEq2:
    def test_half_life_formula_exact(self) -> None:
        s0 = 48.0
        hl = half_life_hours(s0)
        assert hl == pytest.approx(s0 * math.log(2.0), rel=1e-12)
        # At delta_t = half_life(S_0) with n_i=0, omega=1.0, retention must be exactly 0.5
        r = compute_retention(
            current_ts_hours=10.0 + hl,
            last_access_ts_hours=10.0,
            retrieval_count=0,
            omega=1.0,
            s_0=s0,
            beta=0.75,
        )
        assert r == pytest.approx(0.5, abs=1e-12)

    def test_stability_and_effective_half_life(self) -> None:
        s = compute_stability(s_0=24.0, beta=0.5, retrieval_count=3, omega=3.0)
        expected = 24.0 * (1.0 + 0.5 * math.log(4.0)) * 3.0
        assert s == pytest.approx(expected, rel=1e-12)
        assert effective_half_life_hours(24.0, 0.5, 3, 3.0) == pytest.approx(
            expected * math.log(2.0), rel=1e-12
        )

    def test_retention_exact_and_monotonicity(self) -> None:
        # delta_t = 0 -> R = 1.0
        assert compute_retention(12.0, 12.0, 0, 1.0, s_0=24.0, beta=0.5) == pytest.approx(1.0)

        # Higher retrieval_count -> higher retention
        r_n0 = compute_retention(60.0, 12.0, 0, 1.0, s_0=24.0, beta=0.5)
        r_n3 = compute_retention(60.0, 12.0, 3, 1.0, s_0=24.0, beta=0.5)
        assert 0.0 < r_n0 < r_n3 < 1.0

        # Higher omega -> higher retention
        r_w1 = compute_retention(60.0, 12.0, 0, 1.0, s_0=24.0, beta=0.5)
        r_w3 = compute_retention(60.0, 12.0, 0, 3.0, s_0=24.0, beta=0.5)
        r_w5 = compute_retention(60.0, 12.0, 0, 5.0, s_0=24.0, beta=0.5)
        assert r_w1 < r_w3 < r_w5

        # Larger elapsed time -> lower retention
        r_early = compute_retention(20.0, 12.0, 1, 2.0, s_0=24.0, beta=0.5)
        r_late = compute_retention(120.0, 12.0, 1, 2.0, s_0=24.0, beta=0.5)
        assert r_late < r_early

    def test_card_retention_and_causal_validation(self) -> None:
        card = _make_card(last_access=20.0, retrieval_count=2, omega=3.0)
        r = compute_card_retention(card, current_ts_hours=44.0, s_0=24.0, beta=0.5)
        expected_s = 24.0 * (1.0 + 0.5 * math.log(3.0)) * 3.0
        assert r == pytest.approx(math.exp(-24.0 / expected_s), rel=1e-12)

        # Causal violation raises ValueError by default
        with pytest.raises(ValueError, match="Causal violation"):
            compute_card_retention(card, current_ts_hours=19.5)

        # Explicit clamp returns 1.0
        assert compute_card_retention(card, current_ts_hours=19.5, clamp_negative_delta=True) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"s_0": 0.0, "beta": 0.5, "retrieval_count": 0, "omega": 1.0},
            {"s_0": -5.0, "beta": 0.5, "retrieval_count": 0, "omega": 1.0},
            {"s_0": float("nan"), "beta": 0.5, "retrieval_count": 0, "omega": 1.0},
            {"s_0": 24.0, "beta": 0.0, "retrieval_count": 0, "omega": 1.0},
            {"s_0": 24.0, "beta": 0.5, "retrieval_count": -1, "omega": 1.0},
            {"s_0": 24.0, "beta": 0.5, "retrieval_count": True, "omega": 1.0},
            {"s_0": 24.0, "beta": 0.5, "retrieval_count": 0, "omega": 0.0},
        ],
    )
    def test_invalid_stability_parameters_raise(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            compute_stability(**kwargs)

    def test_invalid_timestamps_raise(self) -> None:
        with pytest.raises(ValueError):
            compute_retention(-1.0, 0.0, 0, 1.0)
        with pytest.raises(ValueError):
            compute_retention(5.0, -1.0, 0, 1.0)
        with pytest.raises(ValueError):
            half_life_hours(0.0)

    def test_reinforce_and_consolidate(self) -> None:
        card = _make_card(tier=MemoryTier.EPISODIC, last_access=5.0, retrieval_count=0, omega=2.0)
        assert maybe_consolidate_to_semantic(card, min_retrievals=2) is False
        assert card.tier == MemoryTier.EPISODIC

        reinforce_card(card, access_ts_hours=10.0)
        assert card.retrieval_count == 1
        assert card.last_access_ts_hours == 10.0
        assert maybe_consolidate_to_semantic(card, min_retrievals=2) is False

        reinforce_card(card, access_ts_hours=15.0)
        assert card.retrieval_count == 2
        assert card.last_access_ts_hours == 15.0
        assert maybe_consolidate_to_semantic(card, min_retrievals=2) is True
        assert card.tier == MemoryTier.SEMANTIC

        # Already semantic -> returns False
        assert maybe_consolidate_to_semantic(card, min_retrievals=2) is False

        # Rule tier is never touched
        rule_card = _make_card(tier=MemoryTier.RULE, last_access=5.0, retrieval_count=5, omega=5.0)
        assert maybe_consolidate_to_semantic(rule_card, min_retrievals=2) is False
        assert rule_card.tier == MemoryTier.RULE

        # Causal violation in reinforce_card
        with pytest.raises(ValueError, match="Causal violation"):
            reinforce_card(card, access_ts_hours=14.0)

        # Invalid min_retrievals
        with pytest.raises(ValueError):
            maybe_consolidate_to_semantic(card, min_retrievals=0)
        with pytest.raises(ValueError):
            maybe_consolidate_to_semantic(card, min_retrievals=True)


class TestImportanceEq3:
    def test_tr_lower_handles_dotted_and_dotless_i(self) -> None:
        assert tr_lower("İSTANBUL IĞDIR ŞİFRE") == "istanbul ığdır şifre"

    def test_all_four_omega_levels_english(self) -> None:
        # 5.0: Rule / Prohibition / Architectural decision
        c5 = classify_importance(
            "Never use MySQL in production; always use PostgreSQL instead.",
            language="en",
            created_ts_hours=12.0,
            source_turn_id="D1:1",
            use_nlp_models=False,
        )
        assert c5.omega == OMEGA_RULE == 5.0
        assert c5.tier == MemoryTier.RULE
        assert c5.rule_prop is not None
        assert c5.rule_prop.entity_key == "database"
        assert "mysql" in c5.rule_prop.forbidden_terms
        assert "postgresql" in c5.rule_prop.mandatory_terms
        assert c5.rule_prop.source_turn_id == "D1:1"
        assert c5.rule_prop.omega == 5.0

        # 3.0: Verified fact / non-normative preference
        c3 = classify_importance(
            "I live in Ankara and I prefer dark roast coffee in the morning.",
            language="en",
            use_nlp_models=False,
        )
        assert c3.omega == OMEGA_SEMANTIC == 3.0
        assert c3.tier == MemoryTier.SEMANTIC
        assert c3.rule_prop is None

        # 2.0: Intermediate status of ongoing sub-task
        c2 = classify_importance(
            "Currently working on refactoring the HNSW index module; still debugging latency.",
            language="en",
            use_nlp_models=False,
        )
        assert c2.omega == OMEGA_SUBTASK == 2.0
        assert c2.tier == MemoryTier.EPISODIC
        assert c2.rule_prop is None

        # 1.0: Casual / transient dialogue
        c1 = classify_importance(
            "Hey, thanks a lot! The weather looks nice today.",
            language="en",
            use_nlp_models=False,
        )
        assert c1.omega == OMEGA_CASUAL == 1.0
        assert c1.tier == MemoryTier.EPISODIC
        assert c1.rule_prop is None

        assert {c5.omega, c3.omega, c2.omega, c1.omega} == VALID_OMEGA_VALUES

    def test_all_four_omega_levels_turkish(self) -> None:
        # 5.0: Turkish explicit rule / prohibition
        c5 = classify_importance(
            "Bundan sonra MySQL yerine PostgreSQL kullan, asla şifreleri loglara yazma.",
            language="tr",
            created_ts_hours=24.0,
            source_turn_id="TR1:2",
            use_nlp_models=False,
        )
        assert c5.omega == 5.0
        assert c5.tier == MemoryTier.RULE
        assert c5.rule_prop is not None
        assert c5.rule_prop.entity_key == "database"
        assert "mysql" in c5.rule_prop.forbidden_terms
        assert "postgresql" in c5.rule_prop.mandatory_terms
        assert c5.rule_prop.polarity == "negative"

        # 3.0: Turkish verified fact / preference
        c3 = classify_importance(
            "Eskişehir'de yaşıyorum ve filtre kahveyi tercih ederim.",
            language="tr",
            use_nlp_models=False,
        )
        assert c3.omega == 3.0
        assert c3.tier == MemoryTier.SEMANTIC

        # 2.0: Turkish ongoing sub-task
        c2 = classify_importance(
            "Veri temizleme modülü üzerinde çalışıyorum, testler hala devam ediyor.",
            language="tr",
            use_nlp_models=False,
        )
        assert c2.omega == 2.0
        assert c2.tier == MemoryTier.EPISODIC

        # 1.0: Turkish casual remark
        c1 = classify_importance(
            "Merhaba, bugün hava çok güzel görünüyor.",
            language="tr",
            use_nlp_models=False,
        )
        assert c1.omega == 1.0
        assert c1.tier == MemoryTier.EPISODIC

    def test_conditional_rule_and_classify_turn(self) -> None:
        turn = DialogueTurn(
            turn_id="T_99",
            dialogue_id="TR_001",
            session_id=1,
            turn_index=3,
            speaker="user",
            text="Eğer finans raporu hazırlıyorsan, çıktıları mutlaka JSON formatında oluştur.",
            ts_hours=48.0,
            language="tr",
        )
        res = classify_turn(turn, use_nlp_models=False)
        assert res.omega == 5.0
        assert res.tier == MemoryTier.RULE
        assert res.rule_prop is not None
        assert res.rule_prop.condition.lower().startswith("finans raporu")
        assert "json" in res.rule_prop.mandatory_terms
        assert res.rule_prop.polarity == "positive"

        # Test build_rule_proposition fallback when no explicit keyword precedes term
        prop = build_rule_proposition(
            "Strict compliance with ISO-27001.",
            language="en",
            entities=("iso-27001",),
            concept_roots=("compliance",),
            rule_id="custom_r1",
        )
        assert prop.rule_id == "custom_r1"
        assert prop.entity_key == "iso-27001"
        assert prop.mandatory_terms == ("iso-27001",)
        assert prop.polarity == "positive"

    def test_entity_and_morphological_root_extraction_en_tr(self) -> None:
        # Empty input
        assert extract_entities_and_roots("", language="en", use_nlp_models=False) == ((), ())
        assert extract_entities_and_roots("   ", language="tr", use_nlp_models=False) == ((), ())

        # English entities & roots
        ents_en, roots_en = extract_entities_and_roots(
            "PyTorch models running on PostgreSQL databases improved retrieval benchmarks.",
            language="en",
            use_nlp_models=False,
        )
        assert "pytorch" in ents_en
        assert "postgresql" in ents_en
        assert "model" in roots_en or "benchmark" in roots_en

        # Turkish agglutinative morphology (both fallback and NLP-enabled mode if zemberek is installed)
        ents_tr_fb, roots_tr_fb = extract_entities_and_roots(
            "Ankara'da PostgreSQL'i kullanan sunucularımızdan raporları topladık.",
            language="tr",
            use_nlp_models=False,
        )
        assert "ankara" in ents_tr_fb
        assert "postgresql" in ents_tr_fb
        assert any(r.startswith("sunucu") or r.startswith("rapor") for r in roots_tr_fb)

        # Verify use_nlp_models=True runs cleanly (uses zemberek-python if available, else fallback)
        ents_tr_nlp, roots_tr_nlp = extract_entities_and_roots(
            "Eskişehir'de geliştirilen kütüphanelerden verileri okuyoruz.",
            language="tr",
            use_nlp_models=True,
        )
        assert "eskişehir" in ents_tr_nlp
        assert len(roots_tr_nlp) >= 1

    def test_stemming_and_rule_proposition_edge_cases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from types import SimpleNamespace
        from exomind.cognitive import importance as imp

        # Cover English stemming branches (-ies, -ing doubled consonant, -ed doubled consonant, -es)
        ents, roots = extract_entities_and_roots(
            "Queries running stopped boxes quickly.",
            language="en",
            use_nlp_models=False,
        )
        assert "query" in roots
        assert "run" in roots
        assert "stop" in roots
        assert "box" in roots

        # Cover Stanza pipeline integration path via lightweight mock
        fake_doc = SimpleNamespace(
            ents=[SimpleNamespace(text="OpenAI")],
            sentences=[
                SimpleNamespace(
                    words=[
                        SimpleNamespace(text="OpenAI", lemma="openai", upos="PROPN"),
                        SimpleNamespace(text="released", lemma="release", upos="VERB"),
                        SimpleNamespace(text="models", lemma="model", upos="NOUN"),
                    ]
                )
            ],
        )
        monkeypatch.setattr(imp, "_get_stanza_pipeline", lambda lang: (lambda _txt: fake_doc))
        ents_st, roots_st = extract_entities_and_roots("OpenAI released models.", language="en", use_nlp_models=True)
        assert "openai" in ents_st
        assert "release" in roots_st
        assert "model" in roots_st

        # Cover negative fallback rule proposition & empty entity_key fallback
        prop_neg = build_rule_proposition(
            "Forbidden.",
            language="en",
            entities=(),
            concept_roots=("secret",),
        )
        assert prop_neg.polarity == "negative"
        assert prop_neg.forbidden_terms == ("secret",)

        prop_gen = build_rule_proposition(
            "Rule.",
            language="en",
            entities=(),
            concept_roots=(),
        )
        assert prop_gen.entity_key == "general_rule"

    def test_factual_msc_locomo_vs_phatic_casual_en_tr(self) -> None:
        # Real MSC/LoCoMo declarative biographical/factual turns -> omega = 3.0 (SEMANTIC)
        for fact_en in (
            "I own a Jeep and take it camping on weekends.",
            "I work from 8 to 5 at the downtown clinic.",
            "We went to the pottery workshop together.",
            "Caroline adopted a rescue dog in Seattle.",
        ):
            res = classify_importance(fact_en, language="en", use_nlp_models=False)
            assert res.omega == OMEGA_SEMANTIC == 3.0, f"Expected 3.0 for {fact_en!r}, got {res.omega}"
            assert res.tier == MemoryTier.SEMANTIC

        for fact_tr in (
            "Geçen hafta Ankara'da seramik atölyesine katıldım.",
            "Eskişehir'deki laboratuvarda yeni bir kamera sistemi kuruldu.",
        ):
            res = classify_importance(fact_tr, language="tr", use_nlp_models=False)
            assert res.omega == OMEGA_SEMANTIC == 3.0, f"Expected 3.0 for {fact_tr!r}, got {res.omega}"
            assert res.tier == MemoryTier.SEMANTIC

        # Genuine phatic/casual chatter & filler questions -> omega = 1.0 (EPISODIC)
        for casual_en in (
            "Sounds good, see you later!",
            "How are you doing today?",
            "Thanks a lot!",
        ):
            res = classify_importance(casual_en, language="en", use_nlp_models=False)
            assert res.omega == OMEGA_CASUAL == 1.0, f"Expected 1.0 for {casual_en!r}, got {res.omega}"
            assert res.tier == MemoryTier.EPISODIC

        for casual_tr in (
            "Tamam, görüşürüz!",
            "Nasılsın bugün?",
        ):
            res = classify_importance(casual_tr, language="tr", use_nlp_models=False)
            assert res.omega == OMEGA_CASUAL == 1.0, f"Expected 1.0 for {casual_tr!r}, got {res.omega}"
            assert res.tier == MemoryTier.EPISODIC

    def test_assistant_turns_never_enter_rule_tier_and_meta_words_stripped(self) -> None:
        # Regression test for #51: Assistant/Asistan acknowledgments must NEVER become M_rule (omega=5.0)
        asst_tr = DialogueTurn(
            turn_id="TR_001:T2",
            dialogue_id="TR_001",
            session_id=1,
            turn_index=1,
            speaker="Asistan",
            text="Güncelleme kaydedildi. KuzeyAPI için eski kuralı geçersiz kılıp yeni zorunlu kuralı aktif hale getirdim.",
            ts_hours=1.0,
            language="tr",
        )
        res_tr = classify_turn(asst_tr, use_nlp_models=False)
        assert res_tr.tier == MemoryTier.EPISODIC
        assert res_tr.omega <= 2.0
        assert res_tr.rule_prop is None

        asst_en = DialogueTurn(
            turn_id="EN_001:T2",
            dialogue_id="EN_001",
            session_id=1,
            turn_index=1,
            speaker="assistant",
            text="Rule recorded. I will never use MySQL and always enforce PostgreSQL.",
            ts_hours=1.0,
            language="en",
        )
        res_en = classify_turn(asst_en, use_nlp_models=False)
        assert res_en.tier == MemoryTier.EPISODIC
        assert res_en.omega <= 2.0
        assert res_en.rule_prop is None

        # Inline "Asistan:" prefix also capped even without explicit speaker arg
        res_pref = classify_importance(
            "Asistan: Yeni zorunlu kural aktif edildi.",
            language="tr",
            use_nlp_models=False,
        )
        assert res_pref.tier == MemoryTier.EPISODIC
        assert res_pref.omega <= 2.0
        assert res_pref.rule_prop is None

        # User rule proposition strips meta-words ("güncelleme", "kural", "zorunlu", "aktif")
        prop = build_rule_proposition(
            "Güncelleme: Bundan sonra KuzeyAPI için zorunlu olarak CockroachDB kullan, PostgreSQL kullanma.",
            language="tr",
            entities=("kuzeyapi", "cockroachdb", "postgresql"),
            concept_roots=("güncellem", "kural", "cockroachdb", "postgresql"),
        )
        for bad in ("güncelleme", "güncellem", "kural", "zorunlu", "aktif", "kaydedildi"):
            assert bad not in prop.mandatory_terms
            assert bad not in prop.forbidden_terms
        assert "cockroachdb" in prop.mandatory_terms
        assert "postgresql" in prop.forbidden_terms



