"""Unit tests for tokenization, SHA-256 embedding cache, Markdown cards, SQLite FTS5, and FAISS HNSW causal filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from exomind.config import StorageConfig
from exomind.contracts import MemoryCard, MemoryTier, RuleProposition
from exomind.embeddings.bge_m3 import BGEM3Encoder, EmbeddingCache, HashEmbeddingProvider, l2_normalize, text_sha256
from exomind.storage.hnsw_index import CausalHNSWIndex
from exomind.storage.markdown_cards import MarkdownCardStore
from exomind.storage.sqlite_fts import SQLiteFTSStore, infer_card_turn_index
from exomind.tokenization import HFTokenizerWrapper, TiktokenCounter, count_tokens, get_default_tokenizer


def _make_card(
    card_id: str,
    dialogue_id: str,
    text: str,
    ts: float,
    turn_index: int,
    tier: MemoryTier = MemoryTier.EPISODIC,
    rule_prop: RuleProposition | None = None,
) -> MemoryCard:
    return MemoryCard(
        card_id=card_id,
        dialogue_id=dialogue_id,
        tier=tier,
        text=text,
        token_count=count_tokens(text),
        created_ts_hours=ts,
        last_access_ts_hours=ts,
        retrieval_count=0,
        omega=1.0 if rule_prop is None else rule_prop.omega,
        entities=("Eskişehir", "Python"),
        concept_roots=("yapay_zeka",),
        source_turn_ids=(f"{dialogue_id}_t{turn_index}",),
        rule_prop=rule_prop,
        metadata={"turn_index": turn_index},
    )


def test_tiktoken_deterministic_and_turkish() -> None:
    tok = TiktokenCounter("cl100k_base")
    sample = "Merhaba Cem! Eskişehir Osmangazi Üniversitesi'nde çalışma kuralları çok önemli."
    c1 = tok.count_tokens(sample)
    c2 = tok.count_tokens(sample)
    assert c1 == c2 and c1 > 0
    truncated = tok.truncate(sample, 5)
    assert tok.count_tokens(truncated) <= 5
    assert tok.count_tokens("") == 0
    assert tok.truncate(sample, 0) == ""


def test_embedding_cache_and_l2_norm(tmp_path: Path) -> None:
    cache_dir = tmp_path / "emb_cache"
    provider = HashEmbeddingProvider(dim=64, cache_dir=cache_dir)
    texts = [
        "Fıstık alerjim var, asla fıstık önerme.",
        "I am allergic to peanuts; never recommend peanuts.",
        "Fıstık alerjim var, asla fıstık önerme.",  # duplicate tests dedup
    ]
    vecs = provider.encode(texts)
    assert vecs.shape == (3, 64)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert np.allclose(vecs[0], vecs[2], atol=1e-6)

    # Verify deterministic cache hit and NPZ round-trip
    cache = EmbeddingCache(cache_dir)
    assert cache.count() == 2
    npz_path = tmp_path / "export.npz"
    exported = cache.export_npz(npz_path)
    assert exported == 2

    cache2 = EmbeddingCache(tmp_path / "emb_cache_2")
    imported = cache2.import_npz(npz_path)
    assert imported == 2
    k0 = text_sha256(provider.model_name, texts[0])
    got = cache2.get_many([k0])
    assert k0 in got and np.allclose(got[k0], vecs[0], atol=1e-6)
    assert np.allclose(np.linalg.norm(l2_normalize(np.array([3.0, 4.0]))), 1.0)


def test_markdown_card_roundtrip_utf8_with_rule(tmp_path: Path) -> None:
    store = MarkdownCardStore(tmp_path / "cards")
    rp = RuleProposition(
        rule_id="r1",
        entity_key="fıstık_alerjisi",
        condition="yemek önerisi istendiğinde",
        consequence="fıstık içeren tarif verme",
        mandatory_terms=("alerji",),
        forbidden_terms=("fıstık", "yer fıstığı"),
        polarity="negative",
        raw_text="Fıstık alerjim var, asla fıstık önerme.",
        omega=2.0,
        created_ts_hours=1.5,
        last_triggered_ts_hours=1.5,
        active=True,
        superseded_by=None,
        source_turn_id="d1_t0",
    )
    card = _make_card(
        card_id="c_rule_1",
        dialogue_id="dlg_tr_01",
        text="Fıstık alerjim var, asla fıstık önerme.\nİkinci satır: Şekerli tatlı da olmasın.",
        ts=1.5,
        turn_index=0,
        tier=MemoryTier.RULE,
        rule_prop=rp,
    )
    path = store.save_card(card)
    assert path.exists()

    loaded = store.load_card("dlg_tr_01", "c_rule_1")
    assert loaded is not None
    assert loaded.card_id == card.card_id
    assert loaded.tier == MemoryTier.RULE
    assert loaded.text == card.text
    assert loaded.rule_prop is not None
    assert loaded.rule_prop.forbidden_terms == ("fıstık", "yer fıstığı")
    assert loaded.entities == ("Eskişehir", "Python")


def test_sqlite_fts_strict_causal_filter(tmp_path: Path) -> None:
    store = SQLiteFTSStore(tmp_path / "fts.db")
    c_past = _make_card("c0", "d1", "Geçmişte fıstık alerjisi bildirildi.", ts=10.0, turn_index=1)
    c_same_ts = _make_card("c1", "d1", "Aynı zaman damgasında fıstık sızıntısı.", ts=20.0, turn_index=2)
    c_same_turn = _make_card("c2", "d1", "Aynı turda fıstık sızıntısı.", ts=15.0, turn_index=5)
    c_future = _make_card("c3", "d1", "Gelecekte fıstık sızıntısı.", ts=30.0, turn_index=6)
    c_other_dlg = _make_card("c4", "d2", "Başka diyalogda fıstık.", ts=5.0, turn_index=0)

    store.upsert_cards([c_past, c_same_ts, c_same_turn, c_future, c_other_dlg])

    # Query at ts=20.0, turn_index=5 -> ONLY c0 strictly satisfies ts < 20.0 AND turn_index < 5
    causal = store.get_causal_cards("d1", query_ts_hours=20.0, query_turn_index=5)
    assert [c.card_id for c in causal] == ["c0"]

    fts_hits = store.search_fts("d1", "fıstık", query_ts_hours=20.0, query_turn_index=5, limit=10)
    assert [c.card_id for c, _ in fts_hits] == ["c0"]


def test_hnsw_strict_causal_filtering_and_persistence(tmp_path: Path) -> None:
    provider = HashEmbeddingProvider(dim=64)
    index = CausalHNSWIndex(dim=64, m=16, ef_construction=64, ef_search=32)

    cards = [
        _make_card("c_past_rel", "d1", "Eskişehir'de kahve içmeyi severim.", ts=1.0, turn_index=1),
        _make_card("c_past_irr", "d1", "Kuantum mekaniği denklemleri karmaşıktır.", ts=2.0, turn_index=2),
        _make_card("c_same_ts", "d1", "Eskişehir'de kahve içmeyi severim.", ts=10.0, turn_index=3),
        _make_card("c_same_turn", "d1", "Eskişehir'de kahve içmeyi severim.", ts=5.0, turn_index=4),
        _make_card("c_future", "d1", "Eskişehir'de kahve içmeyi severim.", ts=15.0, turn_index=8),
        _make_card("c_other_dlg", "d2", "Eskişehir'de kahve içmeyi severim.", ts=1.0, turn_index=0),
    ]
    vecs = provider.encode([c.text for c in cards])
    index.add_cards(cards, vecs)

    q_vec = provider.encode_one("Eskişehir'de kahve içmeyi severim.")
    hits = index.search_causal(
        query_vector=q_vec,
        dialogue_id="d1",
        query_ts_hours=10.0,
        query_turn_index=4,
        top_k=5,
    )
    hit_ids = [cid for cid, _ in hits]
    assert "c_past_rel" in hit_ids
    assert hit_ids[0] == "c_past_rel"
    # Strictly no future / same-ts / same-turn / other-dialogue leakage
    assert set(hit_ids).issubset({"c_past_rel", "c_past_irr"})

    # Persistence round-trip
    prefix = tmp_path / "hnsw_store" / "index"
    index.save(prefix)
    reloaded = CausalHNSWIndex.load(prefix)
    hits2 = reloaded.search_causal(
        query_vector=q_vec,
        dialogue_id="d1",
        query_ts_hours=10.0,
        query_turn_index=4,
        top_k=5,
    )
    assert [cid for cid, _ in hits2] == hit_ids


def test_hf_tokenizer_wrapper_and_config_paths(tmp_path: Path) -> None:
    class _FakeHF:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(i) for i in ids)

    hf = HFTokenizerWrapper(_FakeHF())
    assert hf.count_tokens("") == 0
    assert hf.decode([]) == ""
    assert hf.truncate("abcdef", 3) == "abc"
    assert hf.truncate("ab", 5) == "ab"
    assert hf.truncate("abc", 0) == ""

    default_tok = get_default_tokenizer()
    assert default_tok.decode(default_tok.encode("hello")) == "hello"
    assert default_tok.decode([]) == ""

    scfg = StorageConfig(root_dir=tmp_path)
    assert scfg.cards_dir == tmp_path / "cards"
    assert scfg.sqlite_path == tmp_path / "exomind_fts.db"


def test_bge_m3_encoder_mocked_and_cache_hit(tmp_path: Path) -> None:
    class _FakeST:
        def __init__(self) -> None:
            self.calls = 0
            self.max_seq_length = 512

        def get_sentence_embedding_dimension(self) -> int:
            return 8

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            self.calls += 1
            out = []
            for i, t in enumerate(texts):
                v = np.arange(1, 9, dtype=np.float32) + float(len(t) + i)
                out.append(v)
            return np.vstack(out)

    enc = BGEM3Encoder(device="cpu", use_fp16=False, cache_dir=tmp_path / "bge_cache")
    fake = _FakeST()
    enc._model = fake  # inject mock model to avoid downloading 2GB in unit test

    assert enc.encode([]).shape == (0, 1024)
    v1 = enc.encode(["merhaba dünya", "hello world"])
    assert v1.shape == (2, 8)
    assert enc.dimension == 8
    assert fake.calls == 1
    assert np.allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)

    # Second call with same texts hits SHA-256 SQLite cache -> model.encode NOT called again
    v2 = enc.encode_one("merhaba dünya")
    assert fake.calls == 1
    assert np.allclose(v2, v1[0], atol=1e-6)


def test_markdown_and_sqlite_extra_operations(tmp_path: Path) -> None:
    md_store = MarkdownCardStore(tmp_path / "md_cards")
    assert md_store.load_card("missing_dlg", "missing_card") is None
    assert md_store.load_dialogue_cards("missing_dlg") == []
    assert md_store.delete_card("missing_dlg", "missing_card") is False
    assert md_store.list_card_paths("missing_dlg") == []

    c1 = _make_card("c1", "d1", "İlk kart", ts=1.0, turn_index=0)
    c2 = _make_card("c2", "d1", "İkinci kart", ts=2.0, turn_index=1)
    md_store.save_card(c1)
    md_store.save_card(c2)
    assert len(md_store.load_dialogue_cards("d1")) == 2
    assert len(md_store.list_card_paths()) == 2
    assert md_store.delete_card("d1", "c1") is True
    assert len(md_store.list_card_paths("d1")) == 1

    # SQLite extra operations: infer_card_turn_index, update_access, deactivate_rule, count, tiers
    fts = SQLiteFTSStore(tmp_path / "extra.db")
    rp = RuleProposition(
        rule_id="rule_x",
        entity_key="db",
        condition="",
        consequence="use postgres",
        mandatory_terms=("postgres",),
        forbidden_terms=("mysql",),
        polarity="negative",
        raw_text="Never use mysql",
        omega=5.0,
        created_ts_hours=1.0,
        last_triggered_ts_hours=1.0,
        active=True,
    )
    c_rule = MemoryCard(
        card_id="cr1",
        dialogue_id="d1",
        tier=MemoryTier.RULE,
        text="Never use mysql",
        token_count=4,
        created_ts_hours=1.0,
        last_access_ts_hours=1.0,
        source_turn_ids=("d1_t2",),
        rule_prop=rp,
        metadata={},
    )
    assert infer_card_turn_index(c_rule) == 2
    fts.upsert_card(c_rule)
    assert fts.count() == 1
    assert fts.count("d1") == 1
    assert fts.get_card("nonexistent") is None

    fts.update_access("cr1", 10.0)
    updated = fts.get_card("cr1")
    assert updated is not None and updated.retrieval_count == 1
    assert len(fts.get_causal_cards("d1", 20.0, 5, tiers=[MemoryTier.RULE], active_rules_only=True)) == 1
    assert len(fts.search_fts("d1", "mysql", 20.0, 5, tiers=[MemoryTier.RULE])) == 1
    assert fts.search_fts("d1", "!", 20.0, 5) == []

    assert fts.deactivate_rule("rule_x", superseded_by="rule_y") == 1
    assert len(fts.get_causal_cards("d1", 20.0, 5, active_rules_only=True)) == 0

