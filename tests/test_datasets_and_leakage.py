"""Tests for dataset loaders, Turkish 50-scenario corpus, and zero-leakage splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tiktoken

from exomind.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn
from exomind.datasets.locomo_loader import (
    _extract_evidence_ids,
    _parse_session_datetime,
    load_locomo_dataset,
)
from exomind.datasets.msc_loader import (
    _extract_preference_rule,
    _session_gap_hours,
    load_msc_dataset,
)
from exomind.datasets.splitter import (
    load_processed_samples,
    save_processed_samples,
    split_by_dialogue_id,
    validate_sample_causality,
)
from exomind.datasets.turkish_rules import load_turkish_rules_dataset


@pytest.mark.skipif(
    not Path("data/processed/manifest.json").exists(),
    reason="Local processed benchmark dataset not present",
)
def test_processed_splits_totals_disjointness_and_zero_leakage() -> None:
    processed_dir = Path("data/processed")
    manifest = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["dialogues"] >= 550
    assert manifest["totals"]["queries"] >= 2200

    global_val_ids: set[str] = set()
    global_test_ids: set[str] = set()
    total_dialogues = 0
    total_queries = 0

    for name in ("msc", "locomo", "tr_rules"):
        val_samples = load_processed_samples(processed_dir / f"{name}_val.jsonl")
        test_samples = load_processed_samples(processed_dir / f"{name}_test.jsonl")

        val_ids = {s.dialogue_id for s in val_samples}
        test_ids = {s.dialogue_id for s in test_samples}
        assert val_ids.isdisjoint(test_ids), f"Split leakage in {name}"
        assert all(s.split == "val" for s in val_samples)
        assert all(s.split == "test" for s in test_samples)

        n_total = len(val_samples) + len(test_samples)
        assert len(val_samples) == max(1, int(round(n_total * 0.20)))

        for sample in val_samples + test_samples:
            validate_sample_causality(sample)
            turn_map = {t.turn_id: t for t in sample.turns}
            for q in sample.queries:
                for gt_tid in q.ground_truth_turn_ids:
                    gt_turn = turn_map[gt_tid]
                    assert gt_turn.ts_hours < q.query_ts_hours
                    assert gt_turn.turn_index < q.turn_index

        global_val_ids.update(val_ids)
        global_test_ids.update(test_ids)
        total_dialogues += n_total
        total_queries += sum(len(s.queries) for s in val_samples + test_samples)

    assert global_val_ids.isdisjoint(global_test_ids)
    assert total_dialogues >= 550
    assert total_queries >= 2200


def test_turkish_50_corpus_requirements() -> None:
    path = Path("data/turkish_rules_50.jsonl")
    raw_records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    samples = load_turkish_rules_dataset(path)
    assert len(samples) == 50
    assert [s.dialogue_id for s in samples] == [f"TR_{i:03d}" for i in range(1, 51)]

    total_queries = sum(len(s.queries) for s in samples)
    assert total_queries >= 120

    override_count = sum(1 for r in raw_records if r.get("has_override"))
    overflow_count = sum(1 for r in raw_records if r.get("has_overflow_rules"))
    assert override_count >= 20
    assert overflow_count >= 10

    enc = tiktoken.get_encoding("cl100k_base")
    verified_overflow = 0
    for rec, sample in zip(raw_records, samples):
        sessions = {t.session_id for t in sample.turns}
        assert 4 <= len(sessions) <= 5
        span_hours = sample.turns[-1].ts_hours - sample.turns[0].ts_hours
        assert 24.0 <= span_hours <= 720.0

        if rec.get("has_overflow_rules"):
            rule_tokens = sum(
                len(enc.encode(t.text))
                for t in sample.turns
                if "kural" in t.text.lower()
            )
            if rule_tokens > 250:
                verified_overflow += 1

        for q in sample.queries:
            assert q.language == "tr"
            assert len(q.ground_truth_turn_ids) >= 1
            assert len(q.ground_truth_rules) >= 1
            for rule in q.ground_truth_rules:
                for req_key in (
                    "rule_id",
                    "must_include_any",
                    "must_not_include",
                    "expected_stance",
                    "superseded_forbidden_terms",
                ):
                    assert req_key in rule

    assert verified_overflow >= 10


def test_splitter_detects_temporal_and_index_leakage(tmp_path: Path) -> None:
    t0 = DialogueTurn("T1", "D1", 1, 0, "user", "Rule A", 0.0, "en")
    t1 = DialogueTurn("T2", "D1", 2, 1, "user", "Later turn", 10.0, "en")

    # Temporal leakage: query_ts_hours <= gt_turn.ts_hours
    bad_time_sample = DialogueBenchmarkSample(
        dialogue_id="D1",
        dataset="msc",
        split="test",
        language="en",
        turns=[t0, t1],
        queries=[
            CausalQuery("Q1", "D1", "What?", 10.0, 2, "en", ("T2",), "Later turn", ())
        ],
    )
    with pytest.raises(AssertionError, match="temporal leakage"):
        validate_sample_causality(bad_time_sample)

    # Index leakage: query.turn_index <= gt_turn.turn_index
    bad_idx_sample = DialogueBenchmarkSample(
        dialogue_id="D1",
        dataset="msc",
        split="test",
        language="en",
        turns=[t0, t1],
        queries=[
            CausalQuery("Q1", "D1", "What?", 15.0, 1, "en", ("T2",), "Later turn", ())
        ],
    )
    with pytest.raises(AssertionError, match="index leakage"):
        validate_sample_causality(bad_idx_sample)

    # Deterministic split & save/load roundtrip
    good_samples = []
    for i in range(5):
        did = f"D{i}"
        s = DialogueBenchmarkSample(
            dialogue_id=did,
            dataset="msc",
            split="test",
            language="en",
            turns=[DialogueTurn(f"{did}_T1", did, 1, 0, "user", "Fact", 0.0, "en")],
            queries=[
                CausalQuery(f"{did}_Q1", did, "Q?", 5.0, 1, "en", (f"{did}_T1",), "Fact", ())
            ],
        )
        good_samples.append(s)

    v1, te1 = split_by_dialogue_id(good_samples, val_ratio=0.2, seed=42)
    v2, te2 = split_by_dialogue_id(good_samples, val_ratio=0.2, seed=42)
    assert [s.dialogue_id for s in v1] == [s.dialogue_id for s in v2]
    assert [s.dialogue_id for s in te1] == [s.dialogue_id for s in te2]

    out = save_processed_samples(v1, tmp_path / "roundtrip.jsonl")
    reloaded = load_processed_samples(out)
    assert len(reloaded) == len(v1)
    assert reloaded[0].dialogue_id == v1[0].dialogue_id

    with pytest.raises(ValueError):
        split_by_dialogue_id(good_samples, val_ratio=1.5)
    with pytest.raises(ValueError):
        split_by_dialogue_id([good_samples[0]])
    with pytest.raises(ValueError):
        split_by_dialogue_id([good_samples[0], good_samples[0]])


def test_locomo_and_msc_loader_helpers_and_errors(tmp_path: Path) -> None:
    assert _parse_session_datetime("1:56 pm on 8 May, 2023") is not None
    assert _parse_session_datetime("invalid date") is None
    assert _parse_session_datetime(None) is None
    assert _extract_evidence_ids(["D1:3; D2:4", "D1:3"]) == ["D1:3", "D2:4"]
    assert _extract_evidence_ids(None) == []

    # Real LoCoMo cached file
    if Path("data/locomo/locomo10.json").exists():
        locomo_samples = load_locomo_dataset("data/locomo/locomo10.json")
        assert len(locomo_samples) == 10
        assert sum(len(s.queries) for s in locomo_samples) > 1500

    with pytest.raises(FileNotFoundError):
        load_locomo_dataset(tmp_path / "missing.json", auto_download=False)

    # MSC time_num / time_unit conversion & preference rule extraction
    assert _session_gap_hours({"time_num": 30, "time_unit": "minutes"}, 1, 2) == pytest.approx(0.5)
    assert _session_gap_hours({"time_num": 3, "time_unit": "days"}, 1, 2) == pytest.approx(72.0)
    assert _session_gap_hours({"time_num": 2, "time_unit": "weeks"}, 1, 2) == pytest.approx(336.0)
    assert _session_gap_hours({}, 1, 2) >= 24.0

    neg_rule = _extract_preference_rule("R1", "I never eat shellfish or peanuts.")
    assert neg_rule is not None and len(neg_rule["must_not_include"]) >= 1
    pos_rule = _extract_preference_rule("R2", "I always prefer dark roast coffee.")
    assert pos_rule is not None and len(pos_rule["must_include_any"]) >= 1
    assert _extract_preference_rule("R3", "Today is Tuesday.") is None

    # Real MSC subset load
    if Path("data/msc").exists():
        msc_small = load_msc_dataset("data/msc", max_dialogues=5)
        assert len(msc_small) == 5

    with pytest.raises(FileNotFoundError):
        load_msc_dataset(tmp_path / "empty_msc", auto_download=False)
    with pytest.raises(FileNotFoundError):
        load_turkish_rules_dataset(tmp_path / "missing_tr.jsonl")


def test_loader_cache_hits_and_edge_cases(tmp_path: Path) -> None:
    from exomind.datasets.locomo_loader import download_locomo
    from exomind.datasets.msc_loader import _parse_dialogue_chain, download_msc

    # Cache hit paths (no network call when cached files exist)
    if Path("data/locomo/locomo10.json").exists():
        assert download_locomo("data/locomo/locomo10.json").exists()
    if Path("data/msc").exists():
        assert download_msc("data/msc").exists()
    with pytest.raises(ValueError):
        download_msc(tmp_path / "msc_bad", splits=("nonexistent",))

    # MSC fallback query path when personas are empty
    rows = [
        {
            "dialoug_id": 99,
            "session_id": 0,
            "persona1": [],
            "persona2": [],
            "dialogue": [
                "I built a wooden sailboat in Michigan last summer.",
                "That sounds amazing, woodworking takes serious patience.",
                "I also restore antique bicycles during winter months.",
                "Do you sell the bicycles or keep them in your garage?",
            ],
            "speaker": ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"],
        },
        {
            "dialoug_id": 99,
            "session_id": 1,
            "time_num": "bad_val",
            "time_unit": "days",
            "persona1": [],
            "persona2": [],
            "dialogue": [
                "How did your weekend trip go?",
                "It rained all afternoon so we stayed indoors.",
            ],
            "speaker": ["Speaker 1", "Speaker 2"],
        },
    ]
    parsed = _parse_dialogue_chain("msc_edge_99", 99, rows)
    assert parsed is not None
    assert len(parsed.queries) == 2
    assert _parse_dialogue_chain("msc_single", 1, [rows[0]]) is None

    # Turkish rules causality ValueError path
    bad_tr = tmp_path / "bad_tr.jsonl"
    bad_record = {
        "dialogue_id": "TR_BAD",
        "turns": [
            {
                "turn_id": "TR_BAD_S1_T01",
                "session_id": 1,
                "turn_index": 0,
                "speaker": "user",
                "text": "Kesin kural: X kullan.",
                "ts_hours": 10.0,
            }
        ],
        "queries": [
            {
                "query_id": "TR_BAD_Q1",
                "text": "Ne kullan?",
                "query_ts_hours": 5.0,
                "turn_index": 1,
                "ground_truth_turn_ids": ["TR_BAD_S1_T01"],
                "ground_truth_answer": "X",
                "ground_truth_rules": [],
            }
        ],
    }
    bad_tr.write_text(json.dumps(bad_record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Causality error"):
        load_turkish_rules_dataset(bad_tr)

