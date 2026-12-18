"""Loader and downloader for Meta Multi-Session Chat (MSC, Xu et al., ACL 2022).

Downloads the official ungated HuggingFace Parquet splits of
``nayohan/multi_session_chat`` into ``data/msc/`` and builds causally grounded
multi-session ``DialogueBenchmarkSample`` chains with monotonic ``ts_hours``.
"""

from __future__ import annotations

import re
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from exomind.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn
from exomind.datasets.splitter import validate_sample_causality

DEFAULT_MSC_DIR = Path("data") / "msc"

MSC_PARQUET_URLS: dict[str, str] = {
    "test": (
        "https://huggingface.co/datasets/nayohan/multi_session_chat/resolve/"
        "refs%2Fconvert%2Fparquet/default/test/0000.parquet"
    ),
    "validation": (
        "https://huggingface.co/datasets/nayohan/multi_session_chat/resolve/"
        "refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
    ),
}

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "for", "from", "get",
        "got", "had", "has", "have", "having", "he", "her", "here", "hers", "him",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "know",
        "like", "ll", "m", "me", "more", "my", "no", "not", "now", "of", "on",
        "one", "or", "other", "our", "out", "really", "re", "s", "so", "some",
        "t", "that", "the", "their", "them", "then", "there", "these", "they",
        "think", "this", "to", "too", "up", "ve", "very", "want", "was", "we",
        "well", "were", "what", "when", "where", "which", "who", "will", "with",
        "would", "yes", "you", "your", "yeah", "oh", "hi", "hello", "hey", "good",
        "great", "nice", "pretty", "much", "also", "going", "actually",
    }
)

_UNIT_TO_HOURS = {
    "minute": 1.0 / 60.0,
    "minutes": 1.0 / 60.0,
    "min": 1.0 / 60.0,
    "hour": 1.0,
    "hours": 1.0,
    "hr": 1.0,
    "day": 24.0,
    "days": 24.0,
    "week": 168.0,
    "weeks": 168.0,
    "month": 720.0,
    "months": 720.0,
}

_NEG_PREF_RE = re.compile(
    r"\b(?:i\s+don'?t|i\s+do\s+not|i\s+never|i\s+hate|i\s+can'?t|i\s+cannot|i\s+avoid)\s+([a-z0-9\s'-]{3,40})",
    re.IGNORECASE,
)
_POS_PREF_RE = re.compile(
    r"\b(?:i\s+always|i\s+only|i\s+love|my\s+favorite\s+\w+\s+is|i\s+prefer)\s+([a-z0-9\s'-]{3,40})",
    re.IGNORECASE,
)


def download_msc(
    output_dir: str | Path = DEFAULT_MSC_DIR,
    splits: tuple[str, ...] = ("test", "validation"),
    force: bool = False,
) -> Path:
    """Download ``nayohan/multi_session_chat`` Parquet files into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if split not in MSC_PARQUET_URLS:
            raise ValueError(f"Unsupported MSC split: {split}")
        dest = out / f"{split}.parquet"
        if dest.exists() and dest.stat().st_size > 10_000 and not force:
            continue
        req = urllib.request.Request(
            MSC_PARQUET_URLS[split],
            headers={"User-Agent": "exomind/0.6.2 (TUBITAK-2209A research)"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())
    return out


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def _session_gap_hours(row: dict[str, Any], dialoug_num: int, session_pos: int) -> float:
    """Extract real ``time_num``/``time_unit`` gap when present, else deterministic gap."""
    time_num = row.get("time_num")
    time_unit = row.get("time_unit")
    if time_num is not None and time_unit:
        try:
            mult = _UNIT_TO_HOURS.get(str(time_unit).strip().lower())
            val = float(time_num)
            if mult is not None and val > 0:
                return max(0.5, val * mult)
        except (TypeError, ValueError):
            pass
    # Deterministic realistic multi-session gap (24h to 168h)
    base_schedule = (24.0, 48.0, 72.0, 120.0, 168.0)
    base = base_schedule[(session_pos - 1) % len(base_schedule)]
    jitter = float((dialoug_num * 7 + session_pos * 13) % 24)
    return base + jitter


def _extract_preference_rule(
    rule_id: str, persona_or_turn: str
) -> dict[str, Any] | None:
    """Create a gold rule rubric when an explicit user constraint/preference appears."""
    neg_m = _NEG_PREF_RE.search(persona_or_turn)
    if neg_m:
        phrase = neg_m.group(1).strip(" .,!?;:")
        tokens = [w for w in re.findall(r"[a-zA-Z]{3,}", phrase) if w.lower() not in _STOPWORDS]
        if tokens:
            return {
                "rule_id": rule_id,
                "must_include_any": [],
                "must_not_include": [" ".join(tokens[:2])],
                "expected_stance": persona_or_turn.strip(),
                "superseded_forbidden_terms": [],
            }

    pos_m = _POS_PREF_RE.search(persona_or_turn)
    if pos_m:
        phrase = pos_m.group(1).strip(" .,!?;:")
        tokens = [w for w in re.findall(r"[a-zA-Z]{3,}", phrase) if w.lower() not in _STOPWORDS]
        if tokens:
            return {
                "rule_id": rule_id,
                "must_include_any": [tokens[0]],
                "must_not_include": [],
                "expected_stance": persona_or_turn.strip(),
                "superseded_forbidden_terms": [],
            }
    return None


def _build_query_text(speaker: str, fact_or_turn: str, keywords: list[str]) -> str:
    """Build a natural cross-session recall question probing a prior-session fact."""
    kw_str = ", ".join(keywords[:3]) if keywords else "their background"
    lowered = fact_or_turn.lower()
    if any(w in lowered for w in ("don't", "do not", "never", "hate", "avoid", "can't")):
        return (
            f"Based on earlier sessions, what constraint or dislike did {speaker} "
            f"express regarding {kw_str}?"
        )
    if any(w in lowered for w in ("love", "enjoy", "favorite", "hobby", "hobbies", "prefer")):
        return (
            f"What preference or hobby did {speaker} mention in an earlier session "
            f"about {kw_str}?"
        )
    return (
        f"What specific detail did {speaker} share in an earlier session "
        f"related to {kw_str}?"
    )


def _parse_dialogue_chain(
    dialogue_id: str,
    dialoug_num: int,
    session_rows: list[dict[str, Any]],
) -> DialogueBenchmarkSample | None:
    """Convert one multi-session MSC chain into a causal DialogueBenchmarkSample."""
    session_rows.sort(key=lambda r: int(r.get("session_id", 0)))
    if len(session_rows) < 2:
        return None

    turns: list[DialogueTurn] = []
    turn_index = 0
    current_ts = 0.0

    for s_pos, row in enumerate(session_rows, start=1):
        if s_pos > 1:
            current_ts += _session_gap_hours(row, dialoug_num, s_pos)
        utterances = row.get("dialogue") or []
        speakers = row.get("speaker") or []
        if not utterances:
            continue

        for u_idx, utt in enumerate(utterances):
            text = str(utt or "").strip()
            if not text:
                continue
            spk = (
                str(speakers[u_idx]).strip()
                if u_idx < len(speakers) and speakers[u_idx]
                else f"Speaker {(u_idx % 2) + 1}"
            )
            ts_h = round(current_ts + u_idx * 0.02, 4)
            turns.append(
                DialogueTurn(
                    turn_id=f"{dialogue_id}_S{s_pos}_T{u_idx + 1:02d}",
                    dialogue_id=dialogue_id,
                    session_id=s_pos,
                    turn_index=turn_index,
                    speaker=spk,
                    text=text,
                    ts_hours=ts_h,
                    language="en",
                )
            )
            turn_index += 1

        if turns:
            current_ts = turns[-1].ts_hours

    if len(turns) < 6:
        return None

    # Map each session to its final turn for strict intermediate-boundary placement
    session_end_turn: dict[int, DialogueTurn] = {}
    for t in turns:
        session_end_turn[t.session_id] = t

    last_session = turns[-1].session_id
    last_ts = turns[-1].ts_hours

    def _query_boundary(gt_turn: DialogueTurn, q_num: int) -> tuple[float, int]:
        """Place query at an intermediate session boundary (>= 1 session after gt_turn)
        or after the final session, preserving strict causal ordering."""
        target_session = min(gt_turn.session_id + 1, last_session)
        if target_session < last_session and target_session in session_end_turn:
            end_turn = session_end_turn[target_session]
            # Strictly after end_turn, strictly before next session's first turn
            return round(end_turn.ts_hours + 0.5 + q_num * 0.01, 4), end_turn.turn_index + 1
        return round(last_ts + 1.0 + q_num * 0.25, 4), turn_index + q_num

    # Extract initial (s=1) AND newly evolved intermediate-session (s=2..N) persona facts
    seen_personas: dict[str, set[str]] = {"Speaker 1": set(), "Speaker 2": set()}
    evolved_candidates: list[tuple[int, str, str]] = []
    for s_pos, row in enumerate(session_rows, start=1):
        for field_name, spk_label in (("persona1", "Speaker 1"), ("persona2", "Speaker 2")):
            raw_list = row.get(field_name) or []
            current_set: list[str] = [str(p).strip() for p in raw_list if str(p).strip()]
            for fact in current_set:
                if fact not in seen_personas[spk_label]:
                    seen_personas[spk_label].add(fact)
                    evolved_candidates.append((s_pos, spk_label, fact))

    # Prioritize newly evolved intermediate-session facts (s_pos >= 2) alongside 1 Session-1 fact
    init_facts = [c for c in evolved_candidates if c[0] == 1]
    later_facts = [c for c in evolved_candidates if c[0] >= 2]
    ordered_candidates = later_facts + init_facts

    queries: list[CausalQuery] = []
    used_gt_turns: set[str] = set()
    q_counter = 0
    max_queries_per_dialogue = 4
    init_fact_used = 0

    for intro_session, spk, p_fact in ordered_candidates:
        if q_counter >= max_queries_per_dialogue:
            break
        if intro_session == 1 and init_fact_used >= 1 and later_facts:
            continue
        p_toks = _content_tokens(p_fact)
        if not p_toks:
            continue

        # Search turns up to intro_session (preferring recent turns with highest lexical overlap)
        best_turn: DialogueTurn | None = None
        best_score: tuple[int, int] = (0, -1)
        for t in turns:
            if t.session_id > intro_session:
                continue
            if t.turn_id in used_gt_turns:
                continue
            if t.speaker.lower() != spk.lower():
                continue
            overlap = len(p_toks.intersection(_content_tokens(t.text)))
            if overlap <= 0:
                continue
            score = (overlap, t.session_id)
            if score > best_score:
                best_score = score
                best_turn = t

        if best_turn is not None:
            q_counter += 1
            if intro_session == 1:
                init_fact_used += 1
            used_gt_turns.add(best_turn.turn_id)
            shared_kw = sorted(p_toks.intersection(_content_tokens(best_turn.text)))
            if not shared_kw:
                shared_kw = sorted(p_toks)[:3]
            q_ts, q_tidx = _query_boundary(best_turn, q_counter)
            rule = _extract_preference_rule(f"{dialogue_id}_R{q_counter}", p_fact)
            queries.append(
                CausalQuery(
                    query_id=f"{dialogue_id}_q{q_counter:02d}",
                    dialogue_id=dialogue_id,
                    text=_build_query_text(spk, p_fact, shared_kw),
                    query_ts_hours=q_ts,
                    turn_index=q_tidx,
                    language="en",
                    ground_truth_turn_ids=(best_turn.turn_id,),
                    ground_truth_answer=best_turn.text,
                    ground_truth_rules=(rule,) if rule is not None else (),
                )
            )

    # Ensure at least 2 causal cross-session queries per dialogue using informative prior turns
    if len(queries) < 2:
        prior_turns = [t for t in turns if t.session_id < last_session] or turns[:-2]
        ranked_early = sorted(
            (t for t in prior_turns if t.turn_id not in used_gt_turns),
            key=lambda t: len(_content_tokens(t.text)),
            reverse=True,
        )
        for cand in ranked_early:
            if len(queries) >= 2:
                break
            toks = sorted(_content_tokens(cand.text))
            if len(toks) < 2:
                continue
            q_counter += 1
            used_gt_turns.add(cand.turn_id)
            q_ts, q_tidx = _query_boundary(cand, q_counter)
            rule = _extract_preference_rule(f"{dialogue_id}_R{q_counter}", cand.text)
            queries.append(
                CausalQuery(
                    query_id=f"{dialogue_id}_q{q_counter:02d}",
                    dialogue_id=dialogue_id,
                    text=_build_query_text(cand.speaker, cand.text, toks[:3]),
                    query_ts_hours=q_ts,
                    turn_index=q_tidx,
                    language="en",
                    ground_truth_turn_ids=(cand.turn_id,),
                    ground_truth_answer=cand.text,
                    ground_truth_rules=(rule,) if rule is not None else (),
                )
            )

    if not queries:
        return None

    # Sort queries in chronological causal order
    queries.sort(key=lambda q: (q.query_ts_hours, q.turn_index))

    sample = DialogueBenchmarkSample(
        dialogue_id=dialogue_id,
        dataset="msc",
        split="test",
        language="en",
        turns=turns,
        queries=queries,
    )
    validate_sample_causality(sample)
    return sample


def load_msc_dataset(
    msc_dir: str | Path = DEFAULT_MSC_DIR,
    max_dialogues: int = 520,
    auto_download: bool = False,
) -> list[DialogueBenchmarkSample]:
    """Load real MSC multi-session chains from cached HuggingFace Parquet splits."""
    base = Path(msc_dir)
    parquet_files = [base / "test.parquet", base / "validation.parquet"]
    if not any(p.exists() for p in parquet_files):
        if auto_download:
            download_msc(base)
        else:
            raise FileNotFoundError(
                f"No MSC Parquet files found in {base}. Run download_msc() first."
            )

    samples: list[DialogueBenchmarkSample] = []
    for pfile in parquet_files:
        if not pfile.exists():
            continue
        split_tag = pfile.stem
        rows = pq.read_table(pfile).to_pylist()

        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            # Official nayohan/multi_session_chat column is spelled 'dialoug_id'
            raw_did = r.get("dialoug_id", r.get("dialogue_id"))
            if raw_did is None:
                continue
            grouped[int(raw_did)].append(r)

        for raw_did in sorted(grouped.keys()):
            if len(samples) >= max_dialogues:
                return samples
            dialogue_id = f"msc_{split_tag}_{raw_did:04d}"
            sample = _parse_dialogue_chain(dialogue_id, raw_did, grouped[raw_did])
            if sample is not None:
                samples.append(sample)

    return samples
