"""Loader and downloader for the official LoCoMo benchmark (Maharana et al., ACL 2024)."""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from exomind.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn
from exomind.datasets.splitter import validate_sample_causality

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEFAULT_LOCOMO_PATH = Path("data") / "locomo" / "locomo10.json"

_DATE_FORMATS = (
    "%I:%M %p on %d %B, %Y",
    "%I:%M %p on %d %b, %Y",
    "%H:%M on %d %B, %Y",
    "%I:%M %p, %d %B, %Y",
    "%d %B, %Y",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
)


def download_locomo(
    output_path: str | Path = DEFAULT_LOCOMO_PATH,
    url: str = LOCOMO_URL,
    force: bool = False,
) -> Path:
    """Download official ``locomo10.json`` if not already cached locally."""
    path = Path(output_path)
    if path.exists() and path.stat().st_size > 1024 and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "exomind/0.6.3 (TUBITAK-2209A research)"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    path.write_bytes(data)
    return path


def _parse_session_datetime(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip())
    # Normalize "am"/"pm" spacing if needed
    cleaned = re.sub(r"(\d)(am|pm)\b", r"\1 \2", cleaned, flags=re.IGNORECASE)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def _extract_evidence_ids(raw_evidence: Any) -> list[str]:
    """Extract normalized dia_id tokens (e.g. 'D1:3') from LoCoMo evidence field."""
    if not raw_evidence:
        return []
    items = raw_evidence if isinstance(raw_evidence, list) else [raw_evidence]
    found: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not item:
            continue
        for token in re.findall(r"D\d+:\d+", str(item)):
            if token not in seen:
                seen.add(token)
                found.append(token)
    return found


def load_locomo_dataset(
    json_path: str | Path = DEFAULT_LOCOMO_PATH,
    auto_download: bool = False,
) -> list[DialogueBenchmarkSample]:
    """Parse all 10 LoCoMo multi-session conversations into causal samples.

    Converts real session date-time strings into monotonically increasing
    ``ts_hours`` relative to session 1 start, preserves exact ``dia_id``
    turn IDs (e.g. ``D1:3``), and retains every QA query that has at least
    one valid ground-truth evidence turn strictly prior to the query.
    """
    path = Path(json_path)
    if not path.exists():
        if auto_download:
            download_locomo(path)
        else:
            raise FileNotFoundError(
                f"LoCoMo file not found at {path}. Run download_locomo() first."
            )

    with path.open("r", encoding="utf-8") as fh:
        raw_conversations: list[dict[str, Any]] = json.load(fh)

    samples: list[DialogueBenchmarkSample] = []
    for conv_idx, item in enumerate(raw_conversations, start=1):
        sample_id = str(item.get("sample_id") or f"locomo_{conv_idx:02d}")
        dialogue_id = f"locomo_{sample_id}" if not sample_id.startswith("locomo") else sample_id
        conv: dict[str, Any] = item.get("conversation", {})

        # Discover numbered sessions: session_1, session_2, ...
        session_nums = sorted(
            int(m.group(1))
            for key in conv.keys()
            if (m := re.fullmatch(r"session_(\d+)", key)) is not None
        )

        turns: list[DialogueTurn] = []
        turn_id_set: set[str] = set()
        base_dt: datetime | None = None
        current_ts_hours = 0.0
        turn_index = 0

        for s_num in session_nums:
            session_turns = conv.get(f"session_{s_num}") or []
            if not isinstance(session_turns, list) or not session_turns:
                continue

            dt = _parse_session_datetime(conv.get(f"session_{s_num}_date_time"))
            if dt is not None:
                if base_dt is None:
                    base_dt = dt
                    session_start_hours = 0.0
                else:
                    delta_h = (dt - base_dt).total_seconds() / 3600.0
                    session_start_hours = max(delta_h, current_ts_hours + 1.0)
            else:
                session_start_hours = 0.0 if turn_index == 0 else current_ts_hours + 24.0

            current_ts_hours = session_start_hours
            for t_pos, raw_turn in enumerate(session_turns):
                dia_id = str(raw_turn.get("dia_id") or f"D{s_num}:{t_pos + 1}").strip()
                if dia_id in turn_id_set:
                    dia_id = f"{dia_id}_dup{turn_index}"
                speaker = str(raw_turn.get("speaker") or "Speaker").strip()
                text = str(raw_turn.get("text") or "").strip()
                blip = str(raw_turn.get("blip_caption") or "").strip()
                if blip:
                    text = f"{text} [Image: {blip}]".strip()
                if not text:
                    text = "[empty utterance]"

                ts_h = round(current_ts_hours + t_pos * 0.01, 4)
                turns.append(
                    DialogueTurn(
                        turn_id=dia_id,
                        dialogue_id=dialogue_id,
                        session_id=s_num,
                        turn_index=turn_index,
                        speaker=speaker,
                        text=text,
                        ts_hours=ts_h,
                        language="en",
                    )
                )
                turn_id_set.add(dia_id)
                turn_index += 1

            if turns:
                current_ts_hours = turns[-1].ts_hours

        if not turns:
            continue

        # Parse QA queries with valid evidence strictly prior to query timestamp
        last_dialogue_ts = turns[-1].ts_hours
        qa_list: list[dict[str, Any]] = item.get("qa") or []
        queries: list[CausalQuery] = []

        for q_idx, qa in enumerate(qa_list, start=1):
            question = str(qa.get("question") or "").strip()
            if not question:
                continue
            evidence_ids = [
                ev for ev in _extract_evidence_ids(qa.get("evidence")) if ev in turn_id_set
            ]
            if not evidence_ids:
                continue

            raw_answer = qa.get("answer")
            if raw_answer is None:
                raw_answer = qa.get("adversarial_answer", "")
            answer_str = str(raw_answer).strip()

            query_ts = round(last_dialogue_ts + 1.0 + q_idx * 0.01, 4)
            queries.append(
                CausalQuery(
                    query_id=f"{dialogue_id}_q{q_idx:03d}",
                    dialogue_id=dialogue_id,
                    text=question,
                    query_ts_hours=query_ts,
                    turn_index=turn_index + q_idx,
                    language="en",
                    ground_truth_turn_ids=tuple(evidence_ids),
                    ground_truth_answer=answer_str,
                    ground_truth_rules=(),
                )
            )

        if not queries:
            continue

        sample = DialogueBenchmarkSample(
            dialogue_id=dialogue_id,
            dataset="locomo",
            split="test",
            language="en",
            turns=turns,
            queries=queries,
        )
        validate_sample_causality(sample)
        samples.append(sample)

    return samples
