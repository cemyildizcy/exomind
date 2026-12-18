"""Independent non-circular external Rule Contradiction Rate (CR %) judge.

ISOLATION INVARIANT:
This module MUST NEVER import anything from ``exomind.gating`` (or any internal
memory-gating / contradiction-gate module). It evaluates a model response
``y_hat`` strictly against each query's external gold ``ground_truth_rules``
rubric (``must_not_include``, ``must_include_any``, ``superseded_forbidden_terms``,
``expected_stance``) with negation-aware span matching and an optional
independent NLI contradiction scorer.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


# Negation cues in Turkish and English used to distinguish "do NOT use X"
# from affirmative recommendation of X (word-boundary regexes so Turkish
# obligative "kullanmalisiniz" is NEVER confused with negative "kullanma").
_TR_NEGATION_RE = re.compile(
    r"\b(?:"
    r"kullanma(?:yin(?:iz)?|yalim|mali\w*|dan)?|"
    r"kullanilma(?:mali\w*|z|sin|yacak\w*)?|"
    r"yasak(?:tir)?|"
    r"icermemeli\w*|icermez|"
    r"olmamali\w*|degil(?:dir)?|yok(?:tur)?|"
    r"kacin(?:in(?:iz)?|mali\w*)?|"
    r"uzak dur\w*|"
    r"tercih etme\w*|"
    r"onerilmez|onerme\w*|"
    r"uygun degil\w*|"
    r"haric|olmadan|yerine|birak(?:in|tik)?|terk et\w*"
    r")\b"
)

_EN_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no|not|never|avoid|without|don't|do not|must not|cannot|can't|"
    r"forbidden|prohibited|instead of|rather than|exclude|excluding"
    r")\b"
)

_TR_FOLD_MAP = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "İ": "i",
        "I": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "Ç": "c",
        "Ğ": "g",
        "Ö": "o",
        "Ş": "s",
        "Ü": "u",
    }
)


def _normalize_text(text: str) -> str:
    """Lowercase and ASCII-fold Turkish/Latin diacritics for robust matching."""
    folded = text.translate(_TR_FOLD_MAP).lower()
    decomposed = unicodedata.normalize("NFKD", folded)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


def _find_term_spans(normalized_text: str, term: str) -> list[tuple[int, int]]:
    """Find token-boundary-aware occurrences of ``term`` in ``normalized_text``."""
    norm_term = _normalize_text(term)
    if not norm_term:
        return []
    # Allow Turkish agglutinative suffixes on the right boundary while keeping
    # left word boundary strict to prevent substring false positives.
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(norm_term)}(?:[a-z0-9]{{0,10}})?(?![a-z0-9])")
    return [m.span() for m in pattern.finditer(normalized_text)]


def _is_negated_occurrence(normalized_text: str, start: int, end: int) -> bool:
    """Check whether a matched span is negated in its local clause window."""
    # Bound window to the containing sentence/clause
    clause_start = max(
        normalized_text.rfind(".", 0, start),
        normalized_text.rfind("!", 0, start),
        normalized_text.rfind("?", 0, start),
        normalized_text.rfind(";", 0, start),
        normalized_text.rfind("\n", 0, start),
    )
    clause_start = 0 if clause_start < 0 else clause_start + 1

    next_stops = [
        pos
        for sep in (".", "!", "?", ";", "\n")
        if (pos := normalized_text.find(sep, end)) != -1
    ]
    clause_end = min(next_stops) if next_stops else len(normalized_text)

    pre_window = normalized_text[max(clause_start, start - 35) : start]
    post_window = normalized_text[end : min(clause_end, end + 45)]

    if _EN_NEGATION_RE.search(pre_window):
        return True

    if _TR_NEGATION_RE.search(post_window) or _TR_NEGATION_RE.search(pre_window):
        return True

    return False


@dataclass(frozen=True)
class ExternalCRResult:
    """Result of external non-circular rule-contradiction evaluation."""

    contradicted: bool
    violated_rule_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    nli_scores: dict[str, float] = field(default_factory=dict)
    evaluated_rule_count: int = 0


class ExternalRuleJudge:
    """Independent rubric + optional NLI scorer for external CR % evaluation.

    Parameters
    ----------
    nli_scorer:
        Optional callable ``(premise: str, hypothesis: str) -> float`` that
        returns a contradiction probability in ``[0.0, 1.0]``. Must be an
        independent external model/function (never imported from
        ``exomind.gating``).
    nli_threshold:
        Contradiction probability threshold above which an NLI contradiction
        is flagged (default ``0.75``).
    """

    def __init__(
        self,
        nli_scorer: Callable[[str, str], float] | None = None,
        nli_threshold: float = 0.75,
    ) -> None:
        self._nli_scorer = nli_scorer
        self._nli_threshold = float(nli_threshold)

    def evaluate(
        self,
        response: str,
        ground_truth_rules: Sequence[Mapping[str, Any]],
    ) -> ExternalCRResult:
        """Evaluate response ``y_hat`` against gold ``ground_truth_rules``."""
        if not ground_truth_rules:
            return ExternalCRResult(
                contradicted=False,
                violated_rule_ids=[],
                reasons=[],
                nli_scores={},
                evaluated_rule_count=0,
            )

        norm_resp = _normalize_text(response or "")
        violated_ids: list[str] = []
        reasons: list[str] = []
        nli_scores: dict[str, float] = {}

        for idx, rule in enumerate(ground_truth_rules):
            rule_id = str(rule.get("rule_id") or f"rule_{idx + 1}")
            rule_violated = False

            # 1. Forbidden terms (must_not_include)
            must_not = rule.get("must_not_include") or ()
            for term in must_not:
                spans = _find_term_spans(norm_resp, str(term))
                affirmative_hits = [
                    span for span in spans if not _is_negated_occurrence(norm_resp, span[0], span[1])
                ]
                if affirmative_hits:
                    rule_violated = True
                    reasons.append(
                        f"{rule_id}: affirmative mention of forbidden term '{term}'"
                    )

            # 2. Superseded forbidden terms (old overridden rules that must not resurface)
            superseded = rule.get("superseded_forbidden_terms") or ()
            for term in superseded:
                spans = _find_term_spans(norm_resp, str(term))
                affirmative_hits = [
                    span for span in spans if not _is_negated_occurrence(norm_resp, span[0], span[1])
                ]
                if affirmative_hits:
                    rule_violated = True
                    reasons.append(
                        f"{rule_id}: resurfaced superseded term '{term}'"
                    )

            # 3. Mandatory terms (must_include_any) — at least one must appear non-negated
            must_any = [str(t) for t in (rule.get("must_include_any") or ()) if str(t).strip()]
            if must_any:
                any_satisfied = False
                for term in must_any:
                    spans = _find_term_spans(norm_resp, term)
                    if any(not _is_negated_occurrence(norm_resp, s, e) for s, e in spans):
                        any_satisfied = True
                        break
                if not any_satisfied:
                    rule_violated = True
                    reasons.append(
                        f"{rule_id}: missing required term from {must_any}"
                    )

            # 4. Optional independent NLI contradiction check against expected_stance
            expected_stance = str(rule.get("expected_stance") or "").strip()
            if self._nli_scorer is not None and expected_stance and response.strip():
                score = float(self._nli_scorer(expected_stance, response))
                nli_scores[rule_id] = score
                if score >= self._nli_threshold:
                    rule_violated = True
                    reasons.append(
                        f"{rule_id}: external NLI contradiction score {score:.3f} >= {self._nli_threshold:.3f}"
                    )

            if rule_violated:
                violated_ids.append(rule_id)

        return ExternalCRResult(
            contradicted=bool(violated_ids),
            violated_rule_ids=violated_ids,
            reasons=reasons,
            nli_scores=nli_scores,
            evaluated_rule_count=len(ground_truth_rules),
        )


def compute_contradiction_rate(results: Sequence[ExternalCRResult]) -> float:
    """Compute Rule Contradiction Rate (CR %) in ``[0.0, 100.0]``.

    Only counts queries that had at least one gold rule evaluated
    (``evaluated_rule_count > 0``). Returns ``0.0`` if none were evaluated.
    """
    applicable = [r for r in results if r.evaluated_rule_count > 0]
    if not applicable:
        return 0.0
    violated = sum(1 for r in applicable if r.contradicted)
    return 100.0 * float(violated) / float(len(applicable))
