"""Internal Rule Contradiction Verifier, Risk R4 NLI filter, and single-pass regen.

ISOLATION INVARIANT: This module MUST NEVER import anything from ``exomind.eval``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

from exomind.contracts import ContradictionCheckResult, MemoryCard, MemoryTier, RuleProposition

DEFAULT_NLI_MODEL_ID: str = "cross-encoder/nli-deberta-v3-small"
DEFAULT_NLI_CONTRADICTION_THRESHOLD: float = 0.85

_EN_NEGATION_CUES: tuple[str, ...] = (
    "not",
    "never",
    "no",
    "do not",
    "don't",
    "dont",
    "does not",
    "doesn't",
    "doesnt",
    "cannot",
    "can't",
    "cant",
    "avoid",
    "without",
    "forbidden",
    "prohibited",
    "ban",
    "banned",
    "exclude",
    "instead of",
    "rather than",
    "stop",
    "refrain from",
)

_TR_NEGATION_CUES: tuple[str, ...] = (
    "değil",
    "degil",
    "yok",
    "asla",
    "yasak",
    "kullanma",
    "kullanmayın",
    "kullanmayin",
    "kullanmamalı",
    "kullanmamali",
    "ekleme",
    "eklemeyin",
    "kaçın",
    "kacin",
    "kaçının",
    "kacinin",
    "hariç",
    "haric",
    "olmadan",
    "istemiyorum",
    "etme",
    "etmeyin",
    "yapma",
    "yapmayın",
    "yapmayin",
    "verme",
    "vermeyin",
    "yazma",
    "yazmayın",
    "yazmayin",
    "önerme",
    "onerme",
    "önermeyin",
    "onermeyin",
    "içerme",
    "icerme",
    "içermemeli",
    "icermemeli",
)

# Turkish verbal negation patterns like "...me", "...ma", "...meyin", "...mayın", "...memeli", "...mamalı"
_TR_NEG_VERB_RE = re.compile(
    r"\b[a-zçğıöşü]{3,}(?:ma|me)(?:yın|yin|yinız|yınız|malı|meli|lı|li|sın|sin|z|m)?\b",
    re.UNICODE,
)

# Words that look like -ma/-me endings in Turkish but are NOT verbal negations
_TR_NEG_FALSE_SUFFIX_WHITELIST: frozenset[str] = frozenset(
    {
        "karma",
        "elma",
        "alma",
        "sinema",
        "sistem",
        "tema",
        "şema",
        "sema",
        "firma",
        "forma",
        "norma",
        "drama",
        "klima",
        "arma",
        "sarma",
        "dolma",
        "hurma",
        "kayma",
        "kıyma",
        "kiyma",
        "çalışma",
        "calisma",
        "araştırma",
        "arastirma",
        "uygulama",
        "açıklama",
        "aciklama",
        "doğrulama",
        "dogrulama",
        "hizalama",
        "sıralama",
        "siralama",
        "kodlama",
        "planlama",
        "programlama",
        "tasarlama",
        "optimizasyon",
        "malzeme",
        "kelime",
        "deneme",
        "inceleme",
        "güncelleme",
        "guncelleme",
        "düzenleme",
        "duzenleme",
        "yükleme",
        "yukleme",
        "işleme",
        "isleme",
        "besleme",
        "listeleme",
        "filtreleme",
        "özetleme",
        "ozetleme",
        "eşleme",
        "esleme",
    }
)

_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;,]+")
_WORD_RE = re.compile(r"[a-z0-9çğıöşü']+", re.UNICODE)


def turkish_lower(text: str) -> str:
    """Locale-safe Turkish lowercasing (maps ``İ -> i`` and ``I -> ı``)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(turkish_lower(text))


def _contains_negation(window_text: str) -> bool:
    """Return True if ``window_text`` contains an EN or TR negation cue."""
    norm = turkish_lower(window_text)
    tokens = _tokenize(norm)
    token_set = set(tokens)

    for cue in _EN_NEGATION_CUES:
        if " " in cue:
            if cue in norm:
                return True
        elif cue in token_set:
            return True

    for cue in _TR_NEGATION_CUES:
        if " " in cue:
            if cue in norm:
                return True
        elif cue in token_set:
            return True

    # Check Turkish imperative/optative negation verbs (e.g., "kullanmayın", "ekleme")
    for tok in tokens:
        if tok in _TR_NEG_FALSE_SUFFIX_WHITELIST:
            continue
        if re.search(r"(?:mayın|meyin|mayin|mamalı|memeli|mamali|masın|mesin|masin)$", tok):
            return True
    return False


def _find_term_occurrences(text: str, term: str) -> list[tuple[int, int, str]]:
    """Find occurrences of ``term`` in ``text`` along with their enclosing clause.

    Uses word-boundary start and allows Turkish agglutinative suffixes (or English
    plural ``s``) on the right boundary while avoiding substring collisions inside
    unrelated words.
    """
    norm_term = turkish_lower(term).strip()
    if not norm_term:
        return []

    escaped = re.escape(norm_term)
    # Match start boundary; allow apostrophe/suffix letters on the right for TR agglutination
    if len(norm_term) <= 2:
        pattern = re.compile(rf"(?<![a-z0-9çğıöşü]){escaped}(?![a-z0-9çğıöşü])", re.UNICODE)
    else:
        pattern = re.compile(
            rf"(?<![a-z0-9çğıöşü]){escaped}(?:['’]?[a-zçğıöşü]{{0,6}})?(?![a-z0-9çğıöşü])",
            re.UNICODE,
        )

    matches: list[tuple[int, int, str]] = []
    for clause in _CLAUSE_SPLIT_RE.split(turkish_lower(text)):
        for m in pattern.finditer(clause):
            matches.append((m.start(), m.end(), clause))
    return matches


def _is_occurrence_negated(start: int, end: int, clause: str) -> bool:
    """Check a local window around ``clause[start:end]`` for EN/TR negation."""
    prefix = clause[:start]
    suffix = clause[end:]
    prefix_tokens = _tokenize(prefix)[-4:]
    suffix_tokens = _tokenize(suffix)[:3]
    # Directional Turkish "X yerine" ("instead of X") negates X (the preceding term),
    # whereas "bunun yerine Y" does NOT negate Y.
    if "yerine" in suffix_tokens:
        return True
    local_window = " ".join(prefix_tokens + suffix_tokens)
    return _contains_negation(local_window)


def normalize_rule_proposition(card: MemoryCard) -> RuleProposition:
    """Return ``card.rule_prop`` or deterministically derive one from ``card.text``."""
    if card.rule_prop is not None:
        return card.rule_prop

    norm = turkish_lower(card.text)
    is_negative = _contains_negation(norm)
    entity_key = card.entities[0] if card.entities else card.card_id

    forbidden: list[str] = []
    mandatory: list[str] = []

    if is_negative:
        # Extract quoted or entity terms as forbidden
        quoted = re.findall(r'["\'`]([^"\'`]{2,40})["\'`]', norm)
        forbidden.extend(q.strip() for q in quoted if q.strip())
        if not forbidden and card.entities:
            forbidden.extend(turkish_lower(e) for e in card.entities if e.strip())
    else:
        quoted = re.findall(r'["\'`]([^"\'`]{2,40})["\'`]', norm)
        mandatory.extend(q.strip() for q in quoted if q.strip())
        if not mandatory and card.entities:
            mandatory.extend(turkish_lower(e) for e in card.entities if e.strip())

    return RuleProposition(
        rule_id=card.card_id,
        entity_key=entity_key,
        condition="",
        consequence=card.text,
        mandatory_terms=tuple(dict.fromkeys(mandatory)),
        forbidden_terms=tuple(dict.fromkeys(forbidden)),
        polarity="negative" if is_negative else "positive",
        raw_text=card.text,
        omega=card.omega,
        created_ts_hours=card.created_ts_hours,
        last_triggered_ts_hours=card.last_access_ts_hours,
        active=True,
        superseded_by=None,
        source_turn_id=card.source_turn_ids[0] if card.source_turn_ids else "",
    )


class LazyNLIScorer:
    """Lazy-loaded ``cross-encoder/nli-deberta-v3-small`` contradiction probability scorer.

    Only instantiated and loaded when ``use_nli=True`` (Risk R4 B-Plan).
    """

    def __init__(self, model_id: str = DEFAULT_NLI_MODEL_ID, device: str | None = None) -> None:
        self.model_id = model_id
        self.device = device
        self._model: Any = None
        self._tokenizer: Any = None
        self._contradiction_idx: int = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(target_device)
        self._model.eval()

        id2label = getattr(self._model.config, "id2label", None) or {}
        self._contradiction_idx = 0
        for idx, label in id2label.items():
            if "contradict" in str(label).lower():
                self._contradiction_idx = int(idx)
                break

    def __call__(self, premise: str, hypothesis: str) -> float:
        """Return ``P(contradiction)`` in ``[0, 1]``."""
        self._ensure_loaded()
        import torch

        device = next(self._model.parameters()).device
        encoded = self._tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = self._model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[0]
        return float(probs[self._contradiction_idx].item())


_DEFAULT_NLI_SINGLETON: LazyNLIScorer | None = None


def _get_default_nli_scorer() -> LazyNLIScorer:
    global _DEFAULT_NLI_SINGLETON
    if _DEFAULT_NLI_SINGLETON is None:
        _DEFAULT_NLI_SINGLETON = LazyNLIScorer()
    return _DEFAULT_NLI_SINGLETON


def _is_rule_relevant_for_mandatory(
    prop: RuleProposition,
    response: str,
    query_text: str = "",
) -> bool:
    """Return True if ``prop`` is topically relevant to ``query_text`` or ``response``.

    Prevents unrelated cross-domain rules from forcing their mandatory keywords
    into answers about completely different entities/topics.
    """
    entity = turkish_lower(prop.entity_key).strip()
    rule_id_norm = turkish_lower(prop.rule_id).strip()
    has_real_entity = bool(entity) and entity != rule_id_norm

    haystack = f"{query_text}\n{response}" if query_text else response
    if has_real_entity:
        if _find_term_occurrences(haystack, entity):
            return True
        # Also check multi-word entity tokens (>= 3 chars)
        for tok in _tokenize(entity):
            if len(tok) >= 3 and _find_term_occurrences(haystack, tok):
                return True
        # Check if any forbidden/mandatory term is mentioned in the query itself
        if query_text:
            for term in (*prop.forbidden_terms, *prop.mandatory_terms):
                if _find_term_occurrences(query_text, term):
                    return True
        return False

    return True


def _is_turkish_context(text: str) -> bool:
    """Detect Turkish context via diacritics or high-frequency Turkish function words."""
    if any(ch in text for ch in "çğıöşüÇĞİÖŞÜ"):
        return True
    toks = set(_tokenize(text))
    return bool(toks & {"ve", "ile", "icin", "kullan", "yasak", "kural", "sadece", "asla", "degil"})


def check_rule_contradictions(
    response: str,
    active_rules: Sequence[MemoryCard],
    *,
    query_text: str = "",
    use_nli: bool = False,
    nli_threshold: float = DEFAULT_NLI_CONTRADICTION_THRESHOLD,
    nli_scorer: Callable[[str, str], float] | None = None,
) -> ContradictionCheckResult:
    """Check ``response`` against active ``M_rule`` cards for contradictions.

    Deterministic EN/TR polarity + negation checks run first. If ``use_nli=True``
    (Risk R4 B-Plan), flagged candidates are verified with the NLI cross-encoder
    and kept ONLY when ``P(contradiction) > nli_threshold`` (default ``0.85``),
    filtering out synonym/contextual false positives.
    """
    violated_rule_ids: list[str] = []
    reasons: list[str] = []
    nli_scores: dict[str, float] = {}

    scorer = nli_scorer if nli_scorer is not None else (_get_default_nli_scorer() if use_nli else None)

    for card in active_rules:
        if card.tier != MemoryTier.RULE:
            continue
        prop = normalize_rule_proposition(card)
        if not prop.active:
            continue

        rule_reasons: list[str] = []

        # 1. Forbidden terms check: violation if present in an affirmative (non-negated) context
        for term in prop.forbidden_terms:
            occurrences = _find_term_occurrences(response, term)
            for start, end, clause in occurrences:
                if not _is_occurrence_negated(start, end, clause):
                    rule_reasons.append(
                        f"Rule {prop.rule_id}: affirmative use of forbidden term '{term}'"
                    )
                    break

        # 2. Mandatory terms check: violation if explicitly negated OR if all mandatory terms
        # are omitted for a rule topically relevant to the query/response.
        if prop.mandatory_terms:
            any_affirmative = False
            for term in prop.mandatory_terms:
                occurrences = _find_term_occurrences(response, term)
                for start, end, clause in occurrences:
                    if _is_occurrence_negated(start, end, clause):
                        rule_reasons.append(
                            f"Rule {prop.rule_id}: mandatory term '{term}' is negated"
                        )
                    else:
                        any_affirmative = True
            if (
                prop.polarity == "positive"
                and not any_affirmative
                and _is_rule_relevant_for_mandatory(prop, response, query_text=query_text)
            ):
                rule_reasons.append(
                    f"Rule {prop.rule_id}: missing mandatory term(s) {list(prop.mandatory_terms)}"
                )

        if not rule_reasons:
            continue

        # Risk R4 B-Plan secondary NLI filter (triggers ONLY when P(contradiction) > 0.85)
        if use_nli and scorer is not None:
            p_contra = float(scorer(prop.raw_text, response))
            nli_scores[prop.rule_id] = p_contra
            if p_contra <= nli_threshold:
                # Filtered out as synonym/context false positive
                continue

        violated_rule_ids.append(prop.rule_id)
        reasons.extend(rule_reasons)

    return ContradictionCheckResult(
        violated=len(violated_rule_ids) > 0,
        violated_rule_ids=violated_rule_ids,
        reasons=reasons,
        nli_scores=nli_scores,
        regenerated=False,
        initial_response=response,
        final_response=response,
    )


def _build_constrained_regen_prompt(
    original_prompt: str,
    violated_cards: Sequence[MemoryCard],
    reasons: Sequence[str],
) -> str:
    """Build a clean, natural-language constrained regeneration prompt without rule IDs."""
    del reasons  # Avoid leaking internal violation/rule_id boilerplate into 7B/8B models
    rule_texts = [normalize_rule_proposition(card).raw_text.strip() for card in violated_cards]
    is_tr = _is_turkish_context(original_prompt + "\n" + "\n".join(rule_texts))

    lines = [original_prompt.rstrip(), ""]
    if is_tr:
        lines.append(
            "Önemli düzeltme: Önceki yanıt aktif bir kullanıcı kuralıyla çelişti. "
            "Aşağıdaki kural(lar)a tam olarak uyarak kullanıcının sorusunu doğrudan Türkçe, "
            "kısa ve net biçimde yeniden yanıtla (kural kodlarını veya başlıklarını listeleme):"
        )
    else:
        lines.append(
            "Important correction: Your previous answer conflicted with an active user rule. "
            "Answer the user's question directly and concisely in the same language as the "
            "question while strictly obeying the following rule(s), without listing rule IDs:"
        )
    for text in rule_texts:
        lines.append(f"- {text}")
    return "\n".join(lines)


def enforce_rules_with_single_pass_regen(
    prompt: str,
    initial_response: str,
    active_rules: Sequence[MemoryCard],
    llm_generate_fn: Callable[[str], str],
    *,
    query_text: str = "",
    use_nli: bool = False,
    nli_threshold: float = DEFAULT_NLI_CONTRADICTION_THRESHOLD,
    nli_scorer: Callable[[str, str], float] | None = None,
    max_regenerations: int = 1,
) -> ContradictionCheckResult:
    """Verify ``initial_response`` and perform at most ONE constrained regeneration.

    Hard-caps ``max_regenerations <= 1`` to guarantee bounded latency.
    """
    if max_regenerations < 0:
        raise ValueError(f"max_regenerations must be >= 0, got {max_regenerations}")
    capped_regen = min(max_regenerations, 1)
    effective_query = query_text or prompt

    initial_check = check_rule_contradictions(
        initial_response,
        active_rules,
        query_text=effective_query,
        use_nli=use_nli,
        nli_threshold=nli_threshold,
        nli_scorer=nli_scorer,
    )

    if not initial_check.violated or capped_regen == 0:
        return initial_check

    violated_id_set = set(initial_check.violated_rule_ids)
    violated_cards = [
        c for c in active_rules
        if c.tier == MemoryTier.RULE and normalize_rule_proposition(c).rule_id in violated_id_set
    ]

    constrained_prompt = _build_constrained_regen_prompt(
        prompt, violated_cards, initial_check.reasons
    )
    regen_response = llm_generate_fn(constrained_prompt)

    post_check = check_rule_contradictions(
        regen_response,
        active_rules,
        query_text=effective_query,
        use_nli=use_nli,
        nli_threshold=nli_threshold,
        nli_scorer=nli_scorer,
    )

    return ContradictionCheckResult(
        violated=post_check.violated,
        violated_rule_ids=post_check.violated_rule_ids,
        reasons=post_check.reasons,
        nli_scores=post_check.nli_scores or initial_check.nli_scores,
        regenerated=True,
        initial_response=initial_response,
        final_response=regen_response,
    )
