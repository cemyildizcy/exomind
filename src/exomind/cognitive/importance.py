"""Deterministic importance weighting omega(m_i) and EN/TR root extraction (Equation 3).

Assigns exact discrete importance weights:
    - 5.0: explicit user correction, prohibition/constraint, or architectural/project rule
           -> routes to MemoryTier.RULE with a normalized atomic RuleProposition
    - 3.0: verified factual information or explicit non-normative user preference
           -> routes to MemoryTier.SEMANTIC
    - 2.0: intermediate status of an ongoing sub-task
           -> routes to MemoryTier.EPISODIC
    - 1.0: everyday casual/transient dialogue observation
           -> routes to MemoryTier.EPISODIC

Supports Stanza (EN/TR) and pure-Python zemberek-python (TR, zero JVM) when available,
with a fast deterministic lexical/morphological fallback for offline execution.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Literal

from exomind.contracts import DialogueTurn, MemoryTier, RuleProposition

OMEGA_RULE: float = 5.0
OMEGA_SEMANTIC: float = 3.0
OMEGA_SUBTASK: float = 2.0
OMEGA_CASUAL: float = 1.0
VALID_OMEGA_VALUES: frozenset[float] = frozenset(
    {OMEGA_CASUAL, OMEGA_SUBTASK, OMEGA_SEMANTIC, OMEGA_RULE}
)

_TOKEN_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9_+#.'’-]+", re.UNICODE)
_WORD_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", re.UNICODE)
_PROPER_PHRASE_RE = re.compile(
    r"\b(?:[A-ZÇĞİÖŞÜ][a-zçğıöşü0-9_+#.]*(?:-[A-Za-zÇĞİÖŞÜçğıöşü0-9_+#.]+)*(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü0-9_+#.]*(?:-[A-Za-zÇĞİÖŞÜçğıöşü0-9_+#.]+)*){0,2}|[A-Z]{2,}[0-9]*)\b"
)
_ASCII_ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9_+#.-]{1,}$")

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
        "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not",
        "now", "of", "on", "only", "or", "our", "ours", "out", "over", "she", "so",
        "some", "than", "that", "the", "their", "theirs", "them", "then", "there",
        "these", "they", "this", "those", "to", "too", "up", "us", "very", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
        "would", "you", "your", "yours", "am", "im", "dont", "cant", "wont", "should",
        "shall", "may", "might", "must", "always", "never", "please", "thanks",
        "thank", "hello", "hi", "hey", "ok", "okay", "yes", "yeah", "sure", "well",
        "also", "really", "actually", "today", "yesterday", "tomorrow", "use", "using",
    }
)

_TR_STOPWORDS: frozenset[str] = frozenset(
    {
        "acaba", "ama", "ancak", "artık", "asla", "az", "bana", "bazı", "belki",
        "ben", "bende", "benden", "beni", "benim", "beri", "bile", "bir", "biraz",
        "birkaç", "birşey", "biz", "bizde", "bizden", "bizi", "bizim", "bu", "buna",
        "bunda", "bundan", "bunu", "bunun", "burada", "çok", "çünkü", "da", "daha",
        "dahi", "de", "defa", "değil", "diğer", "diye", "doksan", "dokuz", "dolayı",
        "dört", "eger", "eğer", "en", "et", "fakat", "falan", "filan", "gibi", "hem",
        "henüz", "hep", "hepsi", "her", "herhangi", "herkes", "hiç", "hiçbir", "için",
        "iki", "ile", "ilgili", "ise", "işte", "itibaren", "kaç", "kadar", "karşın",
        "kendi", "kendine", "kendini", "kesinlikle", "ki", "kim", "kime", "kimi",
        "kimin", "kimse", "mı", "mi", "mu", "mü", "mutlaka", "nasıl", "ne", "neden",
        "nedenle", "nerde", "nerede", "nereye", "niçin", "niye", "o", "olan", "olarak",
        "oldu", "olduğu", "olduğunu", "oldukça", "olmadı", "olmadığı", "olmak",
        "olması", "olmayan", "olmaz", "olsa", "olsun", "olup", "olur", "olursa",
        "oluyor", "on", "ona", "ondan", "onlar", "onlara", "onlardan", "onları",
        "onların", "onu", "onun", "orada", "oysa", "öbür", "önce", "ötürü", "öyle",
        "sadece", "sanki", "sekiz", "sen", "senden", "seni", "senin", "siz", "sizden",
        "sizi", "sizin", "sonra", "şayet", "şey", "şeyden", "şeyi", "şeyler", "şimdi",
        "şöyle", "şu", "şuna", "şunda", "şundan", "şunları", "şunu", "tabii", "tamam",
        "tarafından", "tüm", "üç", "üzere", "var", "vardı", "ve", "veya", "ya", "yani",
        "yap", "yapma", "yedi", "yerine", "yine", "yok", "zaman", "zaten", "merhaba",
        "selam", "teşekkür", "teşekkürler", "lütfen", "evet", "hayır", "peki", "olur",
        "kullan", "kullanma", "ekle", "ekleme", "yaz", "yazma", "yalnızca",
    }
)

_KNOWN_TECH_ENTITIES: frozenset[str] = frozenset(
    {
        "python", "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis",
        "docker", "kubernetes", "k8s", "pytorch", "tensorflow", "fastapi", "flask",
        "django", "react", "nextjs", "typescript", "javascript", "rust", "golang",
        "java", "jvm", "cuda", "gpu", "cpu", "json", "yaml", "xml", "csv", "sql",
        "html", "css", "markdown", "latex", "pdf", "utf-8", "utf8", "ascii",
        "rest", "graphql", "grpc", "http", "https", "tls", "ssl", "oauth", "jwt",
        "aws", "gcp", "azure", "linux", "windows", "macos", "git", "github",
        "ollama", "llama", "qwen", "bge-m3", "faiss", "stanza", "zemberek",
        "numpy", "scipy", "pandas", "optuna", "pytest", "pydantic", "uvicorn",
    }
)

# Turkish suffix list ordered longest-first for deterministic fallback stemming.
_TR_SUFFIXES: tuple[str, ...] = (
    "larımızdan", "lerimizden", "larınızdan", "lerinizden",
    "larından", "lerinden", "larımızda", "lerimizde",
    "larımızı", "lerimizi", "larınızı", "lerinizi",
    "larında", "lerinde", "larını", "lerini",
    "lardan", "lerden", "larda", "lerde",
    "ların", "lerin", "ları", "leri",
    "ımızdan", "imizden", "umuzdan", "ümüzden",
    "ımızda", "imizde", "umuzda", "ümüzde",
    "ından", "inden", "undan", "ünden",
    "ında", "inde", "unda", "ünde",
    "ıyla", "iyle", "uyla", "üyle",
    "ndan", "nden", "ntan", "nten",
    "ması", "mesi", "mayı", "meyi",
    "iyor", "ıyor", "uyor", "üyor",
    "ecek", "acak", "miş", "mış", "muş", "müş",
    "dık", "dik", "duk", "dük", "tık", "tik", "tuk", "tük",
    "lar", "ler", "dan", "den", "tan", "ten",
    "nın", "nin", "nun", "nün", "yla", "yle",
    "sız", "siz", "suz", "süz", "lık", "lik", "luk", "lük",
    "mak", "mek", "da", "de", "ta", "te",
    "ın", "in", "un", "ün", "ya", "ye", "yı", "yi", "yu", "yü",
    "lı", "li", "lu", "lü", "dı", "di", "du", "dü", "tı", "ti", "tu", "tü",
    "ca", "ce", "ça", "çe",
    "ı", "i", "u", "ü", "a", "e",
)

# Rule / correction / prohibition / architectural decision triggers (omega = 5.0)
_EN_RULE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:never|must\s+not|mustn't|do\s+not|don't|forbid\w*|prohibit\w*|banned|strictly)\b"),
    re.compile(r"\b(?:must|always|mandatory|required\s+to|from\s+now\s+on|going\s+forward)\b"),
    re.compile(r"\b(?:avoid\s+using|do\s+not\s+use|do\s+not\s+include|no\s+longer\s+use)\b"),
    re.compile(r"\b(?:correction|rule|constraint|policy|architectural\s+decision|architecture\s+decision)\s*:"),
    re.compile(r"\b(?:instead\s+of|switch(?:ed)?\s+to|migrat(?:ed|ing)\s+to|replace\s+\w+\s+with)\b"),
    re.compile(r"\b(?:we\s+decided\s+to|i\s+decided\s+to|all\s+(?:responses|outputs|code|queries)\s+must)\b"),
    re.compile(r"\b(?:actually,\s*(?:no|not|use|switch|it\s+is)|that(?:'s|\s+is)\s+wrong)\b"),
)

_TR_RULE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:asla|kesinlikle|yasak\w*|zorunlu\w*|şart\w*|mutlaka|her\s+zaman)\b"),
    re.compile(r"\b(?:kullanma\w*|ekleme\w*|yazma\w*|yapma\w*|önerme\w*|gönderme\w*|paylaşma\w*|saklama\w*)\b"),
    re.compile(r"\b(?:olmasın|olmamalı\w*|edilmesin|geçmesin|bulunmasın|içermesin)\b"),
    re.compile(r"\b(?:bundan\s+sonra|artık\s+.*(?:kullan|geç|olacak|olsun|yerine)|yerine\s+\w+\s+kullan)\b"),
    re.compile(r"\b(?:kural|kısıt|politika|düzeltme|mimari\s+karar)\s*:"),
    re.compile(r"\b(?:yanlış(?:tır|\s+oldu)?|düzeltiyorum|karar\s+verdik|karar\s+verdim)\b"),
    re.compile(r"\b(?:yalnızca|sadece)\s+\S+.*(?:kullan\w*|yaz\w*|olsun|olmalı|gerek\w*|kabul)\b"),
    re.compile(r"\b(?:zorundayız|gerekiyor|olmalıdır|kullanılmalıdır|kullanmalısın|yazmalısın)\b"),
)

# Verified fact / biographical / entity-bearing assertion / preference triggers (omega = 3.0)
_EN_SEMANTIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:i\s+prefer|i\s+like|my\s+favorite|i\s+enjoy|i\s+usually|i\s+love|i\s+hate)\b"),
    re.compile(r"\b(?:my\s+name\s+is|i\s+live\s+in|i\s+work\s+(?:as|at|for|in|from)|i(?:'m|\s+am)\s+a\s+\w+)\b"),
    re.compile(r"\b(?:born\s+in|graduated\s+from|located\s+in|based\s+in|version\s+is|port\s+is)\b"),
    re.compile(r"\b(?:verified|confirmed|fact\s*:|preference\s*:|runs\s+on|built\s+with)\b"),
    re.compile(r"\b(?:my\s+(?:dog|cat|pet|sister|brother|mom|dad|mother|father|wife|husband|partner|son|daughter|kid|friend|team|company|university|school|job|car|house|hobby|band|book))\b"),
    re.compile(
        r"\b(?:i|we)\s+(?:own|have|had|got|bought|adopted|rescued|built|created|started|finished|"
        r"attended|visited|went\s+to|traveled\s+to|moved\s+to|studied|teach|taught|play|played|"
        r"paint|painted|ran|cook|cooked|wrote|collect|drive|drove|worked|spent|celebrated|"
        r"joined|signed\s+up|planted|designed|developed|adopted|volunteered|graduated)\b"
    ),
    re.compile(
        r"\b(?:last\s+(?:week|month|year|summer|winter|weekend)|in\s+(?:19|20)\d{2}|"
        r"for\s+\d+\s+(?:years?|months?|weeks?|days?)|"
        r"every\s+(?:morning|evening|day|week|weekend|sunday|monday|tuesday|wednesday|thursday|friday|saturday)|"
        r"\b\d{1,2}\s*(?:am|pm)\b|\bfrom\s+\d{1,2}\s+to\s+\d{1,2}\b)"
    ),
)

_TR_SEMANTIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:tercih\s+ed\w*|severim|seviyorum|favori\w*|hoşlan\w*|genellikle)\b"),
    re.compile(r"\b(?:yaşıyorum|olarak\s+çalışıyorum|şirketinde\s+çalışıyorum|öğrencisiyim|mezun\w*|bölümünde|adım\s+\w+)\b"),
    re.compile(r"\b(?:doğrulandı|kesinleşti|bilgi\s*:|tercih\s*:|gerçek\s+şu\s+ki)\b"),
    re.compile(r"\b(?:versiyonu|sürümü|portu|adresi|bulunuyor|yer\s+alıyor|sahibim)\b"),
    re.compile(
        r"\b(?:aldım|satın\s+aldım|gittim|gittik|katıldım|katıldık|ziyaret\s+ettim|taşındım|"
        r"okudum|okuyorum|çalıştım|öğretiyorum|çiziyorum|yaptım|başladım|bitirdim|kazandım|"
        r"besliyorum|sürüyorum|kullanıyorum|oturuyorum|doğdum|evliyim|köpeğim|kedim|arabam|işim|hobim)\b"
    ),
    re.compile(
        r"\b(?:geçen\s+(?:hafta|ay|yıl|yaz|kış)|(?:19|20)\d{2}\s*(?:yılında|'da|'de|'ta|'te)?|"
        r"\d+\s+(?:yıldır|aydır|haftadır|saat)|her\s+(?:gün|sabah|hafta|akşam))\b"
    ),
)

# Genuine phatic / casual chatter markers (remain omega = 1.0 unless overridden by rule/subtask)
_EN_PHATIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:hi|hey|hello|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye|see\s+you|sounds\s+good|ok|okay|sure|great|nice|cool|wow|haha|lol)\b"),
    re.compile(r"\b(?:weather\s+(?:looks|is)\s+(?:nice|good|great|bad|cold|hot)|how\s+are\s+you|what's\s+up|have\s+a\s+(?:nice|good|great)\s+day)\b"),
)

_TR_PHATIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:merhaba|selam|günaydın|iyi\s+(?:akşamlar|geceler|günler)|teşekkür\w*|sağ\s+ol\w*|tamam|anladım|peki|harika|güzel|görüşürüz|hoşça\s+kal)\b"),
    re.compile(r"\b(?:hava\s+(?:çok\s+)?(?:güzel|soğuk|sıcak|yağmurlu)|nasılsın\w*|ne\s+haber|iyi\s+çalışmalar)\b"),
)

# Ongoing sub-task / intermediate status triggers (omega = 2.0)
_EN_SUBTASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:in\s+progress|working\s+on|currently\s+\w+ing|still\s+\w+ing|debugging)\b"),
    re.compile(r"\b(?:next\s+step|todo|to-do|pending|blocked\s+by|halfway|almost\s+done|partially)\b"),
    re.compile(r"\b(?:drafting|implementing|testing|benchmarking|investigating|refactoring|waiting\s+for)\b"),
    re.compile(r"\b(?:status\s*:|step\s+\d+|phase\s+\d+|milestone\s+\d+|sprint\s+\d+)\b"),
)

_TR_SUBTASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:üzerinde\s+çalışıyorum|devam\s+ediyor|sürüyor|inceliyorum|test\s+ediyorum)\b"),
    re.compile(r"\b(?:hata\s+ayıklıyorum|sonraki\s+adım|beklemede|tamamlanmadı|henüz\s+bitmedi)\b"),
    re.compile(r"\b(?:hazırlıyorum|uyguluyorum|aşamasında|durum\s*:|yarım\s+kaldı|deniyorum)\b"),
    re.compile(r"\b(?:adım\s+\d+|aşama\s+\d+|faz\s+\d+|görev\s+\d+|yapılacak)\b"),
)

_NEGATIVE_POLARITY_EN = re.compile(
    r"\b(?:never|not|no\s+longer|don't|do\s+not|mustn't|must\s+not|forbid\w*|prohibit\w*|avoid|banned|without)\b"
)
_NEGATIVE_POLARITY_TR = re.compile(
    r"\b(?:asla|yasak\w*|değil|yok|kullanma\w*|ekleme\w*|yazma\w*|yapma\w*|önerme\w*|gönderme\w*|paylaşma\w*|olmasın|olmamalı\w*|edilmesin|içermesin|bulunmasın)\b"
)

# Lazy caches for optional heavy NLP backends (never force downloads or JVM).
_ZEMBEREK_MORPHOLOGY: Any = None
_ZEMBEREK_INIT_ATTEMPTED: bool = False
_STANZA_PIPELINES: dict[str, Any] = {}
_STANZA_INIT_ATTEMPTED: set[str] = set()


def tr_lower(text: str) -> str:
    """Locale-accurate Turkish lowercasing (İ -> i, I -> ı)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _normalize_text(text: str, language: Literal["en", "tr"]) -> str:
    return tr_lower(text) if language == "tr" else text.lower()


def _get_zemberek() -> Any:
    """Lazily initialize pure-Python zemberek-python TurkishMorphology if installed."""
    global _ZEMBEREK_MORPHOLOGY, _ZEMBEREK_INIT_ATTEMPTED
    if _ZEMBEREK_INIT_ATTEMPTED:
        return _ZEMBEREK_MORPHOLOGY
    _ZEMBEREK_INIT_ATTEMPTED = True
    try:
        from zemberek import TurkishMorphology  # type: ignore[import-not-found]

        _ZEMBEREK_MORPHOLOGY = TurkishMorphology.create_with_defaults()
    except Exception:
        _ZEMBEREK_MORPHOLOGY = None
    return _ZEMBEREK_MORPHOLOGY


def _get_stanza_pipeline(language: Literal["en", "tr"]) -> Any:
    """Lazily load local Stanza pipeline without triggering network downloads."""
    if language in _STANZA_INIT_ATTEMPTED:
        return _STANZA_PIPELINES.get(language)
    _STANZA_INIT_ATTEMPTED.add(language)
    try:
        import stanza  # type: ignore[import-not-found]

        processors = "tokenize,pos,lemma,ner" if language == "en" else "tokenize,pos,lemma"
        pipeline = stanza.Pipeline(
            lang=language,
            processors=processors,
            download_method=None,
            use_gpu=False,
            verbose=False,
        )
        _STANZA_PIPELINES[language] = pipeline
    except Exception:
        _STANZA_PIPELINES[language] = None
    return _STANZA_PIPELINES.get(language)


def _fallback_stem_en(token: str) -> str:
    if len(token) <= 3 or token in _KNOWN_TECH_ENTITIES:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("es") and len(token) > 4 and token[-3] in ("s", "x", "z", "h"):
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _fallback_stem_tr(token: str) -> str:
    if len(token) <= 3 or token in _KNOWN_TECH_ENTITIES:
        return token
    stem = token
    # Apply at most 2 suffix peels to avoid over-stemming short roots.
    for _ in range(2):
        peeled = False
        for suffix in _TR_SUFFIXES:
            if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
                stem = stem[: -len(suffix)]
                peeled = True
                break
        if not peeled:
            break
    return stem


def _zemberek_lemma(token: str, morphology: Any) -> str | None:
    try:
        analysis = morphology.analyze(token)
        results = getattr(analysis, "analysis_results", None)
        if not results:
            return None
        best = results[0]
        item = getattr(best, "item", None)
        lemma = getattr(item, "lemma", None) if item is not None else None
        if isinstance(lemma, str) and lemma and lemma != "UNK":
            return tr_lower(lemma)
    except Exception:
        return None
    return None


def _normalize_entity_token(val: str, language: Literal["en", "tr"]) -> str:
    stripped = val.strip(" .,;:!?\"'()[]{}-")
    if not stripped:
        return ""
    if language == "tr" and _ASCII_ACRONYM_RE.fullmatch(stripped):
        return stripped.lower()
    if language == "tr" and " " in stripped:
        parts = [
            p.lower() if _ASCII_ACRONYM_RE.fullmatch(p) else tr_lower(p)
            for p in stripped.split()
        ]
        return " ".join(parts)
    return _normalize_text(stripped, language)


def extract_entities_and_roots(
    text: str,
    language: Literal["en", "tr"] = "en",
    *,
    use_nlp_models: bool = True,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract clean lowercase entities and morphological concept roots for EN or TR.

    Uses Stanza (if locally installed) and pure-Python zemberek-python (for TR)
    when `use_nlp_models=True`, falling back gracefully to deterministic lexical
    and morphological extraction when offline models are absent.
    """
    if not text or not text.strip():
        return (), ()

    stopwords = _TR_STOPWORDS if language == "tr" else _EN_STOPWORDS
    entities: list[str] = []
    roots: list[str] = []

    def _add_entity(val: str) -> None:
        cleaned = _normalize_entity_token(val, language)
        if len(cleaned) >= 2 and cleaned not in stopwords and cleaned not in entities:
            entities.append(cleaned)

    def _add_root(val: str) -> None:
        cleaned = _normalize_entity_token(val, language)
        if len(cleaned) >= 2 and cleaned not in stopwords and cleaned not in roots:
            roots.append(cleaned)

    # 1. Optional Stanza NER + Lemmatization (local models only; never blocks on download).
    stanza_used = False
    if use_nlp_models:
        pipeline = _get_stanza_pipeline(language)
        if pipeline is not None:
            try:
                doc = pipeline(text)
                stanza_used = True
                for ent in getattr(doc, "ents", []):
                    _add_entity(ent.text)
                for sent in doc.sentences:
                    for word in sent.words:
                        if word.upos in ("PROPN",):
                            _add_entity(word.text)
                        if word.upos in ("NOUN", "PROPN", "VERB", "ADJ", "NUM"):
                            lemma = word.lemma or word.text
                            _add_root(lemma)
            except Exception:
                stanza_used = False

    # 2. Optional pure-Python zemberek-python Turkish morphological analyzer.
    zemberek_morph = _get_zemberek() if (use_nlp_models and language == "tr") else None

    # 3. Deterministic lexical entity extraction (proper phrases + known tech terms).
    for match in _PROPER_PHRASE_RE.finditer(text):
        phrase = match.group(0).strip()
        # Skip single sentence-initial capitalized common stopwords.
        norm_phrase = _normalize_text(phrase, language)
        if match.start() == 0 and " " not in phrase and not phrase.isupper():
            if norm_phrase in _KNOWN_TECH_ENTITIES:
                _add_entity(phrase)
            continue
        if norm_phrase not in stopwords:
            _add_entity(phrase)

    for raw_tok in _TOKEN_RE.findall(text):
        clean_tok = raw_tok.strip(".,;:!?\"'()[]{}")
        if not clean_tok:
            continue
        norm_tok = _normalize_text(clean_tok, language)
        if norm_tok in _KNOWN_TECH_ENTITIES:
            _add_entity(norm_tok)
            _add_root(norm_tok)
            continue

        # Handle Turkish apostrophe proper nouns like "PostgreSQL'i" or "Ankara'da".
        if "'" in clean_tok or "’" in clean_tok:
            base = re.split(r"['’]", clean_tok, maxsplit=1)[0]
            if len(base) >= 2:
                _add_entity(base)
                _add_root(base)
            continue

        if stanza_used:
            continue

        if not _WORD_RE.fullmatch(clean_tok):
            continue
        if norm_tok in stopwords or len(norm_tok) < 2:
            continue

        if language == "tr":
            lemma = _zemberek_lemma(norm_tok, zemberek_morph) if zemberek_morph is not None else None
            stem = lemma if lemma is not None else _fallback_stem_tr(norm_tok)
        else:
            stem = _fallback_stem_en(norm_tok)

        if len(stem) >= 2 and stem not in stopwords:
            _add_root(stem)

    return tuple(entities), tuple(roots)


_NON_USER_SPEAKERS: frozenset[str] = frozenset(
    {"assistant", "asistan", "bot", "system", "model", "ai"}
)
_NON_USER_PREFIX_RE = re.compile(r"^\s*(?:assistant|asistan|bot|system|model)\s*:", re.IGNORECASE)

_META_RULE_WORDS: frozenset[str] = frozenset(
    {
        "güncelleme", "güncellem", "kaydedildi", "kaydedil", "kural", "kuralı", "kuralını",
        "kurallar", "kısıt", "kısıtı", "zorunlu", "aktif", "geçersiz", "eski", "yeni",
        "değişiklik", "politika", "talimat", "karar", "düzeltme", "düzeltiyorum", "onay",
        "uygula", "uygulan", "kullan", "kullanıl", "yaz", "ekle", "yap", "olsun", "olmalı",
        "formatında", "format", "çıktı", "çıktıları", "yanıt", "cevap",
        "update", "updated", "recorded", "rule", "rules", "constraint", "constraints",
        "mandatory", "active", "invalid", "old", "new", "change", "policy", "decision",
        "correction", "strict", "compliance", "apply", "always", "never", "instead",
        "response", "responses", "output", "outputs", "answer",
    }
)
_META_RULE_PREFIXES: tuple[str, ...] = (
    "güncellem", "kaydedil", "geçersiz", "kural", "kısıt", "zorunlu", "değişiklik",
)


def _is_valid_rule_term(term: str, language: Literal["en", "tr"]) -> bool:
    cleaned = _normalize_text(term.strip(" .,;:!?\"'()[]{}"), language)
    if len(cleaned) < 2:
        return False
    stopwords = _TR_STOPWORDS if language == "tr" else _EN_STOPWORDS
    if cleaned in stopwords or cleaned in _META_RULE_WORDS:
        return False
    if any(cleaned.startswith(pref) for pref in _META_RULE_PREFIXES):
        return False
    return True


def _extract_clause_terms(
    text: str,
    language: Literal["en", "tr"],
    entities: tuple[str, ...],
    concept_roots: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract normalized mandatory_terms and forbidden_terms from a rule statement."""
    norm = _normalize_text(text, language)
    mandatory: list[str] = []
    forbidden: list[str] = []

    def _add_unique(bucket: list[str], term: str) -> None:
        cleaned = _normalize_text(term.strip(" .,;:!?\"'()[]{}"), language)
        if _is_valid_rule_term(cleaned, language) and cleaned not in bucket:
            bucket.append(cleaned)

    if language == "en":
        # Match "never/do not/avoid/forbid <X>"
        for m in re.finditer(
            r"\b(?:never|do\s+not|don't|must\s+not|mustn't|avoid|forbid|prohibit|no\s+longer)\s+"
            r"(?:use|using|include|including|write|writing|output|recommend|suggest|store|send|run)?\s*"
            r"([a-z0-9_+#.-]+(?:\s+[a-z0-9_+#.-]+)?)",
            norm,
        ):
            cand = m.group(1).strip()
            for tok in cand.split():
                if _is_valid_rule_term(tok, language):
                    _add_unique(forbidden, tok)
                    break

        # Match "instead of <X>"
        for m in re.finditer(r"\binstead\s+of\s+([a-z0-9_+#.-]+)", norm):
            _add_unique(forbidden, m.group(1))

        # Match "always/must/only/use <X>"
        for m in re.finditer(
            r"\b(?:always|must|only|strictly|switch(?:ed)?\s+to|migrat(?:ed|ing)\s+to|use)\s+"
            r"(?:use|using|write|output|format\s+as|return|respond\s+in)?\s*"
            r"([a-z0-9_+#.-]+(?:\s+[a-z0-9_+#.-]+)?)",
            norm,
        ):
            cand = m.group(1).strip()
            for tok in cand.split():
                if _is_valid_rule_term(tok, language) and tok not in forbidden:
                    _add_unique(mandatory, tok)
                    break
    else:
        # Turkish forbidden patterns: "<X> kullanma/ekleme/yazma/yasak/olmasın"
        for m in re.finditer(
            r"([a-zçğıöşü0-9_+#.-]+)(?:'[a-zçğıöşü]+)?\s+"
            r"(?:kullanma\w*|ekleme\w*|yazma\w*|önerme\w*|paylaşma\w*|yasak\w*|olmasın|olmamalı\w*|içermesin)",
            norm,
        ):
            _add_unique(forbidden, m.group(1))

        # Turkish "asla <X>"
        for m in re.finditer(r"\basla\s+([a-zçğıöşü0-9_+#.-]+)", norm):
            _add_unique(forbidden, m.group(1))

        # Turkish "<X> yerine <Y>"
        for m in re.finditer(
            r"([a-zçğıöşü0-9_+#.-]+)(?:'[a-zçğıöşü]+)?\s+yerine\s+([a-zçğıöşü0-9_+#.-]+)",
            norm,
        ):
            old_tok, new_tok = m.group(1), m.group(2)
            _add_unique(forbidden, old_tok)
            _add_unique(mandatory, new_tok)

        # Turkish mandatory patterns: "her zaman / mutlaka / sadece / yalnızca <X>"
        for m in re.finditer(
            r"\b(?:her\s+zaman|mutlaka|sadece|yalnızca|kesinlikle)\s+([a-zçğıöşü0-9_+#.-]+)",
            norm,
        ):
            tok = m.group(1)
            if tok not in forbidden:
                _add_unique(mandatory, tok)

        # Turkish positive imperative "<X> kullan / seç / tercih et" (excluding negated kullanma*)
        for m in re.finditer(
            r"([a-zçğıöşü0-9_+#.-]+)(?:'[a-zçğıöşü]+)?\s+(?:kullan(?:ılmalı\w*|malısın|ın)?\b|seç\b|tercih\s+et\b)",
            norm,
        ):
            tok = m.group(1)
            if tok not in forbidden:
                _add_unique(mandatory, tok)

    # Prioritize explicit quoted target terms if not already captured.
    for qm in re.finditer(r"[\"“”]([A-Za-zÇĞİÖŞÜçğıöşü0-9_+#.-]{2,})[\"“”]", text):
        qtok = _normalize_text(qm.group(1), language)
        if qtok not in mandatory and qtok not in forbidden:
            _add_unique(mandatory, qtok)

    # Fallback: if polarity is clear but no explicit term was extracted, prefer valid proper entities then roots.
    if not mandatory and not forbidden:
        is_neg = bool(
            _NEGATIVE_POLARITY_TR.search(norm)
            if language == "tr"
            else _NEGATIVE_POLARITY_EN.search(norm)
        )
        fallback_term = ""
        for cand in (*entities, *concept_roots):
            if _is_valid_rule_term(cand, language):
                fallback_term = cand
                break
        if fallback_term:
            if is_neg:
                _add_unique(forbidden, fallback_term)
            else:
                _add_unique(mandatory, fallback_term)

    return tuple(mandatory), tuple(forbidden)


def _derive_entity_key(
    text: str,
    language: Literal["en", "tr"],
    entities: tuple[str, ...],
    concept_roots: tuple[str, ...],
    mandatory_terms: tuple[str, ...],
    forbidden_terms: tuple[str, ...],
) -> str:
    """Derive a stable canonical entity_key for last-write-wins rule revision.

    Domain buckets (e.g., ``database``, ``format``, ``language``) only match when
    the rule's active mandatory/forbidden terms actually target that domain (or
    when no specific non-domain term was extracted), preventing unrelated
    architectural decisions that merely mention a database from colliding.
    """
    norm = _normalize_text(text, language)
    # Recognize common cross-session rule domains so updates to the same topic share entity_key.
    domain_buckets: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("database", ("database", "veritabanı", "veritaban", "postgres", "postgresql", "mysql", "sqlite", "mongodb", "sql")),
        ("language", ("language", "dil", "turkish", "türkçe", "english", "ingilizce")),
        ("format", ("format", "json", "yaml", "markdown", "latex", "csv", "xml", "tablo", "çıktı")),
        ("diet", ("diet", "diyet", "gluten", "fıstık", "peanut", "vegan", "alerji", "allergy", "şeker", "sugar")),
        ("security", ("password", "şifre", "secret", "token", "api_key", "key", "encryption", "şifreleme", "tls")),
        ("framework", ("framework", "fastapi", "flask", "django", "pytorch", "tensorflow", "react")),
    )
    rule_terms = [t.lower() for t in (*mandatory_terms, *forbidden_terms) if t.strip()]

    def _term_matches_kw(term: str, kw: str) -> bool:
        return term == kw or term.startswith(kw) or kw.startswith(term)

    if rule_terms:
        for bucket, keywords in domain_buckets:
            if any(_term_matches_kw(t, kw) for t in rule_terms for kw in keywords):
                return bucket
        # Rule targets a specific non-bucket subject (e.g. Stripe webhook idempotency):
        # keep it scoped to that term so database/format switches never wipe it out.
        return rule_terms[0]

    for bucket, keywords in domain_buckets:
        if any(kw in norm for kw in keywords):
            return bucket

    if entities:
        return entities[0]
    if concept_roots:
        return concept_roots[0]
    return "general_rule"


def build_rule_proposition(
    text: str,
    language: Literal["en", "tr"] = "en",
    *,
    entities: tuple[str, ...] = (),
    concept_roots: tuple[str, ...] = (),
    created_ts_hours: float = 0.0,
    source_turn_id: str = "",
    rule_id: str | None = None,
) -> RuleProposition:
    """Build a normalized atomic RuleProposition from an omega=5.0 rule utterance."""
    norm = _normalize_text(text, language)
    mandatory_terms, forbidden_terms = _extract_clause_terms(text, language, entities, concept_roots)
    is_negative = bool(
        _NEGATIVE_POLARITY_TR.search(norm)
        if language == "tr"
        else _NEGATIVE_POLARITY_EN.search(norm)
    )
    # If forbidden terms exist without mandatory terms, polarity is negative; if mandatory-only, positive.
    if forbidden_terms and not mandatory_terms:
        polarity: Literal["positive", "negative"] = "negative"
    elif mandatory_terms and not forbidden_terms:
        polarity = "positive"
    else:
        polarity = "negative" if is_negative else "positive"

    # Parse simple conditional clauses ("if ..., ..." / "eğer ..., ...").
    condition = "always"
    consequence = text.strip()
    cond_match = (
        re.match(r"^(?:eğer|when|if)\s+([^,.;:]+)[,.;:]\s*(.+)$", text.strip(), re.IGNORECASE)
        if language == "tr"
        else re.match(r"^(?:if|when|whenever)\s+([^,.;:]+)[,.;:]\s*(.+)$", text.strip(), re.IGNORECASE)
    )
    if cond_match:
        condition = cond_match.group(1).strip()
        consequence = cond_match.group(2).strip()

    entity_key = _derive_entity_key(
        text=text,
        language=language,
        entities=entities,
        concept_roots=concept_roots,
        mandatory_terms=mandatory_terms,
        forbidden_terms=forbidden_terms,
    )

    if rule_id is None:
        digest = hashlib.sha256(f"{source_turn_id}|{created_ts_hours}|{text}".encode("utf-8")).hexdigest()[:12]
        rule_id = f"rule_{digest}"

    return RuleProposition(
        rule_id=rule_id,
        entity_key=entity_key,
        condition=condition,
        consequence=consequence,
        mandatory_terms=mandatory_terms,
        forbidden_terms=forbidden_terms,
        polarity=polarity,
        raw_text=text.strip(),
        omega=OMEGA_RULE,
        created_ts_hours=float(created_ts_hours),
        last_triggered_ts_hours=float(created_ts_hours),
        active=True,
        superseded_by=None,
        source_turn_id=source_turn_id,
    )


@dataclass(frozen=True)
class ImportanceClassification:
    """Result of Eq. (3) deterministic importance classification."""

    omega: float
    tier: MemoryTier
    reason: str
    entities: tuple[str, ...]
    concept_roots: tuple[str, ...]
    rule_prop: RuleProposition | None = None


def classify_importance(
    text: str,
    language: Literal["en", "tr"] = "en",
    *,
    created_ts_hours: float = 0.0,
    source_turn_id: str = "",
    rule_id: str | None = None,
    speaker: str | None = None,
    use_nlp_models: bool = True,
) -> ImportanceClassification:
    """Deterministic O(1) post-parse classifier assigning discrete omega in {1.0, 2.0, 3.0, 5.0}.

    Per PDF Section 2.1, M_rule (omega=5.0) is strictly reserved for USER corrections and
    constraints. Non-user turns (assistant/asistan/bot/system/model) are capped at
    omega <= 2.0 (MemoryTier.EPISODIC) and never enter MemoryTier.RULE.
    """
    entities, roots = extract_entities_and_roots(text, language=language, use_nlp_models=use_nlp_models)
    norm = _normalize_text(text, language)

    rule_patterns = _TR_RULE_PATTERNS if language == "tr" else _EN_RULE_PATTERNS
    semantic_patterns = _TR_SEMANTIC_PATTERNS if language == "tr" else _EN_SEMANTIC_PATTERNS
    subtask_patterns = _TR_SUBTASK_PATTERNS if language == "tr" else _EN_SUBTASK_PATTERNS

    is_non_user = (
        (speaker is not None and tr_lower(speaker.strip()) in _NON_USER_SPEAKERS)
        or bool(_NON_USER_PREFIX_RE.match(text))
    )
    if is_non_user:
        if any(p.search(norm) for p in subtask_patterns):
            return ImportanceClassification(
                omega=OMEGA_SUBTASK,
                tier=MemoryTier.EPISODIC,
                reason="non_user_ongoing_subtask_capped",
                entities=entities,
                concept_roots=roots,
                rule_prop=None,
            )
        return ImportanceClassification(
            omega=OMEGA_CASUAL,
            tier=MemoryTier.EPISODIC,
            reason="non_user_turn_capped",
            entities=entities,
            concept_roots=roots,
            rule_prop=None,
        )

    if any(p.search(norm) for p in rule_patterns):
        rule_prop = build_rule_proposition(
            text=text,
            language=language,
            entities=entities,
            concept_roots=roots,
            created_ts_hours=created_ts_hours,
            source_turn_id=source_turn_id,
            rule_id=rule_id,
        )
        return ImportanceClassification(
            omega=OMEGA_RULE,
            tier=MemoryTier.RULE,
            reason="explicit_rule_correction_or_constraint",
            entities=entities,
            concept_roots=roots,
            rule_prop=rule_prop,
        )

    if any(p.search(norm) for p in subtask_patterns):
        return ImportanceClassification(
            omega=OMEGA_SUBTASK,
            tier=MemoryTier.EPISODIC,
            reason="ongoing_subtask_status",
            entities=entities,
            concept_roots=roots,
            rule_prop=None,
        )

    if any(p.search(norm) for p in semantic_patterns):
        return ImportanceClassification(
            omega=OMEGA_SEMANTIC,
            tier=MemoryTier.SEMANTIC,
            reason="verified_fact_or_user_preference",
            entities=entities,
            concept_roots=roots,
            rule_prop=None,
        )

    # Entity-bearing declarative utterances (non-phatic, non-question) promote to semantic (omega = 3.0)
    phatic_patterns = _TR_PHATIC_PATTERNS if language == "tr" else _EN_PHATIC_PATTERNS
    stripped = text.strip()
    is_pure_question = stripped.endswith("?")
    is_phatic = any(p.search(norm) for p in phatic_patterns)
    if not is_phatic and not is_pure_question and len(entities) >= 1 and len(roots) >= 2:
        return ImportanceClassification(
            omega=OMEGA_SEMANTIC,
            tier=MemoryTier.SEMANTIC,
            reason="declarative_entity_bearing_fact",
            entities=entities,
            concept_roots=roots,
            rule_prop=None,
        )

    return ImportanceClassification(
        omega=OMEGA_CASUAL,
        tier=MemoryTier.EPISODIC,
        reason="casual_transient_observation",
        entities=entities,
        concept_roots=roots,
        rule_prop=None,
    )


def classify_turn(
    turn: DialogueTurn,
    *,
    use_nlp_models: bool = True,
) -> ImportanceClassification:
    """Classify a DialogueTurn into discrete omega, MemoryTier, entities/roots, and optional rule."""
    return classify_importance(
        text=turn.text,
        language=turn.language,
        created_ts_hours=turn.ts_hours,
        source_turn_id=turn.turn_id,
        speaker=turn.speaker,
        use_nlp_models=use_nlp_models,
    )
