"""Decide whether two rules are about the same thing before the newer one may replace the older one.

"Always use PostgreSQL for billing" and "Always use SQLite in the mobile app" both choose a database, but neither
replaces the other. The *scope* of a rule is every word that is left after removing function words and the tools the
rule is about: ``{billing}`` and ``{mobile, app}`` here. Words are never guessed to be harmless: an unknown word stays
in the scope, so an uncertain pair is reported instead of replaced.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from exomind.turkish_change import inflection_siblings
from exomind.vault_index import fold_turkish_ascii

# Alternatives of which one scope normally uses exactly one. Members of different groups never exclude each other
# (React and FastAPI are both frameworks, but a project can use both).
EXCLUSIVE_CHOICES: tuple[frozenset[str], ...] = (
    frozenset({"postgres", "postgresql", "mysql", "sqlite", "mongodb"}),
    frozenset({"turkish", "turkce", "english", "ingilizce"}),
    frozenset({"json", "yaml", "markdown", "latex", "csv", "xml"}),
    frozenset({"fastapi", "flask", "django"}),
    frozenset({"pytorch", "tensorflow"}),
)
_SAME_CHOICE = {"postgres": "postgresql", "turkce": "turkish", "ingilizce": "english"}

# Function words, polarity words and the names of the choice itself ("as the database").
_NEUTRAL = frozenset(
    # English
    "a an the and or but in on at to of for from by with as is are be it its this that we you i my our your me "
    "always never must should shall do does don t not no longer only use uses used using instead rather than "
    "now please any anymore every all switch switched prefer database databases db language format framework project "
    # Turkish (ASCII-folded)
    "her zaman hep daima asla kesinlikle mutlaka sadece yalnizca artik bundan boyle sonra ve veya ama fakat ile icin "
    "olarak bir bu su kullan kullanin kullanma kullanmayin kullanilmali kullanilmamali tercih et sec degil yerine "
    "bunun onun lutfen simdi veritabani dil dili dilini format formati proje projede projemizde bizim".split()
)
_REASON_RE = re.compile(r"\b(?:because|since|çünkü|zira)\b[^.;\n]*", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W_]+(?:[+#]+)?", re.UNICODE)
_APOSTROPHE_SUFFIX_RE = re.compile(r"(?<=\w)['’][^\W\d_]+")


def _choice(term: str) -> tuple[int, str] | None:
    folded = fold_turkish_ascii(term)
    for index, group in enumerate(EXCLUSIVE_CHOICES):
        if folded in group:
            return index, _SAME_CHOICE.get(folded, folded)
    return None


def is_other_choice(new_terms: Iterable[str], old_terms: Iterable[str]) -> bool:
    """True when both rules pick from the same group of alternatives and have no pick in common."""
    new = {c for t in new_terms if (c := _choice(t))}
    old = {c for t in old_terms if (c := _choice(t))}
    return not new & old and bool({i for i, _ in new} & {i for i, _ in old})


def rule_scope(text: str, targets: Iterable[str]) -> set[str]:
    """Words saying where or to what a rule applies; ``targets`` are the tools it is about."""
    drop = {part for t in targets for part in _WORD_RE.findall(fold_turkish_ascii(t))}
    text = _APOSTROPHE_SUFFIX_RE.sub("", _REASON_RE.sub(" ", text))
    scope: set[str] = set()
    for index, raw in enumerate(_WORD_RE.findall(text)):
        word = fold_turkish_ascii(raw)
        if word in drop or _choice(word):
            continue
        # "service A" names something, "a service" does not
        if word not in _NEUTRAL or (index and len(raw) == 1 and raw.isupper() and raw != "I"):
            scope.add(word)
    return scope


def _same_word(a: str, b: str) -> bool:
    return a == b or a + "s" == b or b + "s" == a or inflection_siblings(a, b)


def scope_covers(wide: set[str], narrow: set[str]) -> bool:
    """True when a rule with scope ``wide`` also applies wherever one with scope ``narrow`` does.

    Fewer words mean a wider rule: "never use X" covers "always use X in production", not the other way round.
    """
    return all(any(_same_word(w, n) for n in narrow) for w in wide)
