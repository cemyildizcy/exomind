"""Detect Turkish statements that change an earlier decision ("Stripe ile alma, iyzico kullan").

English rules state their target next to a polarity word ("never use X"), so term extraction is enough. Turkish
puts the negation inside the verb at the end of the clause ("X ile al-ma", "X kullan-mıyoruz") or uses a verb
such as "vazgeçmek", and the target carries a case suffix ("Stripe'tan"). This module reads those shapes.

The comparison is deliberately strict. A pair is ``"strong"`` only when both texts are about the same thing:

* the new text drops exactly the tool the old text uses, with the same (or a generic) verb, and
* every other word of one text has a counterpart in the other one.

Any word it does not understand ("testlerde", "sadece", "bazen", a second instruction) therefore turns the result
into ``"weak"``, which callers report without changing the older memory. No model and no dictionary is needed, and
the workspace language does not matter: these shapes do not occur in English text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from exomind.vault_index import fold_turkish_ascii

ChangeLevel = Literal["strong", "weak"]
Target = tuple[str, ...]

# Turkish inflection endings on ASCII-folded text; shared with the recall gate in ``exomind.hooks``.
TR_TAIL = (
    r"(?:lar|ler)?(?:[sy]?[iu]|[iu]?m(?:[iu]z)?|[iu]n|[iu]?n[iu]z)?(?:[ny]?(?:da|de|ta|te|dan|den|tan|ten|a|e|in|un|la|le|ca|ce|i|u))?"
    r"(?:ki|dir|dur|tir|tur)?"
)
TR_TAIL_RE = re.compile(rf"^{TR_TAIL}$")

_CLAUSE_SPLIT_RE = re.compile(r"[,;:!\n]+|\.(?=\s|$)")
_REASON_RE = re.compile(r"\b(?:çünkü|zira)\b[^.;\n]*", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[^\W_][\w+#./-]*(?:['’][^\W\d_]+)?", re.UNICODE)

# Words without a topic of their own. Everything else must match, so qualifiers such as "sadece" stay out of here.
_FILLERS = frozenset(
    "artik bundan boyle sonra her zaman hep daima asla kesinlikle mutlaka sakin hicbir bir daha biz bizim icin olarak "
    "ve ama fakat simdi lutfen tamamen tekrar yeniden geri onun bunun altyapisi saglayicisi".split()
)
_CHANGE_WORDS = frozenset("artik bundan asla sakin hicbir kesinlikle".split())
_RETURN_WORDS = frozenset("artik bundan tekrar yeniden geri".split())
_PRONOUNS = frozenset("onun bunun sunun onlarin bunlarin".split())
_INSTRUMENTAL = frozenset({"le", "la", "yle", "yla"})
_ABLATIVE_RE = re.compile(r"(?:dan|den|tan|ten)$")
_DATIVE_RE = re.compile(r"^[yn]?[ae]$")
_ACCUSATIVE_RE = re.compile(r"^[yn]?[iu]$")

_GENERIC_VERBS = frozenset({"kullan", "tercih et", "sec"})
# Bare imperatives. Any other clause-final word without a verb ending may be a noun and is kept as a topic word.
_IMPERATIVES = _GENERIC_VERBS | frozenset(
    "al yap et gonder yaz tut sakla kur calistir topla isle yayinla yukle cek olustur hazirla uret ode ver".split()
)
_STEM_ALIASES = {"ed": "et", "gid": "git", "tercih ed": "tercih et"}
_NEGATIVE_FINITE_RE = re.compile(
    r"^(\w{2,}?)(?:m[ae]y[ae]c[ae](?:g[iu](?:z|m)|k)|m[iu]yor(?:uz|um)?|m[ae]y[ae]lim|m[ae]yin|m[ae]m[ae]li(?:yiz|yim)?|m[ae]m[ae]y[ae])$"
)
_NEGATIVE_BARE_RE = re.compile(r"^(\w{2,})m[ae]$")
_POSITIVE_FINITE_RE = re.compile(
    r"^(\w{2,}?)(?:y?[ae]c[ae](?:g[iu](?:z|m)|k)|[iu]?yor(?:uz|um)?|y?[ae]lim|m[ae]li(?:yiz|yim)?|[aeiu]?r[iu]z|m[ae]y[ae])$"
)
# Definite first-person or imperative forms only: "vazgeçebiliriz", "vazgeçmedik" and "vazgeçti" decide nothing here.
_DECIDED = r"(?:t[iu][km]|iyoru[zm]|[ae]c[ae]g[iu][zm]|[ae]lim)?"
_ABANDON_RE = re.compile(rf"^(vazgec|birak){_DECIDED}$")
_SWITCH_RE = re.compile(r"^(?:gec|don)(?:t[iu][km]|d[iu][km]|[iu]yoru[zm]|[ae]c[ae]g[iu][zm]|[ae]lim)?$")
_STOPPED_USING_RE = re.compile(r"^(\w{2,})m(?:[ae]kt[ae]n|[ae]y[iu])$")


def inflection_siblings(a: str, b: str) -> bool:
    """True when two folded words are different inflections of one stem (>= 4 letters): ``odemeyi`` ~ ``odemeleri``."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return any(TR_TAIL_RE.match(a[k:]) and TR_TAIL_RE.match(b[k:]) for k in range(n, 3, -1))


@dataclass(frozen=True)
class _Token:
    base: str
    suffix: str  # after an apostrophe, "" when there is none
    name: bool  # written like a proper name (upper case or digit first)


@dataclass
class DecisionStatement:
    """What one memory text decides: the tools it uses and drops, its verbs and its remaining topic words."""

    uses: dict[Target, str] = field(default_factory=dict)  # target -> verb stem
    drops: dict[Target, str] = field(default_factory=dict)  # target -> verb stem, "" for "X'ten vazgeçtik"
    topics: set[str] = field(default_factory=set)
    words: set[str] = field(default_factory=set)
    unsure: bool = False  # only a bare "-ma/-me" word: "Stripe ile ödeme alma" is also a noun phrase

    @property
    def changes_something(self) -> bool:
        """Cheap pre-check: without this no older text can be replaced or reported."""
        return bool(self.drops) or bool(self.uses and self.words & _RETURN_WORDS)


def _verb(word: str, previous: str) -> tuple[str, bool, bool] | None:
    """Return ``(stem, negative, bare)`` when a folded clause-final word is a decision verb."""
    def stem(raw: str) -> str:
        raw = f"tercih {raw}" if previous == "tercih" and raw in ("et", "ed") else raw
        raw = _STEM_ALIASES.get(raw, raw)
        for passive in ("il", "in", "n"):  # "kullanılacak", "alınacak"
            if raw.endswith(passive) and raw[: -len(passive)] in _IMPERATIVES:
                return raw[: -len(passive)]
        return raw

    if m := _NEGATIVE_FINITE_RE.match(word):
        return stem(m[1]), True, False
    if m := _POSITIVE_FINITE_RE.match(word):
        return stem(m[1]), False, False
    if stem(word) in _IMPERATIVES:
        return stem(word), False, True
    if word in ("sectik", "sectim"):
        return "sec", False, False
    if m := _NEGATIVE_BARE_RE.match(word):
        return stem(m[1]), True, True
    return None


def _run_ending_at(tokens: list[_Token], end: int) -> range:
    """Indexes of the name ending at ``end``; "Google Pay" is one target, a sentence-initial word is not joined."""
    start = end
    while start > 1 and tokens[end].name and tokens[start - 1].name and not tokens[start - 1].suffix:
        start -= 1
    return range(start, end + 1)


def _read_clause(tokens: list[_Token], out: DecisionStatement) -> None:
    used: set[int] = set()

    def take(end: int, *, ablative: bool = False) -> Target | None:
        if end < 0 or tokens[end].base in _FILLERS or not re.search(r"[a-z]", tokens[end].base):
            return None
        run = _run_ending_at(tokens, end)
        target = [tokens[i].base for i in run]
        if ablative and not tokens[end].suffix:
            target[-1] = _ABLATIVE_RE.sub("", target[-1])
        if len(target[-1]) < 2:
            return None
        used.update(run)
        return tuple(target)

    def before(index: int) -> int:
        index -= 1
        while index >= 0 and tokens[index].base in _FILLERS:
            index -= 1
        return index

    def is_ablative(i: int) -> bool:
        tok = tokens[i]
        return bool(_ABLATIVE_RE.match(tok.suffix) if tok.suffix else _ABLATIVE_RE.search(tok.base) and len(tok.base) > 5)

    last = before(len(tokens))
    if last >= 1 and tokens[last - 1].base == "karar" and re.match(r"^ver(?:dik|dim|ildi)$", tokens[last].base):
        used.update((last - 1, last))  # "kullanmaya karar verdik"
        last = before(last - 1)
    elif last >= 1 and re.match(r"^basla(?:dik|dim|yacagiz|yalim)$", tokens[last].base):
        used.add(last)
        last = before(last)

    if last >= 0:
        word, prev = tokens[last].base, before(last)
        if (m := _ABANDON_RE.match(word)) and prev >= 0:
            stopped = _STOPPED_USING_RE.match(tokens[prev].base)
            if stopped and not tokens[prev].suffix:  # "Stripe kullanmaktan vazgeçtik", "Stripe kullanmayı bıraktık"
                used.update((prev, last))
                _read_tool(tokens, prev, stopped[1], True, out, take, before, used)
            elif (m[1] == "vazgec" and is_ablative(prev)) or (
                m[1] == "birak" and _ACCUSATIVE_RE.match(tokens[prev].suffix)
            ):
                if target := take(prev, ablative=m[1] == "vazgec"):
                    out.drops[target] = ""
                    used.add(last)
        elif _SWITCH_RE.match(word) and prev >= 0 and _DATIVE_RE.match(tokens[prev].suffix):
            if target := take(prev):  # "Stripe'tan iyzico'ya geçtik"
                out.uses[target] = ""
                used.add(last)
                source = before(min(used & set(range(prev + 1))))
                if source >= 0 and is_ablative(source) and (old := take(source, ablative=True)):
                    out.drops[old] = ""
        elif verb := _verb(word, tokens[last - 1].base if last else ""):
            stem, negative, bare = verb
            start = last - 1 if stem == "tercih et" else last
            if _read_tool(tokens, start, stem, negative, out, take, before, used):
                used.update(range(start, last + 1))
                out.unsure = out.unsure or (negative and bare)
                if not negative:
                    for i, tok in enumerate(tokens):  # "Stripe yerine iyzico kullan", "Stripe değil iyzico kullan"
                        if tok.base in ("yerine", "degil") and i and i not in used:
                            if tokens[i - 1].base in _PRONOUNS:
                                used.add(i)
                            elif i - 1 not in used and (old := take(i - 1)):
                                out.drops[old] = ""
                                used.add(i)
        elif tokens[0].base == "yerine":
            used.add(0)

    if tokens and tokens[0].base == "yerine":
        used.add(0)
    out.topics.update(
        t.base for i, t in enumerate(tokens) if i not in used and t.base not in _FILLERS
    )


def _read_tool(tokens, verb_at, stem, negative, out, take, before, used) -> bool:  # type: ignore[no-untyped-def]
    """Record the tool of a verb: "X ile <verb>", "X'le <verb>" or the direct object of a generic verb."""
    target: Target | None = None
    for i in range(verb_at - 1, -1, -1):
        if tokens[i].base == "ile" and i:
            if target := take(i - 1):
                used.add(i)
            break
        if tokens[i].suffix in _INSTRUMENTAL:
            target = take(i)
            break
    else:
        obj = before(verb_at)
        if stem in _GENERIC_VERBS and obj >= 0 and (
            not tokens[obj].suffix or _ACCUSATIVE_RE.match(tokens[obj].suffix)
        ):
            target = take(obj)
    if not target:
        return False
    (out.drops if negative else out.uses)[target] = stem
    return True


def read_decision(text: str) -> DecisionStatement:
    """Parse one memory text. Questions decide nothing."""
    out = DecisionStatement()
    if "?" in text:
        return out
    text = _REASON_RE.sub(" ", text)  # the reason of a change is not part of what it is about
    for clause in _CLAUSE_SPLIT_RE.split(text):
        tokens = []
        for raw in _TOKEN_RE.findall(clause):
            base, _, suffix = raw.replace("’", "'").partition("'")
            folded = fold_turkish_ascii(base).strip("./-")
            if folded:
                tokens.append(_Token(folded, fold_turkish_ascii(suffix), base[0].isupper() or base[0].isdigit()))
        if tokens:
            out.words.update(t.base for t in tokens)
            _read_clause(tokens, out)
    return out


def _same_word(a: str, b: str) -> bool:
    return a == b or inflection_siblings(a, b)


def _same_topics(a: set[str], b: set[str]) -> bool:
    return all(any(_same_word(x, y) for y in b) for x in a) and all(any(_same_word(x, y) for y in a) for x in b)


def _same_verb(new: str, old: str) -> bool:
    """A general statement covers a specific older one; "Excel ile açma" does not cancel "Excel kullan"."""
    if not new or not old or new in _GENERIC_VERBS:
        return True
    return new.rstrip("aeiu") == old.rstrip("aeiu") or (old in _GENERIC_VERBS and new in ("al", "yap"))


def decision_change(new_text: str, old_text: str, *, imperative: bool = False) -> ChangeLevel | None:
    """Compare a newer memory with an older one.

    ``"strong"``: the new text replaces the old decision. ``"weak"``: it drops a tool the old text uses, but the two
    may be about different things. ``None``: no such relation. Set ``imperative`` when the new text is known to be an
    instruction (a rule); otherwise a lone "-ma/-me" word needs a change word or a named replacement to count.
    """
    return compare_decisions(read_decision(new_text), read_decision(old_text), imperative=imperative)


def compare_decisions(
    new: DecisionStatement, old: DecisionStatement, *, imperative: bool = False
) -> ChangeLevel | None:
    """:func:`decision_change` for texts that are already parsed."""
    decided = imperative or not new.unsure or bool(new.uses) or bool(new.words & _CHANGE_WORDS)
    dropped = [t for t in new.drops if t in old.uses] if decided else []
    restored = [t for t in new.uses if t in old.drops] if new.words & _RETURN_WORDS else []
    if not dropped and not restored:
        return None
    # A tool of the old text that the new one does not mention would be lost: "Stripe ve PayPal kullan"
    if any(t not in new.drops for t in old.uses) and not (restored and new.uses):
        return "weak"
    # An earlier ban survives unless the new text names what to use instead
    if any(t not in new.uses for t in old.drops) and not new.uses:
        return "weak"
    if any(t not in old.uses for t in new.drops):
        return "weak"
    pairs = [(new.drops[t], old.uses[t]) for t in dropped] + [(new.uses[t], old.drops[t]) for t in restored]
    if not all(_same_verb(a, b) for a, b in pairs) or not _same_topics(new.topics, old.topics):
        return "weak"
    return "strong"
