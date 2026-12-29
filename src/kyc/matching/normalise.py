"""Company name normalisation."""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from functools import cache
from importlib import resources
from itertools import pairwise
from typing import NamedTuple

from anyascii import anyascii


def normalise_name(name: str, *, transliterate: bool) -> str:
    """NFKC, optional romanisation, casefold, punctuation to spaces, single spaces."""
    text = unicodedata.normalize("NFKC", name)
    if transliterate:
        text = anyascii(text)
    # Keep letters, marks and numbers; dropping marks would break scripts such as Devanagari.
    kept = (c if unicodedata.category(c)[0] in "LMN" else " " for c in text.casefold())
    return " ".join("".join(kept).split())


# Raise this when the code below cleans names in another way: models trained before are refused.
_RULES = 2
_POSSESSIVE = re.compile(r"['’ʼ`]s\b", re.IGNORECASE)
_LONGEST = 9  # tokens in one legal form, when each letter of it stands alone


class LegalForms(NamedTuple):
    """The groups of legal_words.txt, each form written without spaces."""

    anywhere: frozenset[str]
    later: frozenset[str]
    between: frozenset[str]
    glued: tuple[str, ...]


def _key(text: str) -> str:
    """A form without spaces, and without accents from four letters on."""
    compact = text.replace(" ", "")
    if len(compact) < 4:
        return compact
    split = unicodedata.normalize("NFKD", compact)
    return "".join(c for c in split if unicodedata.category(c) != "Mn")


def _words_file() -> str:
    return resources.files("kyc.matching").joinpath("legal_words.txt").read_text("utf-8")


@cache
def _legal_forms() -> LegalForms:
    groups: dict[str, set[str]] = {"anywhere": set(), "later": set(), "between": set()}
    glued: list[str] = []
    for line in _words_file().splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, content = line.partition(":")
        if name == "glued":
            glued = content.split()
            continue
        forms = content.split(";") if name.startswith("forms") else content.split()
        keys = {_key(normalise_name(form, transliterate=False)) for form in forms}
        groups[name if name in groups else "anywhere"] |= keys
    return LegalForms(
        anywhere=frozenset(groups["anywhere"]),
        later=frozenset(groups["later"]),
        between=frozenset(groups["between"]),
        glued=tuple(sorted(glued, key=len, reverse=True)),
    )


def cleaning_version() -> str:
    """Changes whenever names may be cleaned differently."""
    return hashlib.sha256(f"{_RULES}\n{_words_file()}".encode()).hexdigest()[:16]


class Token(NamedTuple):
    """One word of a name, and whether it is made of initials such as "S.A."."""

    word: str
    initials: bool


def _tokens(text: str) -> list[Token]:
    """Words of a name; letters joined by punctuation, as in "S.A.", become one word."""
    tokens: list[Token] = []
    for chunk in text.split():
        previous = False
        for word in normalise_name(chunk, transliterate=False).split():
            single = len(word) == 1 and word.isalpha()
            if single and previous:
                tokens[-1] = Token(tokens[-1].word + word, initials=True)
            else:
                tokens.append(Token(word, initials=single))
            previous = single
    return tokens


def _legal_tokens(tokens: list[Token]) -> list[bool]:
    """Which tokens belong to a legal form, taking the longest form first at every position."""
    forms = _legal_forms()
    legal = [False] * len(tokens)
    start = 0
    while start < len(tokens):
        known = forms.anywhere | forms.later if not all(legal[:start]) else forms.anywhere
        for end in range(min(len(tokens), start + _LONGEST), start, -1):
            window = tokens[start:end]
            key = _key("".join(token.word for token in window))
            # Short words side by side may spell a form by chance, but initials are meant to.
            spelled = len(window) == 1 or len(key) >= 4 or all(t.initials for t in window)
            if spelled and key in known:
                legal[start:end] = [True] * (end - start)
                start = end
                break
        else:
            start += 1
    # Connecting words go when the nearest other words on both sides are legal ones.
    others = [i for i, token in enumerate(tokens) if token.word not in forms.between]
    for before, after in pairwise(others):
        if legal[before] and legal[after]:
            legal[before:after] = [True] * (after - before)
    return legal


def _join_initials(words: Iterable[tuple[int, str]]) -> list[str]:
    """Join neighbouring single letters, so that "I B M" and "IBM" are the same word."""
    joined: list[str] = []
    last = -2
    for position, word in words:
        single = len(word) == 1 and word.isalpha()
        if single and position == last + 1:
            joined[-1] += word
        else:
            joined.append(word)
        last = position if single else -2
    return joined


def core_name(name: str) -> str:
    """The normalised name without its legal form, or all of it when nothing else is left."""
    # Lower-casing the Turkish capital "İ" would leave a stray dot above the letter.
    text = _POSSESSIVE.sub("", unicodedata.normalize("NFKC", name).replace("İ", "I"))
    for part in _legal_forms().glued:
        text = text.replace(part, " ")
    tokens = _tokens(text)
    legal = _legal_tokens(tokens)
    core = _join_initials((i, t.word) for i, t in enumerate(tokens) if not legal[i])
    return " ".join(core) or normalise_name(name, transliterate=False)
