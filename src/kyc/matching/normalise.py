"""Company name normalisation."""

import unicodedata
from functools import cache
from importlib import resources

from anyascii import anyascii


def normalise_name(name: str, *, transliterate: bool) -> str:
    """NFKC, optional romanisation, casefold, punctuation to spaces, single spaces."""
    text = unicodedata.normalize("NFKC", name)
    if transliterate:
        text = anyascii(text)
    # Keep letters, marks and numbers; dropping marks would break scripts such as Devanagari.
    kept = (c if unicodedata.category(c)[0] in "LMN" else " " for c in text.casefold())
    return " ".join("".join(kept).split())


@cache
def _legal_words() -> tuple[frozenset[str], tuple[str, ...]]:
    """Legal-form words, and the ones that scripts without spaces glue to the name."""
    text = resources.files("kyc.matching").joinpath("legal_words.txt").read_text("utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    groups = {key: words.split() for key, _, words in (line.partition(":") for line in lines)}
    glued = groups.pop("glued")
    words = {word.casefold() for group in groups.values() for word in group}
    return frozenset(words), tuple(sorted(glued, key=len, reverse=True))


def _join_initials(words: list[str]) -> list[str]:
    """Join runs of single letters, so that "S. A." and "SA" are the same word."""
    joined: list[str] = []
    previous = False
    for word in words:
        single = len(word) == 1 and word.isalpha()
        if single and previous:
            joined[-1] += word
        else:
            joined.append(word)
        previous = single
    return joined


def core_name(name: str) -> str:
    """The normalised name without its legal form, or all of it when nothing else is left."""
    words, glued = _legal_words()
    text = unicodedata.normalize("NFKC", name)
    for part in glued:
        text = text.replace(part, " ")
    tokens = _join_initials(normalise_name(text, transliterate=False).split())
    core = [token for token in tokens if token not in words]
    return " ".join(core) or normalise_name(name, transliterate=False)
