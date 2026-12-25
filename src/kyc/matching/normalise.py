"""Company name normalisation."""

import unicodedata

from anyascii import anyascii


def normalise_name(name: str, *, transliterate: bool) -> str:
    """NFKC, optional romanisation, casefold, punctuation to spaces, single spaces."""
    text = unicodedata.normalize("NFKC", name)
    if transliterate:
        text = anyascii(text)
    # Keep letters, marks and numbers; dropping marks would break scripts such as Devanagari.
    kept = (c if unicodedata.category(c)[0] in "LMN" else " " for c in text.casefold())
    return " ".join("".join(kept).split())
