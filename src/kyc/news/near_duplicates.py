"""Remove copied articles by shared word triples. Catches reposts and light edits, not rewrites."""

import re
from collections.abc import Sequence

from kyc.ingestion.webz_news import Article


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < 3:
        return frozenset({tuple(words)})
    return frozenset(zip(words, words[1:], words[2:], strict=False))


def similarity(a: str, b: str) -> float:
    """Shared word triples as a share of all word triples in either text (Jaccard)."""
    left, right = _shingles(a), _shingles(b)
    return len(left & right) / len(left | right)


def drop_near_duplicates(articles: Sequence[Article], threshold: float) -> tuple[Article, ...]:
    """Keep the first article of each group of copies, judged on the text and not the headline."""
    if not 0 < threshold <= 1:
        raise ValueError("the copy threshold must be above 0 and at most 1")
    kept: list[Article] = []
    for article in articles:
        if all(similarity(article.text, other.text) < threshold for other in kept):
            kept.append(article)
    return tuple(kept)
