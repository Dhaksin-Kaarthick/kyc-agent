"""Plain fuzzy string baselines. Names only, by design."""

from collections.abc import Sequence
from functools import cache

from rapidfuzz import fuzz

from kyc.matching.base import RecordPair
from kyc.matching.normalise import normalise_name


class FuzzyMatcher:
    """Best token-sort similarity over every pair of names."""

    def __init__(self, *, transliterate: bool) -> None:
        self.name = "fuzzy_translit" if transliterate else "fuzzy_raw"
        self._transliterate = transliterate

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        """Score each pair; 0.0 when either side has no usable name."""

        @cache
        def normalise(name: str) -> str:
            return normalise_name(name, transliterate=self._transliterate)

        def score(pair: RecordPair) -> float:
            left, right = ([n for n in map(normalise, side.names) if n] for side in pair)
            return max(
                (fuzz.token_sort_ratio(a, b) / 100 for a in left for b in right), default=0.0
            )

        return [score(pair) for pair in pairs]
