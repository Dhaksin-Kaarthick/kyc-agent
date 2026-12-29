"""Plain fuzzy string baselines. Names only, by design."""

from collections.abc import Sequence
from functools import cache
from typing import Literal

import numpy as np
from rapidfuzz import fuzz, process

from kyc.matching.base import RecordPair
from kyc.matching.normalise import core_name, normalise_name

Scorer = Literal["token_sort", "token_set", "wratio"]
_SCORERS = {
    "token_sort": fuzz.token_sort_ratio,
    "token_set": fuzz.token_set_ratio,
    "wratio": fuzz.WRatio,
}
_NAMES = {
    ("token_sort", False): "fuzzy_translit",
    ("token_sort", True): "fuzzy_core",
    ("token_set", False): "fuzzy_set",
    ("token_set", True): "fuzzy_core_set",
    ("wratio", False): "fuzzy_wratio",
    ("wratio", True): "fuzzy_core_wratio",
}


class FuzzyMatcher:
    """Best string similarity over every pair of names, optionally without legal-form words."""

    def __init__(
        self, *, transliterate: bool, scorer: Scorer = "token_sort", strip_legal: bool = False
    ) -> None:
        if not transliterate and (scorer != "token_sort" or strip_legal):
            raise ValueError("only the plain token-sort matcher works without transliteration")
        self.name = _NAMES[scorer, strip_legal] if transliterate else "fuzzy_raw"
        self._transliterate = transliterate
        self._strip_legal = strip_legal
        self._scorer = _SCORERS[scorer]

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        """Score each pair; 0.0 when either side has no usable name."""

        @cache
        def normalise(name: str) -> str:
            text = core_name(name) if self._strip_legal else name
            return normalise_name(text, transliterate=self._transliterate)

        def score(pair: RecordPair) -> float:
            left, right = (list({n for n in map(normalise, side.names) if n}) for side in pair)
            if not left or not right:
                return 0.0
            # One matrix call is far quicker than a loop for records with many aliases.
            scores = process.cdist(left, right, scorer=self._scorer, dtype=np.float64)
            return float(scores.max()) / 100

        return [score(pair) for pair in pairs]
