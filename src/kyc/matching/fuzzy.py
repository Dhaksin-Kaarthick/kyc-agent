"""Plain fuzzy string baselines. Names only, by design."""

from functools import lru_cache

from rapidfuzz import fuzz

from kyc.common.models import CompanyRecord
from kyc.matching.normalise import normalise_name


class FuzzyMatcher:
    """Best token-sort similarity over every pair of names."""

    def __init__(self, *, transliterate: bool) -> None:
        self.name = "fuzzy_translit" if transliterate else "fuzzy_raw"
        self._normalise = lru_cache(maxsize=None)(
            lambda name: normalise_name(name, transliterate=transliterate)
        )

    def _names(self, record: CompanyRecord) -> list[str]:
        return [n for n in (self._normalise(name) for name in record.names) if n]

    def score(self, left: CompanyRecord, right: CompanyRecord) -> float:
        """Return 0.0 when either side has no usable name."""
        right_names = self._names(right)
        return max(
            (fuzz.token_sort_ratio(a, b) / 100 for a in self._names(left) for b in right_names),
            default=0.0,
        )
