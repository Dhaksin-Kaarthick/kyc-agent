"""Sort a matcher's mistakes by the most likely cause visible in the two records."""

from enum import StrEnum

from kyc.common.models import LabelledPair
from kyc.evaluation.challenge import is_cross_script
from kyc.matching.combined import signals
from kyc.matching.fuzzy import FuzzyMatcher

_SPELLING = FuzzyMatcher(transliterate=True, strip_legal=True)


class Cause(StrEnum):
    """The first cause that fits, checked in a fixed order."""

    SHARED_NUMBER = "share a registration number but are labelled different"
    SAME_NAME = "different companies with the same core name"
    SIMILAR_NAME = "different companies with a similar core name"
    OTHER_SCRIPT = "names in different scripts"
    NUMBER_CONFLICT = "same company with different registration numbers"
    COUNTRY_CONFLICT = "same company with different countries"
    NAMES_DIFFER = "same company under clearly different names"
    OTHER = "other"


def cause_of(pair: LabelledPair) -> Cause:
    """Why a pair is hard: false alarms for non-matches, misses for matches."""
    found = signals(pair.left, pair.right)
    [similarity] = _SPELLING.score_pairs([(pair.left, pair.right)])
    if not pair.is_match:
        if found["number_agrees"]:
            return Cause.SHARED_NUMBER
        if similarity == 1:
            return Cause.SAME_NAME
        return Cause.SIMILAR_NAME if similarity >= 0.8 else Cause.OTHER
    if is_cross_script(pair):
        return Cause.OTHER_SCRIPT
    if found["number_conflicts"]:
        return Cause.NUMBER_CONFLICT
    if found["country_conflicts"]:
        return Cause.COUNTRY_CONFLICT
    return Cause.NAMES_DIFFER if similarity < 0.6 else Cause.OTHER
