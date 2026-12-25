from kyc.common.models import CompanyRecord
from kyc.matching.fuzzy import FuzzyMatcher


def test_same_name_in_different_countries_still_scores_one() -> None:
    """A known weakness of the name-only baseline that later matchers must beat."""
    left = CompanyRecord(names=("Orion Trading",), countries=("ru",), registration_numbers=("1",))
    right = CompanyRecord(names=("Orion Trading",), countries=("gb",), registration_numbers=("2",))
    assert FuzzyMatcher(transliterate=True).score_pairs([(left, right)]) == [1.0]
