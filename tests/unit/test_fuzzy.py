import pytest

from kyc.common.models import CompanyRecord
from kyc.matching.fuzzy import FuzzyMatcher
from kyc.matching.normalise import normalise_name


def _company(*names: str) -> CompanyRecord:
    return CompanyRecord(names=names, countries=(), registration_numbers=())


def _score(matcher: FuzzyMatcher, left: CompanyRecord, right: CompanyRecord) -> float:
    [value] = matcher.score_pairs([(left, right)])
    return value


RAW = FuzzyMatcher(transliterate=False)
TRANSLIT = FuzzyMatcher(transliterate=True)


def test_matcher_names() -> None:
    assert (RAW.name, TRANSLIT.name) == ("fuzzy_raw", "fuzzy_translit")


def test_identical_names_score_one() -> None:
    assert _score(RAW, _company("Acme Ltd"), _company("Acme Ltd")) == 1.0


def test_word_order_and_punctuation_are_ignored() -> None:
    assert _score(RAW, _company("Bank, SMP"), _company("SMP BANK")) == 1.0


def test_best_alias_wins() -> None:
    assert _score(RAW, _company("Zzz", "Acme"), _company("Qqq", "ACME")) == 1.0


@pytest.mark.parametrize(
    ("left", "right"), [((), ()), ((), ("Acme",)), (("---",), ("---",)), (("",), ("Acme",))]
)
def test_missing_or_punctuation_only_name_scores_zero(
    left: tuple[str, ...], right: tuple[str, ...]
) -> None:
    assert _score(RAW, _company(*left), _company(*right)) == 0.0


def test_score_is_symmetric() -> None:
    left, right = _company("Acme Holdings", "AH"), _company("Acme Holding Group")
    assert _score(RAW, left, right) == _score(RAW, right, left)


def test_cyrillic_name_needs_transliteration() -> None:
    cyrillic, latin = _company("СМП БАНК"), _company("SMP BANK")
    assert _score(TRANSLIT, cyrillic, latin) >= 0.9
    assert _score(RAW, cyrillic, latin) < 0.5


def test_combining_marks_do_not_split_words() -> None:
    assert normalise_name("टाटा", transliterate=False) == "टाटा"
