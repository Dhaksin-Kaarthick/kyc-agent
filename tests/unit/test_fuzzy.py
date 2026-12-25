import pytest

from kyc.common.models import CompanyRecord
from kyc.matching.fuzzy import FuzzyMatcher
from kyc.matching.normalise import normalise_name


def _company(*names: str) -> CompanyRecord:
    return CompanyRecord(names=names, countries=(), registration_numbers=())


RAW = FuzzyMatcher(transliterate=False)
TRANSLIT = FuzzyMatcher(transliterate=True)


def test_matcher_names() -> None:
    assert (RAW.name, TRANSLIT.name) == ("fuzzy_raw", "fuzzy_translit")


def test_identical_names_score_one() -> None:
    assert RAW.score(_company("Acme Ltd"), _company("Acme Ltd")) == 1.0


def test_word_order_and_punctuation_are_ignored() -> None:
    assert RAW.score(_company("Bank, SMP"), _company("SMP BANK")) == 1.0


def test_best_alias_wins() -> None:
    assert RAW.score(_company("Zzz", "Acme"), _company("Qqq", "ACME")) == 1.0


@pytest.mark.parametrize(
    ("left", "right"), [((), ()), ((), ("Acme",)), (("---",), ("---",)), (("",), ("Acme",))]
)
def test_missing_or_punctuation_only_name_scores_zero(
    left: tuple[str, ...], right: tuple[str, ...]
) -> None:
    assert RAW.score(_company(*left), _company(*right)) == 0.0


def test_score_is_symmetric() -> None:
    left, right = _company("Acme Holdings", "AH"), _company("Acme Holding Group")
    assert RAW.score(left, right) == RAW.score(right, left)


def test_cyrillic_name_needs_transliteration() -> None:
    cyrillic, latin = _company("СМП БАНК"), _company("SMP BANK")
    assert TRANSLIT.score(cyrillic, latin) >= 0.9
    assert RAW.score(cyrillic, latin) < 0.5


def test_combining_marks_do_not_split_words() -> None:
    assert normalise_name("टाटा", transliterate=False) == "टाटा"
