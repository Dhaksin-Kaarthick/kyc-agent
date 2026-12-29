import pytest

from kyc.common.models import CompanyRecord
from kyc.matching.fuzzy import FuzzyMatcher
from kyc.matching.normalise import core_name, normalise_name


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


@pytest.mark.parametrize(
    ("name", "core"),
    [
        ("Acme Trading Co., Ltd.", "acme trading"),
        ("ACME S.A.", "acme"),
        ("Acme S.p.A.", "acme"),
        ("Общество с ограниченной ответственностью «Ромашка»", "ромашка"),
        ("Tovarystvo z obmezhenoiu vidpovidalnistiu Romashka", "romashka"),
        ("华为技术有限公司", "华为技术"),
        ("株式会社 日立", "日立"),
        ("X Y Bank", "xy bank"),
    ],
)
def test_legal_form_words_are_removed(name: str, core: str) -> None:
    assert core_name(name) == core


@pytest.mark.parametrize("name", ["Limited", "Public Joint Stock Company", "有限公司"])
def test_a_name_made_only_of_legal_words_is_kept(name: str) -> None:
    assert core_name(name) == normalise_name(name, transliterate=False)


def test_legal_words_inside_other_words_are_kept() -> None:
    assert core_name("Coal Agro Limitless") == "coal agro limitless"


CLEAN = FuzzyMatcher(transliterate=True, scorer="token_sort", strip_legal=True)


def test_different_legal_forms_no_longer_hide_a_match() -> None:
    left, right = _company("Romashka LLC"), _company("ООО Ромашка")
    assert _score(CLEAN, left, right) == 1.0
    assert _score(TRANSLIT, left, right) < 0.8


def test_the_same_legal_form_no_longer_creates_a_match() -> None:
    left = _company("Publichne aktsionerne tovarystvo Zorya")
    right = _company("Publichne aktsionerne tovarystvo Mayak")
    assert _score(TRANSLIT, left, right) > 0.8
    assert _score(CLEAN, left, right) < 0.5


def test_variant_names() -> None:
    names = [
        FuzzyMatcher(transliterate=True, scorer=scorer, strip_legal=strip).name
        for scorer in ("token_sort", "token_set", "wratio")
        for strip in (False, True)
    ]
    assert names == [
        "fuzzy_translit",
        "fuzzy_core",
        "fuzzy_set",
        "fuzzy_core_set",
        "fuzzy_wratio",
        "fuzzy_core_wratio",
    ]


def test_many_aliases_give_the_same_score_as_a_plain_loop() -> None:
    left = _company(*(f"Alpha {i} Works" for i in range(30)), "Beta Steel")
    right = _company(*(f"Gamma {i} Mills" for i in range(30)), "Beta Steel Ltd")
    assert _score(CLEAN, left, right) == 1.0
    assert _score(CLEAN, left, _company("Gamma 1 Mills")) == _score(
        CLEAN, _company("Gamma 1 Mills"), left
    )
