from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.challenge import (
    is_cross_script,
    only_latin,
    overlaps_train,
    select_cross_script,
    without_latin,
)
from kyc.evaluation.splits import build_clusters
from kyc.ingestion.opensanctions_pairs import RawPair


def _record(*names: str, numbers: tuple[str, ...] = ()) -> CompanyRecord:
    return CompanyRecord(names=names, countries=(), registration_numbers=numbers)


def _pair(
    left: CompanyRecord, right: CompanyRecord, *, match: bool = True, pair_id: str = "p"
) -> LabelledPair:
    return LabelledPair(pair_id=pair_id, left=left, right=right, is_match=match)


def test_cyrillic_against_latin_is_cross_script() -> None:
    assert is_cross_script(_pair(_record("СМП БАНК"), _record("SMP BANK")))


def test_a_shared_latin_alias_is_not_cross_script() -> None:
    assert not is_cross_script(_pair(_record("СМП БАНК", "SMP"), _record("SMP BANK")))


def test_two_non_latin_scripts_are_not_counted() -> None:
    assert not is_cross_script(_pair(_record("СМП"), _record("한국")))


def test_names_without_letters_are_not_cross_script() -> None:
    assert not is_cross_script(_pair(_record("123"), _record("SMP")))


def test_overlap_detects_shared_name_and_registration_number() -> None:
    train = [_pair(_record("Acme, Ltd"), _record("Other", numbers=("7750005482",)))]
    test = [
        _pair(_record("ACME LTD"), _record("X")),
        _pair(_record("Y"), _record("Z", numbers=("7750005482",))),
        _pair(_record("Y"), _record("Z")),
    ]
    assert overlaps_train(test, train) == [True, True, False]


def test_short_registration_numbers_are_ignored() -> None:
    train = [_pair(_record("A", numbers=("-", "1234")), _record("B"))]
    assert overlaps_train([_pair(_record("C", numbers=("-", "1234")), _record("D"))], train) == [
        False
    ]


def test_cross_script_selection_keeps_unused_test_matches() -> None:
    def raw(pair_id: str, *, match: bool = True, name: str = "СМП") -> RawPair:
        pair = _pair(_record(name), _record("SMP"), match=match, pair_id=pair_id)
        return RawPair(pair, frozenset({f"{pair_id}l"}), frozenset({f"{pair_id}r"}))

    pairs = [
        raw("keep"),
        raw("keep"),
        raw("used"),
        raw("non", match=False),
        raw("latin", name="SMP"),
    ]
    all_test = {split: float(split is Split.TEST) for split in Split}
    all_train = {split: float(split is Split.TRAIN) for split in Split}
    clusters = build_clusters(pairs)
    chosen = select_cross_script(pairs, clusters, 1, all_test, exclude={"used"})
    assert [item.pair.pair_id for item in chosen] == ["keep"]
    assert select_cross_script(pairs, clusters, 1, all_train, exclude=set()) == []


def test_script_checks_on_one_record() -> None:
    assert only_latin(_record("SMP Bank")) and not without_latin(_record("SMP Bank"))
    assert without_latin(_record("СМП БАНК")) and not only_latin(_record("СМП БАНК"))
    mixed, letterless = _record("СМП", "SMP"), _record("123")
    assert not any(check(r) for check in (only_latin, without_latin) for r in (mixed, letterless))
