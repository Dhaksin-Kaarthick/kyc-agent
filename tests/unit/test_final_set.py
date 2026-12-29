from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.final_set import content_key, select_final
from kyc.evaluation.splits import assign_split
from kyc.ingestion.opensanctions_pairs import RawPair

SEED = 7
FRACTIONS = {Split.TRAIN: 0.5, Split.VALIDATION: 0.0, Split.CALIBRATION: 0.0, Split.TEST: 0.5}


def _record(name: str, number: str = "") -> CompanyRecord:
    numbers = (number,) if number else ()
    return CompanyRecord(
        names=(name,) if name else (), countries=("de",), registration_numbers=numbers
    )


def _raw(pair_id: str, left: str, right: str, is_match: bool, ids: tuple[str, str]) -> RawPair:
    pair = LabelledPair(
        pair_id=pair_id, left=_record(left), right=_record(right), is_match=is_match
    )
    return RawPair(pair, frozenset({ids[0]}), frozenset({ids[1]}))


def _clusters_in(split: Split, count: int) -> list[str]:
    found = (f"c{i}" for i in range(10_000))
    return [c for c in found if assign_split(c, SEED, FRACTIONS) is split][:count]


TEST, TRAIN = _clusters_in(Split.TEST, 40), _clusters_in(Split.TRAIN, 5)
CLUSTERS = {c: c for c in [*TEST, *TRAIN]}


def _pool() -> list[RawPair]:
    matches = [_raw(f"m{i}", f"Acme {i}", f"Acme {i} Ltd", True, (TEST[i],) * 2) for i in range(12)]
    others = [
        _raw(f"n{i}", f"Foo {i}", f"Bar {i}", False, (TEST[20 + i], TEST[30 + i])) for i in range(4)
    ]
    return [*matches, *others]


def _select(
    pool: list[RawPair], used: frozenset[str] = frozenset(), known: tuple[LabelledPair, ...] = ()
):  # type: ignore[no-untyped-def]
    return select_final(pool, CLUSTERS, SEED, FRACTIONS, exclude=used, known=known)


def test_takes_every_non_match_and_as_many_matches() -> None:
    chosen = _select(_pool())
    assert sum(not raw.pair.is_match for raw in chosen) == 4
    assert sum(raw.pair.is_match for raw in chosen) == 4


def test_choice_does_not_depend_on_file_order() -> None:
    pool = _pool()
    assert _select(pool) == _select(pool[::-1])


def test_used_pairs_and_other_partitions_are_left_out() -> None:
    outside = _raw("t0", "Train A", "Train B", False, (TRAIN[0], TRAIN[1]))
    crossing = _raw("t1", "Cross A", "Cross B", False, (TEST[0], TRAIN[1]))
    nameless = _raw("t2", "", "Bar", False, (TEST[1], TEST[2]))
    ids = {
        raw.pair.pair_id
        for raw in _select([*_pool(), outside, crossing, nameless], frozenset({"n0"}))
    }
    assert not ids & {"t0", "t1", "t2", "n0"}


def test_rows_that_repeat_a_known_or_chosen_row_are_left_out() -> None:
    pool = _pool()
    again = _raw("n9", "BAR 1", "foo 1", False, (TEST[5], TEST[6]))  # n1 with sides swapped
    known = pool[-1].pair.model_copy(update={"pair_id": "other"})
    chosen = _select([*pool, again], known=(known,))
    keys = [content_key(raw.pair) for raw in chosen]
    assert len(keys) == len(set(keys))
    assert content_key(known) not in keys


def test_content_key_ignores_side_case_and_name_order_but_not_numbers() -> None:
    a = LabelledPair(pair_id="a", left=_record("Acme"), right=_record("Foo"), is_match=True)
    b = LabelledPair(pair_id="b", left=_record("FOO"), right=_record("acme"), is_match=True)
    c = LabelledPair(
        pair_id="c", left=_record("Acme", "12345"), right=_record("Foo"), is_match=True
    )
    assert content_key(a) == content_key(b) != content_key(c)
