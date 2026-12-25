from kyc.common.models import CompanyRecord, LabelledPair
from kyc.matching.training import build_examples


def _pair(
    left: tuple[str, ...], right: tuple[str, ...], *, match: bool, pair_id: str = "p"
) -> LabelledPair:
    sides = [
        CompanyRecord(names=names, countries=(), registration_numbers=()) for names in (left, right)
    ]
    return LabelledPair(pair_id=pair_id, left=sides[0], right=sides[1], is_match=match)


PAIRS = [
    _pair((f"Left {i}", f"L{i}"), (f"Right {i}", f"R{i}"), match=i % 2 == 0) for i in range(40)
]


def test_one_example_per_pair() -> None:
    examples = build_examples(PAIRS, seed=1)
    assert len(examples) == 40
    assert [e.is_match for e in examples] == [p.is_match for p in PAIRS]
    assert all(e.left in p.left.names for e, p in zip(examples, PAIRS, strict=True))


def test_examples_repeat_with_the_same_seed() -> None:
    assert build_examples(PAIRS, seed=1) == build_examples(PAIRS, seed=1)
    assert build_examples(PAIRS, seed=1) != build_examples(PAIRS, seed=2)


def test_non_match_uses_most_similar_names() -> None:
    pair = _pair(("Zzz", "Orion Trading"), ("Orion Trade", "Qqq"), match=False)
    [example] = build_examples([pair], seed=1)
    assert (example.left, example.right) == ("Orion Trading", "Orion Trade")


def test_identical_name_non_matches_are_skipped() -> None:
    assert build_examples([_pair(("Orion, Ltd",), ("ORION LTD",), match=False)], seed=1) == []


def test_unusable_names_are_never_chosen() -> None:
    pair = _pair(("---", "Acme"), ("", "Acme Ltd"), match=True)
    assert {(e.left, e.right) for s in range(9) for e in build_examples([pair], seed=s)} == {
        ("Acme", "Acme Ltd")
    }
