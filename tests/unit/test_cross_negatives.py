import numpy as np
import pytest

from kyc.common.models import CompanyRecord
from kyc.evaluation.cross_negatives import Candidate, pick_negatives, surely_different


def _company(
    name: str, numbers: tuple[str, ...] = (), countries: tuple[str, ...] = ()
) -> CompanyRecord:
    return CompanyRecord(names=(name,), countries=countries, registration_numbers=numbers)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        # No country in common.
        (_company("A", (), ("ru",)), _company("B", (), ("de",)), True),
        # Same country, and numbers of the same length that differ.
        (_company("A", ("7750005482",), ("ru",)), _company("B", ("7750005483",), ("ru",)), True),
        # Different kinds of number (10 and 13 digits) can belong to one company.
        (
            _company("A", ("7750005482",), ("ru",)),
            _company("B", ("1097711000078",), ("ru",)),
            False,
        ),
        # A shared number means the same company, whatever else differs.
        (_company("A", ("7750005482",), ("ru",)), _company("B", ("77 5000 5482",), ("de",)), False),
        # Nothing is known.
        (_company("A"), _company("B"), False),
        (_company("A", (), ("ru",)), _company("B"), False),
    ],
)
def test_only_evidence_makes_two_records_different(
    left: CompanyRecord, right: CompanyRecord, expected: bool
) -> None:
    assert surely_different(left, right) is expected
    assert surely_different(right, left) is expected


QUERY = Candidate("q", "c1", _company("СМП", (), ("ru",)))
POOL = [
    Candidate("same", "c1", _company("SMP", (), ("de",))),
    Candidate("maybe", "c2", _company("SMP", (), ("ru",))),
    Candidate("best", "c3", _company("SMP Bank", (), ("de",))),
    Candidate("worse", "c4", _company("Zebra", (), ("de",))),
]


def test_picks_the_most_similar_record_that_is_surely_different() -> None:
    [pair] = pick_negatives([QUERY], POOL, np.array([[0.99, 0.98, 0.7, 0.1]]))
    assert (pair.left, pair.right) == (QUERY.record, POOL[2].record)
    assert pair.is_match is False


def test_no_safe_partner_gives_no_pair() -> None:
    assert pick_negatives([QUERY], POOL[:2], np.array([[0.9, 0.8]])) == []


def test_each_partner_is_used_once() -> None:
    second = Candidate("q2", "c5", _company("СМП 2", (), ("ru",)))
    similarity = np.array([[0, 0, 0.7, 0.1], [0, 0, 0.9, 0.2]])
    pairs = pick_negatives([QUERY, second], POOL, similarity)
    assert [p.right.names[0] for p in pairs] == ["SMP Bank", "Zebra"]
    assert len({p.pair_id for p in pairs}) == 2
