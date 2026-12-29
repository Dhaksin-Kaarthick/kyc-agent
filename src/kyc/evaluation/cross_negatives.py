"""Constructed non-matches between names in different scripts.

The labelled data has almost none. These pairs are built, not judged by an analyst, so they
are reported on their own and never mixed with expert labels.
"""

import hashlib
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from kyc.common.models import CompanyRecord, LabelledPair
from kyc.matching.combined import clean_numbers


class Candidate(NamedTuple):
    """A record with its source id and the company cluster it belongs to."""

    record_id: str
    cluster: str
    record: CompanyRecord


def surely_different(left: CompanyRecord, right: CompanyRecord) -> bool:
    """Whether there is evidence that two records are different companies.

    Similar names in different clusters may be one company that nobody has linked yet. Numbers of
    different lengths are different kinds of number, so they are no evidence either.
    """
    a, b = clean_numbers(left), clean_numbers(right)
    if a & b:
        return False
    countries = set(left.countries), set(right.countries)
    if not all(countries):
        return False
    if countries[0].isdisjoint(countries[1]):
        return True
    return not {len(number) for number in a}.isdisjoint(len(number) for number in b)


def pick_negatives(
    queries: Sequence[Candidate], pool: Sequence[Candidate], similarity: NDArray[np.float64]
) -> list[LabelledPair]:
    """Pair each query with the most similar unused record that is surely another company."""
    used: set[int] = set()
    pairs = []
    for query, row in zip(queries, similarity, strict=True):
        for index in np.argsort(-row, kind="stable"):
            other = pool[index]
            if index in used or other.cluster == query.cluster:
                continue
            if surely_different(query.record, other.record):
                used.add(int(index))
                key = f"constructed:{query.record_id}:{other.record_id}"
                pairs.append(
                    LabelledPair(
                        pair_id=hashlib.sha256(key.encode()).hexdigest(),
                        left=query.record,
                        right=other.record,
                        is_match=False,
                    )
                )
                break
    return pairs
