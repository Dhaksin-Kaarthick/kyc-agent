"""Constructed non-matches between names in different scripts.

The labelled data has almost none. These pairs are built, not judged by an analyst, so they
are reported on their own and never mixed with expert labels.
"""

import hashlib
from collections.abc import Mapping, Sequence
from itertools import product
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


def _pair_id(query: Candidate, other: Candidate) -> str:
    key = f"constructed:{query.record_id}:{other.record_id}"
    return hashlib.sha256(key.encode()).hexdigest()


def _pair(query: Candidate, other: Candidate) -> LabelledPair:
    return LabelledPair(
        pair_id=_pair_id(query, other), left=query.record, right=other.record, is_match=False
    )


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
                pairs.append(_pair(query, other))
                break
    return pairs


def record_key(record: CompanyRecord) -> str:
    """Fingerprint of one exact version of a record; a source id can have several."""
    return hashlib.sha256(record.model_dump_json().encode()).hexdigest()


def restore_negatives(
    queries: Sequence[Candidate], pool: Sequence[Candidate], frozen: Mapping[str, str]
) -> list[LabelledPair]:
    """The pairs in ``frozen`` (pair id to key of the right record), however names are cleaned."""
    keys = [record_key(other.record) for other in pool]
    found = {}
    for query, (other, key) in product(queries, zip(pool, keys, strict=True)):
        pair_id = _pair_id(query, other)
        if frozen.get(pair_id) == key:
            found[pair_id] = _pair(query, other)
    if missing := len(frozen) - len(found):
        raise ValueError(f"{missing} frozen pair(s) cannot be rebuilt from this data")
    return [found[pair_id] for pair_id in frozen]
