"""A fresh test set that is opened once, after every choice is made (D-032)."""

import hashlib
from collections.abc import Iterable, Mapping, Set

from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.splits import assign_split
from kyc.ingestion.opensanctions_pairs import RawPair
from kyc.matching.normalise import normalise_name

RecordKey = tuple[frozenset[str], frozenset[str], frozenset[str]]


def _record_key(record: CompanyRecord) -> RecordKey:
    names = {normalise_name(name, transliterate=False) for name in record.names} - {""}
    return frozenset(names), frozenset(record.countries), frozenset(record.registration_numbers)


def content_key(pair: LabelledPair) -> frozenset[RecordKey]:
    """What a matcher can see in a pair, whichever side comes first."""
    return frozenset({_record_key(pair.left), _record_key(pair.right)})


def select_final(
    pairs: Iterable[RawPair],
    clusters: Mapping[str, str],
    seed: int,
    fractions: Mapping[Split, float],
    *,
    exclude: Set[str],
    known: Iterable[LabelledPair],
) -> list[RawPair]:
    """Every unused non-match in the test partition, and as many matches picked by hash.

    Rows that show a matcher the same content as a known or already chosen row are left out.
    """
    order: dict[str, RawPair] = {}
    for raw in pairs:
        pair = raw.pair
        sides = (clusters[min(raw.left_ids)], clusters[min(raw.right_ids)])
        if pair.pair_id in exclude or any(
            assign_split(side, seed, fractions) is not Split.TEST for side in sides
        ):
            continue
        order[pair.pair_id] = raw
    seen = {content_key(pair) for pair in known}
    groups: dict[bool, list[RawPair]] = {True: [], False: []}
    for pair_id in sorted(order, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest()):
        raw = order[pair_id]
        key = content_key(raw.pair)
        if key in seen or any(not names for names, _, _ in key):
            continue
        seen.add(key)
        groups[raw.pair.is_match].append(raw)
    count = min(len(group) for group in groups.values())
    chosen = [raw for group in groups.values() for raw in group[:count]]
    return sorted(chosen, key=lambda raw: raw.pair.pair_id)
