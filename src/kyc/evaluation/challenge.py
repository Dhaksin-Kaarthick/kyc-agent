"""Harder checks: names in different scripts, and test pairs that overlap with train."""

import unicodedata
from collections.abc import Iterable, Mapping, Sequence, Set

from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.splits import assign_split
from kyc.ingestion.opensanctions_pairs import RawPair
from kyc.matching.normalise import normalise_name

MIN_NUMBER_LENGTH = 5


def _scripts(record: CompanyRecord) -> set[str]:
    letters = {char for name in record.names for char in name if char.isalpha()}
    return {"latin" if "LATIN" in unicodedata.name(char, "") else "other" for char in letters}


def only_latin(record: CompanyRecord) -> bool:
    """Whether every letter in the names is Latin, and there is at least one."""
    return _scripts(record) == {"latin"}


def without_latin(record: CompanyRecord) -> bool:
    """Whether the names have letters, none of them Latin."""
    return _scripts(record) == {"other"}


def is_cross_script(pair: LabelledPair) -> bool:
    """One side is written only in Latin letters and the other has none."""
    left, right = _scripts(pair.left), _scripts(pair.right)
    return bool(left and right) and left.isdisjoint(right)


def select_cross_script(
    pairs: Iterable[RawPair],
    clusters: Mapping[str, str],
    seed: int,
    fractions: Mapping[Split, float],
    exclude: Set[str],
) -> list[RawPair]:
    """Cross-script matches from the test partition that the main benchmark does not use."""
    chosen: dict[str, RawPair] = {}
    for raw in pairs:
        pair = raw.pair
        if not pair.is_match or pair.pair_id in exclude or not is_cross_script(pair):
            continue
        # Both sides of a match share a cluster, so one side decides the split.
        if assign_split(clusters[min(raw.left_ids)], seed, fractions) is Split.TEST:
            chosen[pair.pair_id] = raw
    return [chosen[pair_id] for pair_id in sorted(chosen)]


def _keys(pair: LabelledPair) -> set[tuple[str, str]]:
    keys = set()
    for record in (pair.left, pair.right):
        keys |= {("name", normalise_name(n, transliterate=False)) for n in record.names}
        keys |= {("number", n) for n in record.registration_numbers if len(n) >= MIN_NUMBER_LENGTH}
    return keys - {("name", "")}


def overlaps_train(test: Sequence[LabelledPair], train: Sequence[LabelledPair]) -> list[bool]:
    """Whether each test pair shares a normalised name or registration number with train."""
    seen = {key for pair in train for key in _keys(pair)}
    return [not seen.isdisjoint(_keys(pair)) for pair in test]
