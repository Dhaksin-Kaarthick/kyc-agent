"""Turn labelled pairs into training examples and fine-tune an embedding model."""

import random
from collections.abc import Sequence
from itertools import product
from typing import NamedTuple

from rapidfuzz import fuzz

from kyc.common.models import LabelledPair
from kyc.matching.embedding import usable_names
from kyc.matching.normalise import normalise_name


class TrainingExample(NamedTuple):
    """Two names and whether they belong to the same company."""

    left: str
    right: str
    is_match: bool


def _normal(name: str) -> str:
    return normalise_name(name, transliterate=False)


def _hardest(left: list[str], right: list[str]) -> tuple[str, str]:
    keys = {name: _normal(name) for name in (*left, *right)}
    return max(product(left, right), key=lambda p: fuzz.token_sort_ratio(keys[p[0]], keys[p[1]]))


def build_examples(pairs: Sequence[LabelledPair], seed: int) -> list[TrainingExample]:
    """One example per pair: random names for a match, the most similar names for a non-match.

    A non-match whose chosen names are identical is skipped; names alone cannot separate it.
    """
    rng = random.Random(seed)
    examples = []
    for pair in pairs:
        left, right = usable_names(pair.left), usable_names(pair.right)
        if not left or not right:
            continue
        if pair.is_match:
            a, b = rng.choice(left), rng.choice(right)
        else:
            a, b = _hardest(left, right)
            if _normal(a) == _normal(b):
                continue
        examples.append(TrainingExample(a, b, pair.is_match))
    return examples
