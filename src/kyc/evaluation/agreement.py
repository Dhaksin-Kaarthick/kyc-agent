"""How far two people's labels agree beyond luck."""

from collections import Counter
from collections.abc import Mapping


def _check(first: Mapping[str, str], second: Mapping[str, str]) -> None:
    if unmatched := sorted(first.keys() ^ second.keys()):
        raise ValueError(f"only one person labelled: {', '.join(unmatched)}")
    if not first:
        raise ValueError("there are no labels to compare")
    if blank := sorted(k for k in first if not first[k].strip() or not second[k].strip()):
        raise ValueError(f"missing answer for: {', '.join(blank)}")


def cohen_kappa(first: Mapping[str, str], second: Mapping[str, str]) -> float:
    """Cohen's kappa for answers keyed by pair id: 1 is full agreement, 0 is luck."""
    _check(first, second)
    count = len(first)
    observed = sum(first[key] == second[key] for key in first) / count
    left, right = Counter(first.values()), Counter(second.values())
    by_luck = sum(left[answer] * right[answer] for answer in left) / count**2
    if by_luck == 1:
        raise ValueError("both people gave the same single answer throughout; kappa is undefined")
    return (observed - by_luck) / (1 - by_luck)


def disagreements(
    first: Mapping[str, str], second: Mapping[str, str]
) -> list[tuple[str, str, str]]:
    """Pairs answered differently, with both answers, in pair order."""
    _check(first, second)
    return [(key, first[key], second[key]) for key in sorted(first) if first[key] != second[key]]
