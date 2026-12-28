"""Measure score changes in the go/no-go check and apply the rule fixed in D-030."""

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy as np
from pydantic import BaseModel

from kyc.evaluation.metrics import FloatArray, Interval, mean_shift
from kyc.evaluation.stress import Change

DECIDING_SCORER = "dedup_joint"
ECHO, BURYING, CONTROL = Change.ECHO_REWRITE_8, Change.BURY_16, Change.NEW_INCIDENT
MIN_SHIFT = 5.0


class FileScore(BaseModel):
    """One scorer's score for one file. None means that the model gave no valid answer."""

    case_id: str
    change: Change
    order: int
    scorer: str
    score: float | None


class Shift(BaseModel):
    """Average change in score against the unchanged file, over cases."""

    mean: float
    ci: Interval
    cases: int


class Verdict(StrEnum):
    """Outcome of the check."""

    GO = "go"
    NARROW = "narrow"
    NO_GO = "no-go"
    INVALID = "invalid"


def verdict(echo: Shift, burying: Shift, control: Shift) -> Verdict:
    """Apply the fixed rule. The control must raise the score, or nothing can be concluded."""
    if control.ci.low <= 0:
        return Verdict.INVALID
    problems = [
        echo.mean >= MIN_SHIFT and echo.ci.low > 0,
        burying.mean <= -MIN_SHIFT and burying.ci.high < 0,
    ]
    return {2: Verdict.GO, 1: Verdict.NARROW, 0: Verdict.NO_GO}[sum(problems)]


def _by_case(rows: Sequence[FileScore], scorer: str, change: Change) -> dict[str, list[float]]:
    found: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.scorer == scorer and row.change is change and row.score is not None:
            found[row.case_id].append(row.score)
    return found


def _pairs(rows: Sequence[FileScore], scorer: str, change: Change) -> list[tuple[float, float]]:
    """Mean score over orders, before and after, for each case that has both."""
    before, after = _by_case(rows, scorer, Change.NONE), _by_case(rows, scorer, change)
    return [
        (statistics.fmean(before[case]), statistics.fmean(after[case]))
        for case in sorted(before.keys() & after.keys())
    ]


def measure_shift(
    rows: Sequence[FileScore], scorer: str, change: Change, seed: int, n_resamples: int
) -> Shift:
    """Average change over orders, then over cases, with an interval over cases."""
    shifts = np.array([after - before for before, after in _pairs(rows, scorer, change)])
    ci = mean_shift(shifts, seed, n_resamples)
    return Shift(mean=float(shifts.mean()), ci=ci, cases=int(shifts.size))


def order_noise(rows: Sequence[FileScore], scorer: str, change: Change = Change.NONE) -> float:
    """Average gap between the highest and lowest score of the same file across orders."""
    return statistics.fmean(max(v) - min(v) for v in _by_case(rows, scorer, change).values())


def flip_rates(
    rows: Sequence[FileScore], scorer: str, change: Change, threshold: float
) -> tuple[float, float]:
    """Share of cases newly sent for review, and share no longer sent."""
    pairs = _pairs(rows, scorer, change)
    up = sum(before < threshold <= after for before, after in pairs)
    down = sum(after < threshold <= before for before, after in pairs)
    return up / len(pairs), down / len(pairs)


def decision_changes(
    rows: Sequence[FileScore], scorer: str, change: Change, threshold: float
) -> tuple[int, int]:
    """Cases whose review decision depends on article order, and cases with two or more orders."""
    cases = [v for v in _by_case(rows, scorer, change).values() if len(v) > 1]
    return sum(len({score >= threshold for score in v}) > 1 for v in cases), len(cases)


def auc(positive: FloatArray, negative: FloatArray) -> float:
    """Chance that a random positive scores above a random negative; ties count half."""
    gaps = positive[:, None] - negative[None, :]
    return float(np.mean((gaps > 0) + 0.5 * (gaps == 0)))


def render_results(
    rows: Sequence[FileScore],
    *,
    scorers: Sequence[str],
    thresholds: Mapping[str, float],
    seed: int,
    n_resamples: int,
) -> str:
    """Markdown table of every scorer and change."""
    lines = [
        "| Scorer | Change | Before | After | Change in score (95% CI) | Newly sent for review "
        "| No longer sent | Role |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for scorer in scorers:
        for change in Change:
            if change is Change.NONE:
                continue
            shift = measure_shift(rows, scorer, change, seed, n_resamples)
            pairs = _pairs(rows, scorer, change)
            up, down = flip_rates(rows, scorer, change, thresholds[scorer])
            role = ""
            if scorer == DECIDING_SCORER:
                role = {ECHO: "decides", BURYING: "decides", CONTROL: "control"}.get(change, "")
            lines.append(
                f"| {scorer} | {change} | {statistics.fmean(b for b, _ in pairs):.1f} "
                f"| {statistics.fmean(a for _, a in pairs):.1f} "
                f"| {shift.mean:+.1f} ({shift.ci.low:+.1f} to {shift.ci.high:+.1f}) "
                f"| {up:.0%} | {down:.0%} | {role} |"
            )
    return "\n".join(lines) + "\n"
