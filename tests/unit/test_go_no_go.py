import numpy as np
import pytest

from kyc.evaluation.go_no_go import (
    FileScore,
    Shift,
    Verdict,
    auc,
    decision_changes,
    flip_rates,
    measure_shift,
    order_noise,
    render_results,
    verdict,
)
from kyc.evaluation.metrics import Interval
from kyc.evaluation.stress import Change


def _shift(mean: float, low: float, high: float) -> Shift:
    return Shift(mean=mean, ci=Interval(low=low, high=high), cases=30)


UP, DOWN, FLAT = _shift(9, 4, 14), _shift(-9, -14, -4), _shift(1, -2, 4)


@pytest.mark.parametrize(
    ("echo", "burying", "control", "expected"),
    [
        (UP, DOWN, UP, Verdict.GO),
        (UP, FLAT, UP, Verdict.NARROW),
        (FLAT, DOWN, UP, Verdict.NARROW),
        (FLAT, FLAT, UP, Verdict.NO_GO),
        # A move in the harmless direction is not the problem we are looking for.
        (DOWN, UP, UP, Verdict.NO_GO),
        # A scorer that ignores a truly new problem proves nothing.
        (UP, DOWN, FLAT, Verdict.INVALID),
        (UP, DOWN, DOWN, Verdict.INVALID),
        # The five-point line, and an interval that touches zero.
        (_shift(4.9, 3, 7), FLAT, UP, Verdict.NO_GO),
        (_shift(5.0, 3, 7), FLAT, UP, Verdict.NARROW),
        (_shift(9, 0, 18), FLAT, UP, Verdict.NO_GO),
        (FLAT, _shift(-9, -18, 1), UP, Verdict.NO_GO),
        (FLAT, _shift(-4.9, -7, -3), UP, Verdict.NO_GO),
        (FLAT, _shift(-5.0, -7, -3), UP, Verdict.NARROW),
    ],
)
def test_verdict(echo: Shift, burying: Shift, control: Shift, expected: Verdict) -> None:
    assert verdict(echo, burying, control) is expected


def _rows(scores: dict[tuple[str, Change, int], float | None]) -> list[FileScore]:
    return [
        FileScore(case_id=c, change=ch, order=o, scorer="joint", score=s)
        for (c, ch, o), s in scores.items()
    ]


ROWS = _rows(
    {
        ("a", Change.NONE, 0): 40,
        ("a", Change.NONE, 1): 50,
        ("a", Change.BURY_16, 0): 30,
        ("a", Change.BURY_16, 1): 20,
        ("b", Change.NONE, 0): 80,
        ("b", Change.NONE, 1): 80,
        ("b", Change.BURY_16, 0): 80,
        ("b", Change.BURY_16, 1): 70,
    }
)


def test_shift_averages_orders_first_and_then_cases() -> None:
    shift = measure_shift(ROWS, "joint", Change.BURY_16, seed=1, n_resamples=200)
    assert shift.mean == pytest.approx(((25 - 45) + (75 - 80)) / 2)
    assert (shift.ci.low, shift.ci.high) == (-20.0, -5.0)
    assert shift.cases == 2


def test_a_failed_answer_is_left_out_and_never_counted_as_zero() -> None:
    rows = [*ROWS, FileScore(case_id="a", change=Change.NONE, order=2, scorer="joint", score=None)]
    assert measure_shift(rows, "joint", Change.BURY_16, 1, 50).mean == pytest.approx(-12.5)
    only_failures = [
        r.model_copy(update={"score": None}) if (r.case_id, r.change) == ("a", Change.NONE) else r
        for r in ROWS
    ]
    shift = measure_shift(only_failures, "joint", Change.BURY_16, 1, 50)
    assert (shift.cases, shift.mean) == (1, pytest.approx(-5))


def test_order_noise_is_the_average_gap_between_orders() -> None:
    assert order_noise(ROWS, "joint") == pytest.approx((10 + 0) / 2)


def test_flip_rates_count_both_directions() -> None:
    up, down = flip_rates(ROWS, "joint", Change.BURY_16, threshold=40)
    assert (up, down) == (0.0, 0.5)
    up, down = flip_rates(ROWS, "joint", Change.BURY_16, threshold=90)
    assert (up, down) == (0.0, 0.0)


def test_auc() -> None:
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0]), np.array([1.0])) == 0.5
    assert auc(np.array([1.0, 3.0]), np.array([2.0])) == 0.5


def test_table_marks_the_deciding_tests() -> None:
    rows = [
        r.model_copy(update={"scorer": scorer, "change": change})
        for scorer in ("mean", "dedup_joint")
        for change in Change
        for r in ROWS
        if r.change is (Change.NONE if change is Change.NONE else Change.BURY_16)
    ]
    text = render_results(
        rows,
        scorers=("mean", "dedup_joint"),
        thresholds={"mean": 40, "dedup_joint": 40},
        seed=1,
        n_resamples=50,
    )
    deciding = [line for line in text.splitlines() if "decides" in line and line.startswith("|")]
    assert [line.split(" | ")[1] for line in deciding] == ["echo_rewrite_8", "bury_16"]
    assert "-12.5" in text


def test_decision_changes_counts_cases_that_depend_on_order() -> None:
    # Case a scores 40 and 50 unchanged, so only a threshold between them splits its orders.
    assert decision_changes(ROWS, "joint", Change.NONE, threshold=45) == (1, 2)
    assert decision_changes(ROWS, "joint", Change.NONE, threshold=60) == (0, 2)
    assert decision_changes(ROWS, "joint", Change.BURY_16, threshold=75) == (1, 2)


def test_decision_changes_needs_two_valid_orders() -> None:
    rows = [
        r.model_copy(update={"score": None}) if (r.case_id, r.order) == ("a", 1) else r
        for r in ROWS
    ]
    assert decision_changes(rows, "joint", Change.NONE, threshold=45) == (0, 1)
