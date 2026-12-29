import numpy as np
import pytest

from kyc.evaluation.comparison import (
    compare_methods,
    expected_calibration_error,
    precision_at_prevalence,
    render_comparison,
    subgroup,
)
from kyc.evaluation.metrics import compute_metrics

LIMITS = (0.05, 0.1)


def _split(seed: int, strength: float, n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2 == 0
    return labels, np.clip(rng.normal(0.35 + strength * labels, 0.15), 0, 1)


def test_ece_is_zero_when_probabilities_are_right() -> None:
    probabilities = np.repeat([0.25, 0.75], 400)
    labels = np.concatenate([np.arange(400) % 4 == 0, np.arange(400) % 4 != 0])
    assert expected_calibration_error(labels, probabilities) == pytest.approx(0.0)


def test_ece_is_the_average_gap_weighted_by_bin_size() -> None:
    # 3 of 4 pairs say 0.9 but only 1 in 3 is a match; one pair says 0.1 and is not a match.
    labels = np.array([True, False, False, False])
    probabilities = np.array([0.9, 0.9, 0.9, 0.1])
    expected = 0.75 * (0.9 - 1 / 3) + 0.25 * 0.1
    assert expected_calibration_error(labels, probabilities) == pytest.approx(expected)


def test_a_probability_of_one_is_counted() -> None:
    assert expected_calibration_error(np.array([True]), np.array([1.0])) == 0.0


@pytest.mark.parametrize("bad", [[-0.1], [1.1]])
def test_ece_refuses_scores_that_are_not_probabilities(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="probabilities"):
        expected_calibration_error(np.array([True]), np.array(bad))


def test_precision_falls_when_matches_are_rare() -> None:
    # 1,000 pairs at 1%: 9 of 10 matches found, 0.02 x 990 = 19.8 false alarms.
    assert precision_at_prevalence(0.9, 0.02, 0.01) == pytest.approx(9 / (9 + 19.8))
    assert precision_at_prevalence(0.9, 0.0, 0.01) == 1.0
    assert precision_at_prevalence(0.0, 0.0, 0.01) == 0.0


def test_thresholds_come_from_validation_and_not_from_the_scored_split() -> None:
    validation, scored = _split(1, 0.4), _split(2, 0.4)
    flipped = (~scored[0], scored[1])
    weights = np.ones((3, 600))
    first, second = (
        compare_methods({"a": (validation[1], s[1])}, validation[0], s[0], weights, "a", LIMITS)
        for s in (scored, flipped)
    )
    assert first.methods[0].threshold == second.methods[0].threshold
    assert first.methods[0].best != second.methods[0].best
    at_limit = first.methods[0].at_limits[0]
    assert at_limit.metrics == compute_metrics(scored[0], scored[1], at_limit.threshold)


def test_every_method_is_compared_with_the_reference() -> None:
    validation, scored = _split(1, 0.3), _split(2, 0.3)
    better = (np.clip(validation[1] + 0.2 * validation[0], 0, 1), scored[1] + 0.2 * scored[0])
    weights = np.random.default_rng(0).multinomial(600, np.full(600, 1 / 600), size=200) * 1.0
    result = compare_methods(
        {"plain": (validation[1], scored[1]), "better": better},
        validation[0],
        scored[0],
        weights,
        "plain",
        LIMITS,
    )
    [gap] = result.gaps
    assert (gap.matcher, gap.reference) == ("better", "plain")
    assert gap.f1.low > 0
    assert [limit for limit, _, _ in gap.recall_at_limits] == list(LIMITS)
    labels = scored[0]
    for limit, difference, ci in gap.recall_at_limits:
        # Accept only what beats the first non-match that must stay out: 5% or 10% of 300 may pass.
        blocked = [np.sort(s[~labels])[::-1][int(limit * 300)] for s in (better[1], scored[1])]
        expected = np.mean(better[1][labels] > blocked[0]) - np.mean(scored[1][labels] > blocked[1])
        assert difference == pytest.approx(expected)
        assert difference > 0.05
        assert 0 < ci.low <= difference <= ci.high
    text = render_comparison(result, "Title", probabilities=("better",), rare_limit=0.1)
    assert "| better minus plain |" in text
    assert "with false alarms limited to 10.0%" in text
    strict = result.methods[1].at_limits[1].metrics
    assert strict.false_positive_rate is not None
    expected = precision_at_prevalence(strict.recall, strict.false_positive_rate, 0.01)
    [row] = [x for x in text.split("At 1% matches")[1].splitlines() if x.startswith("| better")]
    assert row.split(" | ")[2] == f"{expected:.3f}"


def test_ece_is_shown_only_for_methods_that_give_probabilities() -> None:
    validation, scored = _split(1, 0.4), _split(2, 0.4)
    both = (validation[1], scored[1])
    result = compare_methods(
        {"similarity": both, "model": both},
        validation[0],
        scored[0],
        np.ones((2, 600)),
        "model",
        LIMITS,
    )
    first = render_comparison(result, "T", probabilities=("model",), rare_limit=0.1).split("\n\n")[
        2
    ]
    cells = {row.split(" | ")[0]: row.split("|")[-2].strip() for row in first.splitlines()[2:]}
    assert cells["| similarity"] == ""
    assert float(cells["| model"]) == pytest.approx(result.methods[1].ece, abs=5e-4)


def test_extra_pairs_are_compared_with_each_other() -> None:
    validation, scored = _split(1, 0.3), _split(2, 0.3)
    better = (np.clip(validation[1] + 0.2 * validation[0], 0, 1), scored[1] + 0.2 * scored[0])
    plain = (validation[1], scored[1])
    result = compare_methods(
        {"plain": plain, "better": better, "same": plain},
        validation[0],
        scored[0],
        np.random.default_rng(0).multinomial(600, np.full(600, 1 / 600), size=50) * 1.0,
        "better",
        LIMITS,
        extra_pairs=[("same", "plain")],
    )
    assert [(g.matcher, g.reference) for g in result.gaps] == [
        ("plain", "better"),
        ("same", "better"),
        ("same", "plain"),
    ]
    assert result.gaps[-1].f1_difference == 0
    assert (result.gaps[-1].f1.low, result.gaps[-1].f1.high) == (0, 0)
    assert result.gaps[0].f1_difference < 0


@pytest.mark.parametrize("extra", [("a", "missing"), ("missing", "a")])
def test_unknown_extra_pair_is_refused(extra: tuple[str, str]) -> None:
    labels, values = _split(1, 0.3)
    with pytest.raises(ValueError, match="missing was not scored"):
        compare_methods(
            {"a": (values, values)}, labels, labels, np.ones((1, 600)), "a", LIMITS, [extra]
        )


def test_unknown_reference_is_refused() -> None:
    validation = _split(1, 0.3)
    with pytest.raises(ValueError, match="reference"):
        compare_methods(
            {"a": (validation[1], validation[1])},
            validation[0],
            validation[0],
            np.ones((1, 600)),
            "b",
            LIMITS,
        )


def test_subgroup_uses_the_thresholds_of_the_whole_comparison() -> None:
    validation, scored = _split(1, 0.4), _split(2, 0.4)
    result = compare_methods(
        {"a": (validation[1], scored[1])},
        validation[0],
        scored[0],
        np.ones((2, 600)),
        "a",
        LIMITS,
    )
    mask = np.arange(600) < 100
    [(name, metrics)] = subgroup(result, {"a": scored[1]}, scored[0], mask)
    assert name == "a"
    assert metrics == compute_metrics(scored[0][mask], scored[1][mask], result.methods[0].threshold)
