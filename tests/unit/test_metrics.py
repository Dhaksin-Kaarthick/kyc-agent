import numpy as np
import pytest

from kyc.evaluation.metrics import (
    ClusterPair,
    best_f1_threshold,
    bootstrap_f1,
    bootstrap_weights,
    compute_metrics,
    mean_shift,
    paired_f1_difference,
    paired_fpr_difference,
    paired_recall_at_fpr_difference,
    paired_recall_difference,
    threshold_at_fpr,
)

LABELS = np.array([True, True, False, False])
SCORES = np.array([0.9, 0.4, 0.6, 0.1])


def test_known_confusion_matrix() -> None:
    result = compute_metrics(LABELS, SCORES, 0.5)
    assert (result.tp, result.fp, result.tn, result.fn) == (1, 1, 1, 1)
    assert (result.precision, result.recall, result.f1, result.false_positive_rate) == (
        0.5,
        0.5,
        0.5,
        0.5,
    )


def test_score_equal_to_threshold_is_a_match() -> None:
    assert compute_metrics(np.array([True]), np.array([0.5]), 0.5).tp == 1


def test_no_predicted_positives_gives_zero_f1() -> None:
    result = compute_metrics(LABELS, SCORES, 2.0)
    assert (result.precision, result.recall, result.f1) == (0.0, 0.0, 0.0)


def test_no_negatives_gives_none_fpr() -> None:
    result = compute_metrics(np.array([True]), np.array([1.0]), 0.5)
    assert result.false_positive_rate is None


def test_threshold_ties_prefer_higher() -> None:
    assert best_f1_threshold(np.array([True, False]), np.array([0.8, 0.2])) == 0.8


def test_threshold_maximises_f1() -> None:
    rng = np.random.default_rng(0)
    labels = rng.random(300) < 0.5
    scores = np.round(rng.random(300) * 0.7 + labels * 0.3, 2)
    brute = max(np.unique(scores), key=lambda t: (compute_metrics(labels, scores, t).f1, t))
    assert best_f1_threshold(labels, scores) == brute


def _data(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    labels = rng.random(n) < 0.5
    return labels, rng.random(n) * 0.7 + labels * 0.3


def test_bootstrap_is_repeatable() -> None:
    labels, scores = _data()
    clusters = [ClusterPair(f"c{i % 60}", f"c{i % 60}") for i in range(200)]
    weights = bootstrap_weights(clusters, seed=7, n_resamples=200)
    assert np.array_equal(weights, bootstrap_weights(clusters, seed=7, n_resamples=200))
    interval = bootstrap_f1(labels, scores, 0.5, weights)
    assert interval.low <= compute_metrics(labels, scores, 0.5).f1 <= interval.high


def test_match_weight_is_single_cluster_count() -> None:
    weights = bootstrap_weights([ClusterPair(c, c) for c in "abc"], seed=0, n_resamples=100)
    # One pair per cluster, so each resample's weights are the cluster counts and sum to 3.
    assert (weights.sum(axis=1) == 3).all()
    assert weights.max() > 1


def test_pair_weight_is_product_of_cluster_counts() -> None:
    pairs = [ClusterPair("a", "a"), ClusterPair("b", "b"), ClusterPair("a", "b")]
    weights = bootstrap_weights(pairs, seed=0, n_resamples=100)
    assert np.array_equal(weights[:, 2], weights[:, 0] * weights[:, 1])


def test_shared_right_cluster_widens_interval() -> None:
    labels, scores = _data()
    ids = [f"c{i}" for i in range(200)]
    own = [ClusterPair(c, c if m else f"r{c}") for c, m in zip(ids, labels, strict=True)]
    hub = [ClusterPair(c, c if m else "hub") for c, m in zip(ids, labels, strict=True)]
    widths = []
    for clusters in (own, hub):
        interval = bootstrap_f1(labels, scores, 0.5, bootstrap_weights(clusters, 3, 500))
        widths.append(interval.high - interval.low)
    assert widths[1] > widths[0]


def test_paired_difference_of_identical_scores_is_zero() -> None:
    labels, scores = _data()
    weights = bootstrap_weights([ClusterPair(f"c{i}", f"c{i}") for i in range(200)], 3, 50)
    interval = paired_f1_difference(labels, scores, 0.5, scores, 0.5, weights)
    assert interval.low == interval.high == 0.0


def test_paired_difference_is_candidate_minus_baseline() -> None:
    labels, scores = _data()
    weights = bootstrap_weights([ClusterPair(f"c{i}", f"c{i}") for i in range(200)], 3, 50)
    perfect = labels.astype(np.float64)
    assert paired_f1_difference(labels, scores, 0.5, perfect, 0.5, weights).low > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_scores_raise(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        compute_metrics(np.array([True, False]), np.array([0.1, bad]), 0.5)


@pytest.mark.parametrize(
    ("labels", "scores"),
    [(np.array([], dtype=bool), np.array([])), (np.array([True]), np.array([0.1, 0.2]))],
)
def test_empty_or_mismatched_input_raises(labels: np.ndarray, scores: np.ndarray) -> None:
    with pytest.raises(ValueError):
        compute_metrics(labels, scores, 0.5)


def test_threshold_at_fpr_is_the_lowest_allowed() -> None:
    labels = np.array([True, False, False, False, False])
    scores = np.array([0.25, 0.1, 0.2, 0.3, 0.9])
    threshold = threshold_at_fpr(labels, scores, 0.25)
    assert 0.3 < threshold <= 0.9
    assert compute_metrics(labels, scores, threshold).false_positive_rate == 0.25
    # Anything lower lets the 0.3 through.
    assert compute_metrics(labels, scores, 0.3).false_positive_rate == 0.5


@pytest.mark.parametrize("max_fpr", [0.0, 0.1, 0.25, 0.3, 0.5, 1.0])
def test_threshold_at_fpr_never_exceeds_the_limit_with_ties(max_fpr: float) -> None:
    labels = np.array([False] * 6 + [True])
    scores = np.array([0.5, 0.5, 0.5, 0.5, 0.8, 0.8, 0.9])
    achieved = compute_metrics(labels, scores, threshold_at_fpr(labels, scores, max_fpr))
    assert achieved.false_positive_rate is not None
    assert achieved.false_positive_rate <= max_fpr


def test_threshold_at_fpr_reproduces_a_rate_it_was_given() -> None:
    labels, scores = _data()
    rate = compute_metrics(labels, scores, 0.5).false_positive_rate
    assert rate is not None
    achieved = compute_metrics(labels, scores, threshold_at_fpr(labels, scores, rate))
    assert achieved.false_positive_rate == rate


def test_threshold_at_fpr_needs_negatives() -> None:
    with pytest.raises(ValueError, match="non-match"):
        threshold_at_fpr(np.array([True]), np.array([0.5]), 0.1)


@pytest.mark.parametrize("difference", [paired_fpr_difference, paired_recall_difference])
def test_paired_rate_difference_of_identical_scores_is_zero(difference) -> None:  # type: ignore[no-untyped-def]
    labels, scores = _data()
    weights = bootstrap_weights([ClusterPair(f"c{i}", f"c{i}") for i in range(200)], 3, 50)
    interval = difference(labels, scores, 0.5, scores, 0.5, weights)
    assert interval.low == interval.high == 0.0


def test_paired_rate_differences_are_candidate_minus_baseline() -> None:
    labels, scores = _data()
    weights = bootstrap_weights([ClusterPair(f"c{i}", f"c{i}") for i in range(200)], 3, 50)
    perfect = labels.astype(np.float64)
    assert paired_fpr_difference(labels, scores, 0.5, perfect, 0.5, weights).high < 0
    assert paired_recall_difference(labels, scores, 0.5, perfect, 0.5, weights).low > 0


def test_mean_shift_of_a_constant_is_that_constant() -> None:
    interval = mean_shift(np.full(30, 5.0), seed=1, n_resamples=100)
    assert (interval.low, interval.high) == (5.0, 5.0)


def test_mean_shift_interval_covers_the_mean_and_is_repeatable() -> None:
    shifts = np.random.default_rng(0).normal(3, 10, 30)
    interval = mean_shift(shifts, seed=1, n_resamples=2000)
    assert interval.low < shifts.mean() < interval.high
    assert interval == mean_shift(shifts, seed=1, n_resamples=2000)
    # About 1.96 standard errors either side.
    assert interval.high - interval.low == pytest.approx(3.92 * shifts.std() / 30**0.5, rel=0.1)


@pytest.mark.parametrize("bad", [np.array([]), np.array([1.0, np.nan])])
def test_mean_shift_refuses_missing_values(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        mean_shift(bad, seed=1, n_resamples=10)


def _ranked(n: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels, scores = _data(n)
    weights = bootstrap_weights([ClusterPair(f"c{i}", f"c{i}") for i in range(n)], 3, 200)
    return labels, scores, weights


def test_recall_at_fpr_difference_is_zero_for_the_same_ranking() -> None:
    labels, scores, weights = _ranked()
    # Squaring keeps the order, so the refitted thresholds must accept exactly the same pairs.
    interval = paired_recall_at_fpr_difference(labels, scores, scores**2, 0.05, weights)
    assert interval.low == interval.high == 0.0


def test_recall_at_fpr_difference_matches_the_plain_calculation() -> None:
    labels, scores, _ = _ranked()
    other = np.random.default_rng(5).random(labels.size)
    once = np.ones((1, labels.size))

    def recall(values: np.ndarray) -> float:
        return compute_metrics(labels, values, threshold_at_fpr(labels, values, 0.1)).recall

    interval = paired_recall_at_fpr_difference(labels, scores, other, 0.1, once)
    assert interval.low == pytest.approx(recall(other) - recall(scores))


def test_refitting_the_threshold_widens_the_interval() -> None:
    labels, scores, weights = _ranked()
    other = labels * 0.3 + np.random.default_rng(5).random(labels.size) * 0.7
    fixed = paired_recall_difference(
        labels,
        scores,
        threshold_at_fpr(labels, scores, 0.05),
        other,
        threshold_at_fpr(labels, other, 0.05),
        weights,
    )
    refitted = paired_recall_at_fpr_difference(labels, scores, other, 0.05, weights)
    assert refitted.high - refitted.low > fixed.high - fixed.low
