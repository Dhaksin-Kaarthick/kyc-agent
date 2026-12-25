import numpy as np
import pytest

from kyc.evaluation.metrics import best_f1_threshold, bootstrap_f1, compute_metrics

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


def test_bootstrap_is_repeatable() -> None:
    rng = np.random.default_rng(1)
    labels = rng.random(200) < 0.5
    scores = rng.random(200) * 0.7 + labels * 0.3
    clusters = [f"c{i % 60}" for i in range(200)]
    first = bootstrap_f1(labels, scores, clusters, 0.5, seed=7, n_resamples=200)
    assert first == bootstrap_f1(labels, scores, clusters, 0.5, seed=7, n_resamples=200)
    assert first.low <= compute_metrics(labels, scores, 0.5).f1 <= first.high


def test_bootstrap_resamples_clusters_not_pairs() -> None:
    # Only one cluster: every resample is the whole data set, so the interval has no width.
    interval = bootstrap_f1(LABELS, SCORES, ["c"] * 4, 0.5, seed=0, n_resamples=50)
    assert interval.low == interval.high == 0.5


@pytest.mark.parametrize(
    ("labels", "scores"),
    [(np.array([], dtype=bool), np.array([])), (np.array([True]), np.array([0.1, 0.2]))],
)
def test_empty_or_mismatched_input_raises(labels: np.ndarray, scores: np.ndarray) -> None:
    with pytest.raises(ValueError):
        compute_metrics(labels, scores, 0.5)
