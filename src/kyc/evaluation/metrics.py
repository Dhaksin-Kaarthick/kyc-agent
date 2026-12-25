"""Binary matching metrics, threshold choice and a clustered bootstrap."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


class ClusterPair(NamedTuple):
    """Hashed cluster keys of a pair's two sides."""

    left: str
    right: str


class MatchMetrics(BaseModel):
    """Precision, recall, F1 and the confusion counts at one threshold."""

    precision: float
    recall: float
    f1: float
    false_positive_rate: float | None
    tp: int
    fp: int
    tn: int
    fn: int


class Interval(BaseModel):
    """A 95% confidence interval."""

    low: float
    high: float


def _check(labels: BoolArray, scores: FloatArray) -> None:
    if labels.shape != scores.shape or labels.size == 0:
        raise ValueError("labels and scores must be non-empty and the same length")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def compute_metrics(labels: BoolArray, scores: FloatArray, threshold: float) -> MatchMetrics:
    """Score ``scores >= threshold`` as a match."""
    _check(labels, scores)
    predicted = scores >= threshold
    tp = int(np.sum(predicted & labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    tn = int(np.sum(~predicted & ~labels))
    return MatchMetrics(
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, tp + fn),
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=fp / (fp + tn) if fp + tn else None,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def best_f1_threshold(labels: BoolArray, scores: FloatArray) -> float:
    """The distinct score with the highest F1; the highest such score wins ties."""
    _check(labels, scores)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    tp = np.cumsum(labels[order])
    # Last position of each run of equal scores: everything up to it is predicted positive.
    ends = np.append(np.nonzero(np.diff(ranked))[0], ranked.size - 1)
    f1 = 2 * tp[ends] / (ends + 1 + tp[-1])
    return float(ranked[ends[int(np.argmax(f1))]])


def bootstrap_weights(clusters: Sequence[ClusterPair], seed: int, n_resamples: int) -> FloatArray:
    """Pair weights for each resample, shaped (n_resamples, n_pairs).

    Clusters are drawn with replacement. A pair counts as often as both its clusters were
    drawn, multiplied, or as often as its one cluster when both sides share it (D-022).
    """
    keys = np.array([side for pair in clusters for side in pair])
    names, index = np.unique(keys, return_inverse=True)
    left, right = index.reshape(-1, 2).T
    n = names.size
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_resamples)
    weights = np.where(left == right, counts[:, left], counts[:, left] * counts[:, right])
    return weights.astype(np.float64)


def _weighted_f1(
    labels: BoolArray, scores: FloatArray, threshold: float, weights: FloatArray
) -> FloatArray:
    _check(labels, scores)
    if weights.shape[1:] != labels.shape:
        raise ValueError("weights must have one column per pair")
    predicted = scores >= threshold
    tp = weights @ (predicted & labels)
    wrong = weights @ (predicted != labels)
    total = 2 * tp + wrong
    f1: FloatArray = np.divide(2 * tp, total, out=np.zeros_like(total), where=total > 0)
    return f1


def _interval(values: FloatArray) -> Interval:
    low, high = np.percentile(values, [2.5, 97.5])
    return Interval(low=float(low), high=float(high))


def bootstrap_f1(
    labels: BoolArray, scores: FloatArray, threshold: float, weights: FloatArray
) -> Interval:
    """Percentile interval for F1 over the resamples in ``weights``."""
    return _interval(_weighted_f1(labels, scores, threshold, weights))


def paired_f1_difference(
    labels: BoolArray,
    scores_a: FloatArray,
    threshold_a: float,
    scores_b: FloatArray,
    threshold_b: float,
    weights: FloatArray,
) -> Interval:
    """Interval for F1(b) - F1(a), using the same resamples for both."""
    return _interval(
        _weighted_f1(labels, scores_b, threshold_b, weights)
        - _weighted_f1(labels, scores_a, threshold_a, weights)
    )


def bootstrap_recall(scores: FloatArray, threshold: float, weights: FloatArray) -> Interval:
    """Percentile interval for the share of scores at or above the threshold."""
    total = weights.sum(axis=1)
    hits = weights @ (scores >= threshold)
    return _interval(hits[total > 0] / total[total > 0])
