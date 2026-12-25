"""Binary matching metrics, threshold choice and a clustered bootstrap."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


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


def bootstrap_f1(
    labels: BoolArray,
    scores: FloatArray,
    clusters: Sequence[str],
    threshold: float,
    seed: int,
    n_resamples: int,
) -> Interval:
    """Percentile interval for F1, resampling whole clusters since their pairs are dependent."""
    _check(labels, scores)
    if len(clusters) != labels.size:
        raise ValueError("clusters must have one entry per pair")
    _, index = np.unique(np.asarray(clusters), return_inverse=True)
    predicted = scores >= threshold
    per_cluster = [
        np.bincount(index, weights=mask.astype(np.float64))
        for mask in (predicted & labels, predicted & ~labels, ~predicted & labels)
    ]
    n_clusters = per_cluster[0].size
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        picked = rng.integers(0, n_clusters, n_clusters)
        tp, fp, fn = (counts[picked].sum() for counts in per_cluster)
        total = 2 * tp + fp + fn
        values[i] = 2 * tp / total if total else 0.0
    low, high = np.percentile(values, [2.5, 97.5])
    return Interval(low=float(low), high=float(high))
