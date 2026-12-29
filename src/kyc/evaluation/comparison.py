"""Compare matchers on one split, with every threshold chosen on validation."""

from collections.abc import Collection, Mapping, Sequence

import numpy as np
from pydantic import BaseModel

from kyc.evaluation.metrics import (
    BoolArray,
    FloatArray,
    Interval,
    MatchMetrics,
    best_f1_threshold,
    bootstrap_f1,
    compute_metrics,
    paired_f1_difference,
    paired_recall_at_fpr_difference,
    threshold_at_fpr,
)

RARE = (0.1, 0.01, 0.001)


def expected_calibration_error(labels: BoolArray, probabilities: FloatArray) -> float:
    """Average gap between predicted and actual match rates over ten equal-width bins."""
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("calibration needs probabilities between 0 and 1")
    bins = np.minimum((probabilities * 10).astype(int), 9)
    gaps = [
        abs(probabilities[bins == b].mean() - labels[bins == b].mean()) * np.mean(bins == b)
        for b in np.unique(bins)
    ]
    return float(sum(gaps))


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float:
    """Precision to expect when only this share of pairs are matches."""
    hits, alarms = recall * prevalence, fpr * (1 - prevalence)
    return hits / (hits + alarms) if hits + alarms else 0.0


class AtLimit(BaseModel):
    """Result with the threshold set on validation to respect a false-positive limit."""

    limit: float
    threshold: float
    metrics: MatchMetrics


class MethodResult(BaseModel):
    """One matcher on the scored split."""

    matcher: str
    threshold: float
    best: MatchMetrics
    f1_ci: Interval
    at_limits: list[AtLimit]
    ece: float | None


class Gap(BaseModel):
    """A matcher minus the reference, on the same resamples."""

    matcher: str
    reference: str
    f1_difference: float
    f1: Interval
    recall_at_limits: list[tuple[float, float, Interval]]


class Comparison(BaseModel):
    """Every method and its gap to the reference."""

    methods: list[MethodResult]
    gaps: list[Gap]


def compare_methods(
    scores: Mapping[str, tuple[FloatArray, FloatArray]],
    validation_labels: BoolArray,
    labels: BoolArray,
    weights: FloatArray,
    reference: str,
    limits: Sequence[float],
    extra_pairs: Sequence[tuple[str, str]] = (),
) -> Comparison:
    """Score every method. ``scores`` holds validation scores and scores on the chosen split.

    Every method is compared with ``reference``; ``extra_pairs`` adds (method, other) comparisons.
    Recall gaps at a limit are read at equal false-positive rates on the scored split, with
    thresholds refitted in every resample; they compare rankings and are not operating points.
    """
    for name in (reference, *(name for pair in extra_pairs for name in pair)):
        if name not in scores:
            raise ValueError(f"the reference {name} was not scored")
    methods = []
    for name, (validation, scored) in scores.items():
        threshold = best_f1_threshold(validation_labels, validation)
        at_limits = []
        for limit in limits:
            cut = threshold_at_fpr(validation_labels, validation, limit)
            metrics = compute_metrics(labels, scored, cut)
            at_limits.append(AtLimit(limit=limit, threshold=cut, metrics=metrics))
        is_probability = scored.min() >= 0 and scored.max() <= 1
        methods.append(
            MethodResult(
                matcher=name,
                threshold=threshold,
                best=compute_metrics(labels, scored, threshold),
                f1_ci=bootstrap_f1(labels, scored, threshold, weights),
                at_limits=at_limits,
                ece=expected_calibration_error(labels, scored) if is_probability else None,
            )
        )
    found = {m.matcher: m for m in methods}
    gaps = []
    for name, other in [*((n, reference) for n in scores if n != reference), *extra_pairs]:
        method, base = found[name], found[other]
        own, base_scores = scores[name][1], scores[other][1]
        recalls = []
        for limit in limits:
            cuts = [threshold_at_fpr(labels, s, limit) for s in (own, base_scores)]
            gap = (
                compute_metrics(labels, own, cuts[0]).recall
                - compute_metrics(labels, base_scores, cuts[1]).recall
            )
            ci = paired_recall_at_fpr_difference(labels, base_scores, own, limit, weights)
            recalls.append((limit, gap, ci))
        gaps.append(
            Gap(
                matcher=name,
                reference=other,
                f1_difference=method.best.f1 - base.best.f1,
                f1=paired_f1_difference(
                    labels, base_scores, base.threshold, own, method.threshold, weights
                ),
                recall_at_limits=recalls,
            )
        )
    return Comparison(methods=methods, gaps=gaps)


def _rate(metrics: MatchMetrics) -> float:
    return metrics.false_positive_rate or 0.0


def subgroup(
    result: Comparison, scores: Mapping[str, FloatArray], labels: BoolArray, mask: BoolArray
) -> list[tuple[str, MatchMetrics]]:
    """Every method on part of the split, with its threshold unchanged."""
    return [
        (m.matcher, compute_metrics(labels[mask], scores[m.matcher][mask], m.threshold))
        for m in result.methods
    ]


def render_comparison(
    result: Comparison, title: str, probabilities: Collection[str], rare_limit: float
) -> str:
    """Markdown tables. ECE is shown only for ``probabilities``, the methods that output them."""
    limits = [item.limit for item in result.methods[0].at_limits]
    lines = [
        f"# {title}",
        "",
        "Thresholds are chosen on validation. The limit columns show recall, with the "
        "false-positive rate actually reached in brackets.",
        "",
        "| Matcher | Precision | Recall | F1 (95% CI) | FPR | "
        + " | ".join(f"Limit {limit:.1%}" for limit in limits)
        + " | ECE |",
        "|---|---|---|---|---|" + "---|" * len(limits) + "---|",
    ]
    for m in result.methods:
        cells = [f"{a.metrics.recall:.3f} ({_rate(a.metrics):.3f})" for a in m.at_limits]
        ece = f"{m.ece:.3f}" if m.ece is not None and m.matcher in probabilities else ""
        lines.append(
            f"| {m.matcher} | {m.best.precision:.3f} | {m.best.recall:.3f} | {m.best.f1:.3f} "
            f"({m.f1_ci.low:.3f}-{m.f1_ci.high:.3f}) | {_rate(m.best):.3f} "
            f"| {' | '.join(cells)} | {ece} |"
        )
    lines += [
        "",
        "Differences, paired. Recall is read at the same false-positive rate on this split, with "
        "thresholds refitted in every resample.",
        "",
        "| Difference | F1 | " + " | ".join(f"Recall at {limit:.1%}" for limit in limits) + " |",
        "|---|---|" + "---|" * len(limits),
    ]
    for g in result.gaps:
        cells = [
            f"{gap:+.3f} ({ci.low:+.3f} to {ci.high:+.3f})" for _, gap, ci in g.recall_at_limits
        ]
        lines.append(
            f"| {g.matcher} minus {g.reference} | {g.f1_difference:+.4f} ({g.f1.low:+.4f} to "
            f"{g.f1.high:+.4f}) | {' | '.join(cells)} |"
        )
    lines += [
        "",
        f"Expected precision when matches are rare, with false alarms limited to {rare_limit:.1%}:",
        "",
        "| Matcher | " + " | ".join(f"At {share:.4g}% matches" for share in (10, 1, 0.1)) + " |",
        "|---|---|---|---|",
    ]
    for m in result.methods:
        [strict] = [a.metrics for a in m.at_limits if a.limit == rare_limit]
        cells = [f"{precision_at_prevalence(strict.recall, _rate(strict), p):.3f}" for p in RARE]
        lines.append(f"| {m.matcher} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"
