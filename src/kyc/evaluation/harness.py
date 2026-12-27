"""Run matchers on the frozen benchmark and record what produced each number."""

import csv
import hashlib
import re
import statistics
import subprocess
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from pydantic import BaseModel, JsonValue

from kyc.common.models import LabelledPair, Split
from kyc.evaluation.metrics import (
    BoolArray,
    ClusterPair,
    FloatArray,
    Interval,
    MatchMetrics,
    best_f1_threshold,
    bootstrap_f1,
    bootstrap_recall,
    bootstrap_weights,
    compute_metrics,
    paired_f1_difference,
    paired_fpr_difference,
    paired_recall_difference,
    threshold_at_fpr,
)
from kyc.evaluation.splits import SplitRow
from kyc.matching.base import Matcher


class Benchmark(NamedTuple):
    """Everything a matcher is evaluated on."""

    validation: Sequence[LabelledPair]
    test: Sequence[LabelledPair]
    test_clusters: Sequence[ClusterPair]
    test_overlaps_train: Sequence[bool]
    cross_script: Sequence[LabelledPair]
    cross_script_clusters: Sequence[ClusterPair]


class MatcherResult(BaseModel):
    """One matcher's scores; the threshold is chosen on validation only."""

    matcher: str
    threshold: float
    validation: MatchMetrics
    test: MatchMetrics
    test_f1_ci: Interval
    test_f1_no_overlap: float
    cross_script_recall: float
    cross_script_recall_ci: Interval
    latency_ms_per_pair: float
    weights_sha256: str | None = None


class Difference(BaseModel):
    """Test F1 of a candidate minus the baseline, on shared resamples."""

    baseline: str
    candidate: str
    f1_difference: float
    ci: Interval
    only_baseline_right: int
    only_candidate_right: int


class EqualFprResult(BaseModel):
    """A matcher held to the baseline's validation false-positive rate, then scored on test."""

    baseline: str
    matcher: str
    max_fpr: float
    threshold: float
    test: MatchMetrics
    recall_difference: float
    recall_ci: Interval
    fpr_difference: float
    fpr_ci: Interval


class Evaluation(NamedTuple):
    """A result plus the raw scores needed for paired comparisons."""

    result: MatcherResult
    test_scores: FloatArray
    validation_scores: FloatArray
    cross_scores: FloatArray


class RunRecord(BaseModel):
    """Results plus everything needed to reproduce them."""

    run_id: str
    git_commit: str
    git_dirty: bool
    config: dict[str, JsonValue]
    dataset_sha256: str
    split_sha256: str
    results: list[MatcherResult]
    differences: list[Difference]
    equal_fpr: list[EqualFprResult]


def read_pairs(path: Path, sha256: str) -> list[LabelledPair]:
    """Read pairs from a file whose content must match the frozen checksum."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"{path.name} content differs from the frozen split; run build_dataset.py")
    return [LabelledPair.model_validate_json(line) for line in content.splitlines()]


def load_split(
    processed_dir: Path, split: Split, manifest: Sequence[SplitRow], sha256: str
) -> list[LabelledPair]:
    """Read one split's pairs, checking ids and content against the freeze."""
    path = processed_dir / f"{split}.jsonl"
    pairs = read_pairs(path, sha256)
    frozen = sorted(row.pair_id for row in manifest if row.split == split)
    if sorted(pair.pair_id for pair in pairs) != frozen:
        raise ValueError(f"{path.name} does not match the frozen split; run build_dataset.py")
    return pairs


def _labels(pairs: Sequence[LabelledPair]) -> BoolArray:
    return np.array([pair.is_match for pair in pairs], dtype=np.bool_)


def _score(matcher: Matcher, pairs: Sequence[LabelledPair]) -> FloatArray:
    # Only the records are passed on, so a matcher cannot see a label.
    return np.array(matcher.score_pairs([(p.left, p.right) for p in pairs]), dtype=np.float64)


def evaluate_matcher(
    matcher: Matcher, benchmark: Benchmark, *, seed: int, n_resamples: int
) -> Evaluation:
    """Choose a threshold on validation, then use it unchanged everywhere else."""
    validation_labels = _labels(benchmark.validation)
    validation_scores = _score(matcher, benchmark.validation)
    threshold = best_f1_threshold(validation_labels, validation_scores)

    started = time.perf_counter()
    scores = _score(matcher, benchmark.test)
    latency = (time.perf_counter() - started) * 1000 / len(benchmark.test)
    labels = _labels(benchmark.test)
    clean = ~np.array(benchmark.test_overlaps_train, dtype=np.bool_)

    cross_scores = _score(matcher, benchmark.cross_script)
    cross_weights = bootstrap_weights(benchmark.cross_script_clusters, seed, n_resamples)
    result = MatcherResult(
        matcher=matcher.name,
        threshold=threshold,
        validation=compute_metrics(validation_labels, validation_scores, threshold),
        test=compute_metrics(labels, scores, threshold),
        test_f1_ci=bootstrap_f1(
            labels,
            scores,
            threshold,
            bootstrap_weights(benchmark.test_clusters, seed, n_resamples),
        ),
        test_f1_no_overlap=compute_metrics(labels[clean], scores[clean], threshold).f1,
        cross_script_recall=float(np.mean(cross_scores >= threshold)),
        cross_script_recall_ci=bootstrap_recall(cross_scores, threshold, cross_weights),
        latency_ms_per_pair=latency,
        weights_sha256=getattr(matcher, "weights_sha256", None),
    )
    return Evaluation(result, scores, validation_scores, cross_scores)


def only_one_right(
    labels: BoolArray,
    baseline: FloatArray,
    baseline_threshold: float,
    candidate: FloatArray,
    candidate_threshold: float,
) -> tuple[int, int]:
    """Pairs only the baseline gets right, and pairs only the candidate gets right."""
    base_right = (baseline >= baseline_threshold) == labels
    candidate_right = (candidate >= candidate_threshold) == labels
    return int(np.sum(base_right & ~candidate_right)), int(np.sum(candidate_right & ~base_right))


def _differences(
    baseline: str, evaluations: Sequence[Evaluation], labels: BoolArray, weights: FloatArray
) -> list[Difference]:
    [base] = [e for e in evaluations if e.result.matcher == baseline]
    differences = []
    for other in evaluations:
        if other is base:
            continue
        scores = (
            labels,
            base.test_scores,
            base.result.threshold,
            other.test_scores,
            other.result.threshold,
        )
        only_base, only_other = only_one_right(*scores)
        differences.append(
            Difference(
                baseline=baseline,
                candidate=other.result.matcher,
                f1_difference=other.result.test.f1 - base.result.test.f1,
                ci=paired_f1_difference(*scores, weights),
                only_baseline_right=only_base,
                only_candidate_right=only_other,
            )
        )
    return differences


def _rate(metrics: MatchMetrics) -> float:
    if metrics.false_positive_rate is None:
        raise ValueError("a false-positive rate needs at least one non-match")
    return metrics.false_positive_rate


def _equal_fpr(
    baseline: str, evaluations: Sequence[Evaluation], benchmark: Benchmark, weights: FloatArray
) -> list[EqualFprResult]:
    """Compare every matcher with the baseline at the baseline's validation false-positive rate."""
    [base] = [e for e in evaluations if e.result.matcher == baseline]
    max_fpr = _rate(base.result.validation)
    validation_labels, labels = _labels(benchmark.validation), _labels(benchmark.test)
    results = []
    for other in evaluations:
        if other is base:
            continue
        threshold = threshold_at_fpr(validation_labels, other.validation_scores, max_fpr)
        test = compute_metrics(labels, other.test_scores, threshold)
        scores = (labels, base.test_scores, base.result.threshold, other.test_scores, threshold)
        results.append(
            EqualFprResult(
                baseline=baseline,
                matcher=other.result.matcher,
                max_fpr=max_fpr,
                threshold=threshold,
                test=test,
                recall_difference=test.recall - base.result.test.recall,
                recall_ci=paired_recall_difference(*scores, weights),
                fpr_difference=_rate(test) - _rate(base.result.test),
                fpr_ci=paired_fpr_difference(*scores, weights),
            )
        )
    return results


def _write_scores(path: Path, evaluations: Sequence[Evaluation], benchmark: Benchmark) -> None:
    """Save every score by pair id. Names are left out, so the file holds no source data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["pair_id", "matcher", "score"])
        for evaluation in evaluations:
            for pairs, scores in (
                (benchmark.validation, evaluation.validation_scores),
                (benchmark.test, evaluation.test_scores),
                (benchmark.cross_script, evaluation.cross_scores),
            ):
                writer.writerows(
                    (pair.pair_id, evaluation.result.matcher, float(score))
                    for pair, score in zip(pairs, scores, strict=True)
                )


def _git(repo: Path, *args: str) -> str | None:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


def run_matchers(
    matchers: Iterable[Matcher],
    benchmark: Benchmark,
    *,
    config: dict[str, JsonValue],
    seed: int,
    n_resamples: int,
    dataset_sha256: str,
    split_sha256: str,
    repo: Path,
    baseline: str,
    runs_dir: Path | None = None,
) -> RunRecord:
    """Evaluate every matcher, compare each with the baseline, and attach provenance.

    With ``runs_dir``, also saves each pair's scores to ``<runs_dir>/<run_id>/scores.csv``.
    """
    commit = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain")
    weights = bootstrap_weights(benchmark.test_clusters, seed, n_resamples)
    evaluations = [
        evaluate_matcher(m, benchmark, seed=seed, n_resamples=n_resamples) for m in matchers
    ]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    if runs_dir is not None:
        _write_scores(runs_dir / run_id / "scores.csv", evaluations, benchmark)
    return RunRecord(
        run_id=run_id,
        git_commit=commit or "unknown",
        git_dirty=status is None or bool(status),
        config=config,
        dataset_sha256=dataset_sha256,
        split_sha256=split_sha256,
        results=[evaluation.result for evaluation in evaluations],
        differences=_differences(baseline, evaluations, _labels(benchmark.test), weights),
        equal_fpr=_equal_fpr(baseline, evaluations, benchmark, weights),
    )


def describe_commit(repo: Path) -> str:
    """The current commit, marked when there are uncommitted changes."""
    commit = _git(repo, "rev-parse", "HEAD") or "unknown"
    return f"{commit}-dirty" if _git(repo, "status", "--porcelain") else commit


def load_run_config(folder: Path, name: str) -> dict[str, JsonValue]:
    """Read a matching config, adding the model settings when it uses embedding matchers."""
    config = dict(yaml.safe_load((folder / name).read_text(encoding="utf-8")))
    if any(matcher.startswith("embedding_") for matcher in config["matchers"]):
        config["embedding"] = yaml.safe_load((folder / "embedding.yaml").read_text("utf-8"))
    return config


def check_config(record: RunRecord, config: dict[str, JsonValue]) -> None:
    """Refuse to build a table from a run made with other settings."""
    if record.config != config:
        raise ValueError("the newest run used other settings; run run_matching.py again")


def render_table(record: RunRecord) -> str:
    """Markdown results table. Holds only values that are identical from run to run."""
    lines = [
        "# Matching results (generated by eval/scripts/make_tables.py)",
        "",
        f"Dataset `{record.dataset_sha256[:12]}`, split `{record.split_sha256[:12]}`. "
        "Thresholds chosen on validation.",
        "",
        "| Matcher | Threshold | Val F1 | Test precision | Test recall | Test F1 (95% CI) "
        "| Test FPR |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in record.results:
        fpr = "n/a" if r.test.false_positive_rate is None else f"{r.test.false_positive_rate:.3f}"
        lines.append(
            f"| {r.matcher} | {r.threshold:.3f} | {r.validation.f1:.3f} | {r.test.precision:.3f} "
            f"| {r.test.recall:.3f} | {r.test.f1:.3f} "
            f"({r.test_f1_ci.low:.3f}-{r.test_f1_ci.high:.3f}) | {fpr} |"
        )
    lines += [
        "",
        "| Matcher | Test F1 without train overlap | Cross-script recall (95% CI) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {r.matcher} | {r.test_f1_no_overlap:.3f} | {r.cross_script_recall:.3f} "
        f"({r.cross_script_recall_ci.low:.3f}-{r.cross_script_recall_ci.high:.3f}) |"
        for r in record.results
    ]
    lines += [
        "",
        "| Test F1 difference | Value (95% CI, paired) "
        "| Only the first is right | Only the second is right |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {d.candidate} minus {d.baseline} | {d.f1_difference:+.4f} "
        f"({d.ci.low:+.4f} to {d.ci.high:+.4f}) "
        f"| {d.only_candidate_right} | {d.only_baseline_right} |"
        for d in record.differences
    ]
    lines += _equal_fpr_lines(record.equal_fpr)
    if any(r.cross_script_recall == 0 for r in record.results):
        lines += [
            "",
            "A cross-script recall of 0.000 is an estimate from a small set. Resampling cannot "
            "widen its interval, so it does not show that the true value is exactly zero.",
        ]
    return "\n".join(lines) + "\n"


def _signed(value: float, ci: Interval) -> str:
    return f"{value:+.4f} ({ci.low:+.4f} to {ci.high:+.4f})"


def _equal_fpr_lines(results: Sequence[EqualFprResult]) -> list[str]:
    if not results:
        return []
    return [
        "",
        f"At the same false-positive rate: thresholds set so that the validation rate is at most "
        f"that of {results[0].baseline} ({results[0].max_fpr:.3f}). Differences are the matcher "
        f"minus {results[0].baseline}, with paired 95% intervals.",
        "",
        "| Matcher | Threshold | Test FPR | Test recall | Recall difference | FPR difference |",
        "|---|---|---|---|---|---|",
        *(
            f"| {r.matcher} | {r.threshold:.3f} | {_rate(r.test):.3f} | {r.test.recall:.3f} "
            f"| {_signed(r.recall_difference, r.recall_ci)} "
            f"| {_signed(r.fpr_difference, r.fpr_ci)} |"
            for r in results
        ),
    ]


def render_seed_summary(record: RunRecord) -> str:
    """Mean and sample standard deviation for matchers named ``<name>_seed<n>``; else empty."""
    groups: dict[str, list[MatcherResult]] = {}
    for result in record.results:
        if found := re.fullmatch(r"(.+)_seed\d+", result.matcher):
            groups.setdefault(found[1], []).append(result)
    if not groups:
        return ""

    def spread(values: list[float]) -> str:
        return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"

    lines = [
        "",
        "| Mean ± SD over seeds | Seeds | Test F1 | Test recall | Test FPR "
        "| F1 without train overlap | Cross-script recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, runs in groups.items():
        columns = [
            spread([r.test.f1 for r in runs]),
            spread([r.test.recall for r in runs]),
            spread([r.test.false_positive_rate or 0.0 for r in runs]),
            spread([r.test_f1_no_overlap for r in runs]),
            spread([r.cross_script_recall for r in runs]),
        ]
        lines.append(f"| {name} | {len(runs)} | {' | '.join(columns)} |")
    return "\n".join(lines) + "\n"
