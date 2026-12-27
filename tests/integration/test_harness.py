import csv
import hashlib
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.harness import (
    Benchmark,
    RunRecord,
    check_config,
    evaluate_matcher,
    load_run_config,
    load_split,
    only_one_right,
    render_seed_summary,
    render_table,
    run_matchers,
)
from kyc.evaluation.metrics import ClusterPair, compute_metrics
from kyc.evaluation.splits import SplitRow
from kyc.matching.base import RecordPair
from kyc.matching.embedding import EmbeddingMatcher
from kyc.matching.fuzzy import FuzzyMatcher


def _record(name: str) -> CompanyRecord:
    return CompanyRecord(names=(name,), countries=(), registration_numbers=())


def _pairs(prefix: str, count: int = 40) -> list[LabelledPair]:
    pairs = []
    for i in range(count):
        match = i % 2 == 0
        right = f"Company {i} Ltd" if match else f"Zebra {i * 7919} Holdings"
        pairs.append(
            LabelledPair(
                pair_id=f"{prefix}{i}",
                left=_record(f"Company {i}"),
                right=_record(right),
                is_match=match,
            )
        )
    return pairs


CLUSTERS = [ClusterPair(f"c{i // 2}", f"c{i // 2}") for i in range(40)]


def _benchmark(test: list[LabelledPair]) -> Benchmark:
    return Benchmark(
        validation=_pairs("v"),
        test=test,
        test_clusters=CLUSTERS,
        test_overlaps_train=[i < 10 for i in range(40)],
        cross_script=[p for p in _pairs("x") if p.is_match],
        cross_script_clusters=CLUSTERS[:20],
    )


def _run(repo: Path) -> RunRecord:
    return run_matchers(
        [FuzzyMatcher(transliterate=False), FuzzyMatcher(transliterate=True)],
        _benchmark(_pairs("t")),
        config={"seed": 1, "n_resamples": 50},
        seed=1,
        n_resamples=50,
        dataset_sha256="d" * 64,
        split_sha256="s" * 64,
        repo=repo,
        baseline="fuzzy_raw",
    )


def test_threshold_comes_from_validation_only() -> None:
    matcher = FuzzyMatcher(transliterate=False)
    test = _pairs("t")
    flipped = [p.model_copy(update={"is_match": not p.is_match}) for p in test]
    first = evaluate_matcher(matcher, _benchmark(test), seed=1, n_resamples=20).result
    second = evaluate_matcher(matcher, _benchmark(flipped), seed=1, n_resamples=20).result
    assert first.threshold == second.threshold
    assert first.test != second.test


def test_run_is_repeatable(tmp_path: Path) -> None:
    volatile = {"run_id": True, "results": {"__all__": {"latency_ms_per_pair"}}}
    assert _run(tmp_path).model_dump(exclude=volatile) == _run(tmp_path).model_dump(
        exclude=volatile
    )


def test_run_record_has_provenance(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty", "-m", "x")
    record = _run(tmp_path)
    assert record.git_commit == git("rev-parse", "HEAD")
    assert record.git_dirty is False
    assert record.config == {"seed": 1, "n_resamples": 50}
    assert (record.dataset_sha256, record.split_sha256) == ("d" * 64, "s" * 64)
    (tmp_path / "new.txt").write_text("x", encoding="utf-8")
    assert _run(tmp_path).git_dirty is True


def test_table_omits_latency_and_run_id(tmp_path: Path) -> None:
    record = _run(tmp_path)
    changed = record.model_copy(
        update={
            "run_id": "other",
            "git_commit": "other",
            "results": [
                r.model_copy(update={"latency_ms_per_pair": 999.0}) for r in record.results
            ],
        }
    )
    assert render_table(record) == render_table(changed)
    assert "fuzzy_raw" in render_table(record)
    assert [d.candidate for d in record.differences] == ["fuzzy_translit"]


def test_table_refuses_run_with_other_config(tmp_path: Path) -> None:
    record = _run(tmp_path)
    check_config(record, {"seed": 1, "n_resamples": 50})
    with pytest.raises(ValueError, match="run_matching"):
        check_config(record, {"seed": 2, "n_resamples": 50})


def _write_split(path: Path, pairs: list[LabelledPair]) -> str:
    path.write_bytes("".join(p.model_dump_json() + "\n" for p in pairs).encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_split_rejects_stale_files(tmp_path: Path) -> None:
    pairs = _pairs("t", 2)
    digest = _write_split(tmp_path / "test.jsonl", pairs)
    rows = [SplitRow("t0", Split.TEST, "a"), SplitRow("t1", Split.TEST, "b")]
    assert load_split(tmp_path, Split.TEST, rows, digest) == pairs
    with pytest.raises(ValueError, match="build_dataset"):
        load_split(tmp_path, Split.TEST, rows[:1], digest)


def test_load_split_rejects_a_flipped_label(tmp_path: Path) -> None:
    pairs = _pairs("t", 2)
    digest = _write_split(tmp_path / "test.jsonl", pairs)
    rows = [SplitRow("t0", Split.TEST, "a"), SplitRow("t1", Split.TEST, "b")]
    _write_split(
        tmp_path / "test.jsonl", [pairs[0].model_copy(update={"is_match": False}), pairs[1]]
    )
    with pytest.raises(ValueError, match="content"):
        load_split(tmp_path, Split.TEST, rows, digest)


def test_extra_checks_use_the_validation_threshold() -> None:
    matcher = FuzzyMatcher(transliterate=False)
    benchmark = _benchmark(_pairs("t"))
    result, scores, *_ = evaluate_matcher(matcher, benchmark, seed=1, n_resamples=20)
    labels = np.array([p.is_match for p in benchmark.test])
    assert (
        result.test_f1_no_overlap == compute_metrics(labels[10:], scores[10:], result.threshold).f1
    )
    cross = np.array(matcher.score_pairs([(p.left, p.right) for p in benchmark.cross_script]))
    assert result.cross_script_recall == np.mean(cross >= result.threshold)
    assert result.cross_script_recall_ci.low <= result.cross_script_recall


def test_seed_summary_reports_mean_and_standard_deviation(tmp_path: Path) -> None:
    record = _run(tmp_path)
    base = record.results[0]
    seeds = [
        base.model_copy(
            update={"matcher": f"tuned_seed{i}", "test": base.test.model_copy(update={"f1": f1})}
        )
        for i, f1 in enumerate((0.90, 0.92, 0.94), 1)
    ]
    text = render_seed_summary(record.model_copy(update={"results": [base, *seeds]}))
    assert "| tuned | 3 | 0.920 ± 0.020 |" in text
    assert "fuzzy_raw" not in text
    assert render_seed_summary(record) == ""


def test_matchers_can_be_built_one_at_a_time(tmp_path: Path) -> None:
    built: list[str] = []

    def matchers() -> Iterator[FuzzyMatcher]:
        for flag in (False, True):
            built.append(str(flag))
            yield FuzzyMatcher(transliterate=flag)

    record = run_matchers(
        matchers(),
        _benchmark(_pairs("t")),
        config={},
        seed=1,
        n_resamples=20,
        dataset_sha256="d",
        split_sha256="s",
        repo=tmp_path,
        baseline="fuzzy_raw",
    )
    assert [r.matcher for r in record.results] == ["fuzzy_raw", "fuzzy_translit"]
    assert built == ["False", "True"]


def test_difference_counts_pairs_only_one_matcher_gets_right() -> None:
    labels = np.array([True, True, False, False])
    baseline = np.array([0.9, 0.1, 0.1, 0.9])  # right, wrong, right, wrong
    candidate = np.array([0.9, 0.9, 0.9, 0.1])  # right, right, wrong, right
    assert only_one_right(labels, baseline, 0.5, candidate, 0.5) == (1, 2)


class Scripted:
    """Right about every pair except those whose left name is listed."""

    def __init__(self, name: str, wrong: set[str]) -> None:
        self.name = name
        self._wrong = wrong

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        return [
            float(right.names[0].endswith("Ltd") != (left.names[0] in self._wrong))
            for left, right in pairs
        ]


def test_comparison_has_the_right_direction_everywhere(tmp_path: Path) -> None:
    test = [p.model_copy(update={"left": _record(f"Test {i}")}) for i, p in enumerate(_pairs("t"))]
    # The baseline misses four matches, all among the pairs that overlap with train (i < 10).
    baseline = Scripted("baseline", {"Test 0", "Test 2", "Test 4", "Test 6"})
    candidate = Scripted("candidate", {"Test 11"})  # one false positive, no overlap
    record = run_matchers(
        [baseline, candidate],
        _benchmark(test),
        config={},
        seed=1,
        n_resamples=200,
        dataset_sha256="d",
        split_sha256="s",
        repo=tmp_path,
        baseline="baseline",
    )
    expected = 40 / 41 - 32 / 36
    [difference] = record.differences
    assert difference.f1_difference == pytest.approx(expected)
    assert difference.ci.low < expected < difference.ci.high
    assert (difference.only_baseline_right, difference.only_candidate_right) == (1, 4)
    assert record.results[0].test_f1_no_overlap == 1.0
    assert record.results[1].test_f1_no_overlap == pytest.approx(30 / 31)
    [row] = [x for x in render_table(record).splitlines() if x.startswith("| candidate minus")]
    assert row.startswith(f"| candidate minus baseline | {expected:+.4f} (")
    assert row.endswith("| 4 | 1 |")


def test_a_model_returning_nan_is_an_error() -> None:
    class Broken:
        def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
            return np.full((len(texts), 4), np.nan, dtype=np.float32)

    matcher = EmbeddingMatcher("broken", Broken())
    with pytest.raises(ValueError, match="finite"):
        evaluate_matcher(matcher, _benchmark(_pairs("t")), seed=1, n_resamples=20)


def test_run_config_includes_model_settings_only_when_used(tmp_path: Path) -> None:
    (tmp_path / "embedding.yaml").write_text("chosen: labse\n", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("matchers: [fuzzy_raw]\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("matchers: [embedding_ready]\n", encoding="utf-8")
    assert load_run_config(tmp_path, "a.yaml") == {"matchers": ["fuzzy_raw"]}
    before = load_run_config(tmp_path, "b.yaml")
    assert before["embedding"] == {"chosen": "labse"}
    (tmp_path / "embedding.yaml").write_text("chosen: other\n", encoding="utf-8")
    assert load_run_config(tmp_path, "b.yaml") != before


def test_weights_are_recorded(tmp_path: Path) -> None:
    class Tuned(Scripted):
        weights_sha256 = "abc"

    record = run_matchers(
        [Scripted("plain", set()), Tuned("tuned", set())],
        _benchmark(_pairs("t")),
        config={},
        seed=1,
        n_resamples=20,
        dataset_sha256="d",
        split_sha256="s",
        repo=tmp_path,
        baseline="plain",
    )
    assert [r.weights_sha256 for r in record.results] == [None, "abc"]


class Fixed:
    """Gives each pair the score listed for its left name."""

    def __init__(self, name: str, scores: dict[str, float]) -> None:
        self.name = name
        self._scores = scores

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        return [self._scores[left.names[0]] for left, _ in pairs]


def test_equal_fpr_uses_the_baselines_validation_rate(tmp_path: Path) -> None:
    # Even i are matches. The baseline lets 2 of 20 non-matches through at its F1-best threshold.
    baseline = {f"Company {i}": 0.9 if i % 2 == 0 or i in (1, 3) else 0.1 for i in range(40)}
    # The candidate ranks 5 non-matches above its weakest match, so it must give up recall.
    candidate = {f"Company {i}": 0.9 if i % 2 == 0 else 0.1 for i in range(40)}
    candidate |= {f"Company {i}": 0.5 + i / 100 for i in (1, 3, 5, 7, 9)}
    candidate["Company 0"] = 0.4
    record = run_matchers(
        [Fixed("candidate", candidate), Fixed("baseline", baseline)],
        _benchmark(_pairs("t")),
        config={},
        seed=1,
        n_resamples=50,
        dataset_sha256="d",
        split_sha256="s",
        repo=tmp_path,
        baseline="baseline",
    )
    result = {r.matcher: r for r in record.equal_fpr}["candidate"]
    assert result.max_fpr == pytest.approx(0.1)
    assert result.threshold == pytest.approx(0.57)
    assert result.test.fp == 2
    assert result.test.recall == pytest.approx(19 / 20)
    assert result.recall_difference == pytest.approx(-1 / 20)
    assert result.fpr_difference == 0.0
    assert [r.matcher for r in record.equal_fpr] == ["candidate"]
    text = render_table(record)
    assert "same false-positive rate" in text
    assert "| candidate | 0.570 | 0.100 | 0.950 | -0.0500 (" in text


def test_scores_are_saved_without_names(tmp_path: Path) -> None:
    record = run_matchers(
        [FuzzyMatcher(transliterate=False), FuzzyMatcher(transliterate=True)],
        _benchmark(_pairs("t")),
        config={},
        seed=1,
        n_resamples=20,
        dataset_sha256="d",
        split_sha256="s",
        repo=tmp_path,
        baseline="fuzzy_raw",
        runs_dir=tmp_path / "runs",
    )
    path = tmp_path / "runs" / record.run_id / "scores.csv"
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert list(rows[0]) == ["pair_id", "matcher", "score"]
    assert len(rows) == 2 * (40 + 40 + 20)
    assert {r["pair_id"][0] for r in rows} == {"v", "t", "x"}
    assert "Company" not in path.read_text(encoding="utf-8")
    first = next(r for r in rows if r["pair_id"] == "t0" and r["matcher"] == "fuzzy_raw")
    [expected] = FuzzyMatcher(transliterate=False).score_pairs(
        [(p.left, p.right) for p in _pairs("t", 1)]
    )
    assert float(first["score"]) == expected


def test_zero_cross_script_recall_is_explained(tmp_path: Path) -> None:
    record = _run(tmp_path)
    zero = record.results[0].model_copy(update={"cross_script_recall": 0.0})
    some = record.results[1].model_copy(update={"cross_script_recall": 0.3})
    assert "is an estimate" in render_table(record.model_copy(update={"results": [zero, some]}))
    assert "is an estimate" not in render_table(record.model_copy(update={"results": [some]}))
