"""Score the configured matchers on the frozen benchmark."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from kyc.common.models import Split
from kyc.evaluation.challenge import overlaps_train
from kyc.evaluation.harness import Benchmark, load_split, read_pairs, run_matchers
from kyc.evaluation.splits import read_clusters, read_manifest, verify_manifest
from kyc.matching.base import Matcher
from kyc.matching.fuzzy import FuzzyMatcher

ROOT = Path(__file__).resolve().parents[2]
MATCHERS: dict[str, Callable[[], Matcher]] = {
    "fuzzy_raw": lambda: FuzzyMatcher(transliterate=False),
    "fuzzy_translit": lambda: FuzzyMatcher(transliterate=True),
}


def _yaml(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


def load_benchmark(dataset: dict[str, Any]) -> tuple[Benchmark, str]:
    """Load every frozen file, checking each against its lock. Also returns the split checksum."""

    def lock_of(csv_key: str, lock_key: str) -> dict[str, Any]:
        verify_manifest(ROOT / dataset[csv_key], ROOT / dataset[lock_key])
        return dict(json.loads((ROOT / dataset[lock_key]).read_text(encoding="utf-8")))

    lock = lock_of("manifest_csv", "manifest_lock")
    lock_of("clusters_csv", "clusters_lock")
    cross_lock = lock_of("cross_script_csv", "cross_script_lock")
    manifest = read_manifest(ROOT / dataset["manifest_csv"])
    processed = ROOT / dataset["processed_dir"]
    train, validation, test = (
        load_split(processed, split, manifest, lock["files"][split])
        for split in (Split.TRAIN, Split.VALIDATION, Split.TEST)
    )
    clusters = read_clusters(ROOT / dataset["clusters_csv"])
    cross = read_pairs(ROOT / dataset["cross_script_path"], cross_lock["files"]["cross_script"])
    cross_clusters = read_clusters(ROOT / dataset["cross_script_csv"])
    benchmark = Benchmark(
        validation=validation,
        test=test,
        test_clusters=[clusters[pair.pair_id] for pair in test],
        test_overlaps_train=overlaps_train(test, train),
        cross_script=cross,
        cross_script_clusters=[cross_clusters[pair.pair_id] for pair in cross],
    )
    return benchmark, lock["sha256"]


def main() -> None:
    dataset = _yaml("dataset.yaml")
    config = _yaml("matching_baselines.yaml")
    benchmark, split_sha256 = load_benchmark(dataset)
    print(f"{sum(benchmark.test_overlaps_train)} test pairs overlap with train")
    record = run_matchers(
        [MATCHERS[name]() for name in config["matchers"]],
        benchmark,
        config=config,
        seed=config["seed"],
        n_resamples=config["n_resamples"],
        dataset_sha256=dataset["sha256"],
        split_sha256=split_sha256,
        repo=ROOT,
        baseline=config["baseline"],
    )
    out = ROOT / config["runs_dir"] / record.run_id / "run.json"
    out.parent.mkdir(parents=True)
    out.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    for r in record.results:
        print(f"{r.matcher}: test F1 {r.test.f1:.3f}, {r.latency_ms_per_pair:.3f} ms/pair")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
