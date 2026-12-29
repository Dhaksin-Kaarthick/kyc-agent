"""Score the configured matchers on the frozen benchmark."""

import argparse
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import yaml

from kyc.common.models import Split
from kyc.evaluation.challenge import overlaps_train
from kyc.evaluation.harness import (
    Benchmark,
    load_run_config,
    load_split,
    read_pairs,
    run_matchers,
)
from kyc.evaluation.splits import read_clusters, read_manifest, verify_manifest
from kyc.matching.base import Matcher
from kyc.matching.embedding import EmbeddingMatcher, load_encoder
from kyc.matching.fuzzy import FuzzyMatcher
from kyc.matching.training import read_summary, training_settings

ROOT = Path(__file__).resolve().parents[2]


def _yaml(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


_FUZZY = {
    "fuzzy_raw": FuzzyMatcher(transliterate=False),
    "fuzzy_translit": FuzzyMatcher(transliterate=True),
    "fuzzy_core": FuzzyMatcher(transliterate=True, strip_legal=True),
    "fuzzy_core_set": FuzzyMatcher(transliterate=True, scorer="token_set", strip_legal=True),
    "fuzzy_core_wratio": FuzzyMatcher(transliterate=True, scorer="wratio", strip_legal=True),
}


def _embedding_config(name: str) -> dict[str, Any]:
    config = _yaml("embedding.yaml")
    if name.startswith("embedding_core_seed"):
        config["training"] |= _yaml("embedding_core.yaml")["training"]
    return config


def tuned_model(name: str) -> tuple[Path, str]:
    """Folder and checksum of a fine-tuned model, checked against its own record."""
    training = _embedding_config(name)["training"]
    path = ROOT / training["output_dir"] / f"seed_{name.rpartition('_seed')[2]}"
    return path, read_summary(path, training_settings(_embedding_config(name))).weights_sha256


def build_matcher(name: str) -> Matcher:
    """Build one matcher by its name in the config."""
    if name.startswith("fuzzy_"):
        return _FUZZY[name]
    config = _embedding_config(name)
    core = name.startswith("embedding_core_seed")
    os.environ.setdefault("HF_HOME", str(ROOT / config["model_cache"]))
    [base] = [c for c in config["candidates"] if c["name"] == config["chosen"]]
    model, revision, weights = base["model"], base["revision"], None
    if core or name.startswith("embedding_tuned_seed"):
        path, weights = tuned_model(name)
        model, revision = str(path), None
    elif name != "embedding_ready":
        raise SystemExit(f"unknown matcher: {name}")
    encoder = load_encoder(model, revision, base["prefix"], config["encode_batch_size"])
    return EmbeddingMatcher(name, encoder, weights, core=core)


def build_matchers(names: Sequence[str]) -> Iterator[Matcher]:
    """Build matchers one at a time, so only one model is in memory."""
    for name in names:
        print(f"scoring {name}", flush=True)
        yield build_matcher(name)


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="matching_baselines.yaml")
    dataset = _yaml("dataset.yaml")
    config: dict[str, Any] = load_run_config(ROOT / "eval/configs", parser.parse_args().config)
    benchmark, split_sha256 = load_benchmark(dataset)
    print(f"{sum(benchmark.test_overlaps_train)} test pairs overlap with train")
    record = run_matchers(
        build_matchers(config["matchers"]),
        benchmark,
        config=config,
        seed=config["seed"],
        n_resamples=config["n_resamples"],
        dataset_sha256=dataset["sha256"],
        split_sha256=split_sha256,
        repo=ROOT,
        baseline=config["baseline"],
        runs_dir=ROOT / config["runs_dir"],
    )
    out = ROOT / config["runs_dir"] / record.run_id / "run.json"
    out.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    for r in record.results:
        print(f"{r.matcher}: test F1 {r.test.f1:.3f}, {r.latency_ms_per_pair:.3f} ms/pair")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
