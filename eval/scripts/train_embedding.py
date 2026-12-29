"""Fine-tune the chosen embedding model, keeping each seed's best epoch on validation."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from kyc.common.models import Split
from kyc.evaluation.harness import describe_commit, load_split
from kyc.evaluation.selection import validate
from kyc.evaluation.splits import read_manifest, verify_manifest
from kyc.matching.embedding import EmbeddingMatcher, load_encoder
from kyc.matching.training import (
    TrainingConfig,
    TrainingSummary,
    build_examples,
    fine_tune,
    release_gpu_memory,
    training_settings,
)

ROOT = Path(__file__).resolve().parents[2]


def _yaml(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="train one seed instead of all")
    parser.add_argument("--variant", help="settings from eval/configs/embedding_<variant>.yaml")
    parser.add_argument("--trial", type=int, help="use only this many pairs, in a trial folder")
    args = parser.parse_args()

    dataset, config = _yaml("dataset.yaml"), _yaml("embedding.yaml")
    if args.variant:
        config["training"] |= _yaml(f"embedding_{args.variant}.yaml")["training"]
    os.environ.setdefault("HF_HOME", str(ROOT / config["model_cache"]))
    csv_path, lock_path = ROOT / dataset["manifest_csv"], ROOT / dataset["manifest_lock"]
    verify_manifest(csv_path, lock_path)
    files = json.loads(lock_path.read_text(encoding="utf-8"))["files"]
    manifest = read_manifest(csv_path)
    train, validation = (
        load_split(ROOT / dataset["processed_dir"], split, manifest, files[split])
        for split in (Split.TRAIN, Split.VALIDATION)
    )
    output = ROOT / config["training"]["output_dir"]
    if args.trial:
        train, validation = train[: args.trial], validation[: args.trial]
        output = output.with_name("trial")
    [base] = [c for c in config["candidates"] if c["name"] == config["chosen"]]
    settings = TrainingConfig.model_validate(config["training"])

    commit = describe_commit(ROOT)  # the code already loaded, whatever is edited meanwhile
    for seed in [args.seed] if args.seed else config["training"]["seeds"]:
        started = time.perf_counter()
        work = output / f"work_{seed}"
        if work.exists():
            shutil.rmtree(work)  # left by a run that was interrupted
        examples = build_examples(train, seed, core=settings.core_names)
        checkpoints = fine_tune(
            base["model"], base["revision"], base["prefix"], examples, settings, seed, work
        )
        release_gpu_memory()
        print(f"seed {seed}: trained in {time.perf_counter() - started:.0f} s", flush=True)
        scores = []
        for path in checkpoints:
            encoder = load_encoder(str(path), None, base["prefix"], config["encode_batch_size"])
            matcher = EmbeddingMatcher(path.name, encoder, core=settings.core_names)
            result = validate(matcher, validation)
            scores.append(result.metrics.f1)
            print(f"seed {seed} {path.name}: validation F1 {result.metrics.f1:.4f}", flush=True)
        final = output / f"seed_{seed}"
        if final.exists():
            shutil.rmtree(final)
        checkpoints[scores.index(max(scores))].replace(final)
        shutil.rmtree(work)
        summary = TrainingSummary.describe(
            final,
            seed=seed,
            examples=len(examples),
            f1=scores,
            settings=training_settings(config),
            commit=commit,
        )
        (final / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        print(f"seed {seed}: done in {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
