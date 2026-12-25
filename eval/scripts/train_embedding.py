"""Fine-tune the chosen embedding model, keeping each seed's best epoch on validation."""

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from kyc.common.models import Split
from kyc.evaluation.harness import load_split
from kyc.evaluation.selection import validate
from kyc.evaluation.splits import read_manifest, verify_manifest
from kyc.matching.embedding import EmbeddingMatcher, load_encoder
from kyc.matching.training import TrainingConfig, build_examples, fine_tune

ROOT = Path(__file__).resolve().parents[2]


def _yaml(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="train one seed instead of all")
    parser.add_argument("--trial", type=int, help="use only this many pairs, in a trial folder")
    args = parser.parse_args()

    dataset, config = _yaml("dataset.yaml"), _yaml("embedding.yaml")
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

    for seed in [args.seed] if args.seed else config["training"]["seeds"]:
        started = time.perf_counter()
        work = output / f"work_{seed}"
        examples = build_examples(train, seed)
        checkpoints = fine_tune(
            base["model"], base["revision"], base["prefix"], examples, settings, seed, work
        )
        # Otherwise the finished trainer keeps its memory and scoring spills out of the GPU.
        gc.collect()
        torch.cuda.empty_cache()
        print(f"seed {seed}: trained in {time.perf_counter() - started:.0f} s", flush=True)
        scores = []
        for path in checkpoints:
            encoder = load_encoder(str(path), None, base["prefix"], config["encode_batch_size"])
            result = validate(EmbeddingMatcher(path.name, encoder), validation)
            scores.append(result.metrics.f1)
            print(f"seed {seed} {path.name}: validation F1 {result.metrics.f1:.4f}", flush=True)
        best = scores.index(max(scores))
        final = output / f"seed_{seed}"
        if final.exists():
            shutil.rmtree(final)
        checkpoints[best].replace(final)
        shutil.rmtree(work)
        summary = {"seed": seed, "examples": len(examples), "best_epoch": best + 1, "f1": scores}
        (final / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"seed {seed}: done in {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
