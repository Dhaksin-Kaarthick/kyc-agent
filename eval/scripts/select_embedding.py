"""Compare the ready-made embedding models on validation and record the winner."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from kyc.common.models import Split
from kyc.evaluation.selection import compare_on_validation, pick_best, render_selection
from kyc.evaluation.splits import read_manifest, verify_manifest
from kyc.matching.base import Matcher
from kyc.matching.embedding import EmbeddingMatcher, load_encoder

ROOT = Path(__file__).resolve().parents[2]


def _yaml(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


def main() -> None:
    dataset, config = _yaml("dataset.yaml"), _yaml("embedding.yaml")
    os.environ.setdefault("HF_HOME", str(ROOT / config["model_cache"]))
    csv_path, lock_path = ROOT / dataset["manifest_csv"], ROOT / dataset["manifest_lock"]
    verify_manifest(csv_path, lock_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    def matchers() -> Iterator[Matcher]:
        for c in config["candidates"]:
            print(f"scoring {c['name']}", flush=True)
            encoder = load_encoder(
                c["model"], c["revision"], c["prefix"], config["encode_batch_size"]
            )
            yield EmbeddingMatcher(c["name"], encoder)

    results = compare_on_validation(
        matchers(),
        ROOT / dataset["processed_dir"],
        read_manifest(csv_path),
        lock["files"][Split.VALIDATION],
    )
    out = ROOT / config["selection_table"]
    out.write_text(render_selection(results), encoding="utf-8", newline="\n")
    print(out.read_text(encoding="utf-8"))
    winner = pick_best(results).matcher
    print(f"winner: {winner}")
    if winner != config["chosen"]:
        raise SystemExit(f"embedding.yaml has chosen: {config['chosen']}; set it to {winner}")


if __name__ == "__main__":
    main()
