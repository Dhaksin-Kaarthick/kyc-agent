"""Compare all matching methods on validation or, once, on the fresh test set (D-032)."""

import argparse
import csv
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from common import ROOT, load_yaml
from numpy.typing import NDArray
from run_matching import build_matcher, tuned_model

from kyc.common.models import LabelledPair, Split
from kyc.evaluation.challenge import overlaps_train
from kyc.evaluation.comparison import compare_methods, render_comparison, subgroup
from kyc.evaluation.harness import describe_commit, load_split, read_pairs
from kyc.evaluation.metrics import FloatArray, bootstrap_weights
from kyc.evaluation.seal import code_state, open_seal
from kyc.evaluation.splits import read_clusters, read_manifest, verify_manifest
from kyc.matching.base import Matcher, RecordPair
from kyc.matching.combined import CombinedMatcher, signals

FINAL = "final"
SEAL = ROOT / "eval/splits/final_v1.opened.json"
# A change to any of these after the fresh test set was opened makes it unusable.
SEALED = ("src", "eval/scripts", "eval/configs", "uv.lock")


class Remember:
    """Scores each list of pairs once, however many combinations use the matcher."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.seconds: dict[int, float] = {}
        self._scores: dict[int, list[float]] = {}

    def warm(self, lists: Sequence[Sequence[RecordPair]]) -> None:
        """Load the model, score every list and let the model go."""
        matcher: Matcher = build_matcher(self.name)
        for pairs in lists:
            started = time.perf_counter()
            self._scores[id(pairs)] = matcher.score_pairs(pairs)
            self.seconds[id(pairs)] = time.perf_counter() - started

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        return self._scores[id(pairs)]


def load_pairs(name: str, dataset: dict[str, Any]) -> list[LabelledPair]:
    """One frozen split, or the fresh test set, checked against its lock."""
    if name == FINAL:
        verify_manifest(ROOT / dataset["final_csv"], ROOT / dataset["final_lock"])
        lock = json.loads((ROOT / dataset["final_lock"]).read_text(encoding="utf-8"))
        return read_pairs(ROOT / dataset["final_path"], lock["files"]["final"])
    manifest, lock_path = ROOT / dataset["manifest_csv"], ROOT / dataset["manifest_lock"]
    verify_manifest(manifest, lock_path)
    files = json.loads(lock_path.read_text(encoding="utf-8"))["files"]
    folder = ROOT / dataset["processed_dir"]
    return load_split(folder, Split(name), read_manifest(manifest), files[name])


def parts_of(
    labelled: Sequence[LabelledPair], train: Sequence[LabelledPair]
) -> dict[str, NDArray[np.bool_]]:
    """Parts of a split on which every method is also reported."""
    found = [signals(pair.left, pair.right) for pair in labelled]
    both = np.array([bool(f["number_agrees"] or f["number_conflicts"]) for f in found])
    return {
        "a number is missing": ~both,
        "numbers on both sides": both,
        "nothing shared with train": ~np.array(overlaps_train(labelled, train)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", FINAL], default="validation")
    split = parser.parse_args().split
    dataset, config = load_yaml("dataset.yaml"), load_yaml("matching_v3.yaml")
    commit = describe_commit(ROOT)
    models = {name: tuned_model(name)[1] for name in config["single"] if "_seed" in name}
    if split == FINAL:
        if not config["final_ready"]:
            raise SystemExit("final_v1 stays closed until every method is ready (D-032)")
        lock = (ROOT / dataset["final_lock"]).read_text(encoding="utf-8")
        state = code_state(ROOT, SEALED) | models | {"final_v1": json.loads(lock)["files"][FINAL]}
        open_seal(SEAL, ready=config["final_ready"], state=state)

    needed = ("train", "calibration", "validation") + ((FINAL,) if split == FINAL else ())
    labelled = {name: load_pairs(name, dataset) for name in needed}
    pairs = {name: [(p.left, p.right) for p in rows] for name, rows in labelled.items()}
    labels = {name: np.array([p.is_match for p in rows]) for name, rows in labelled.items()}

    single = {name: Remember(name) for name in {*config["single"], *config["name_scores"]}}
    for name, matcher in sorted(single.items()):
        matcher.warm([pairs[name] for name in needed[1:]])
        print(f"scored {name}", flush=True)

    scores: dict[str, tuple[FloatArray, FloatArray]] = {}
    weights_used = {}
    for name in config["single"]:
        scores[name] = tuple(  # type: ignore[assignment]
            np.array(single[name].score_pairs(pairs[part])) for part in ("validation", split)
        )
    for name, (extra, used) in config["combined"].items():
        parts = [single[n] for n in (*config["name_scores"], *([extra] if extra else []))]
        combined = CombinedMatcher(name, parts, used)
        combined.fit(pairs["calibration"], labels["calibration"], config["l2"])
        assert combined.model is not None
        weights_used[name] = {
            "intercept": combined.model.intercept,
            **dict(zip(combined.feature_names, combined.model.weights, strict=True)),
        }
        scores[name] = tuple(  # type: ignore[assignment]
            np.array(combined.score_pairs(pairs[part])) for part in ("validation", split)
        )

    clusters = read_clusters(ROOT / dataset["final_csv" if split == FINAL else "clusters_csv"])
    resamples = bootstrap_weights(
        [clusters[p.pair_id] for p in labelled[split]], config["seed"], config["n_resamples"]
    )
    result = compare_methods(
        scores,
        labels["validation"],
        labels[split],
        resamples,
        config["reference"],
        config["fpr_limits"],
        [(first, second) for first, second in config["extra_pairs"]],
    )
    milliseconds = {
        name: 1000 * m.seconds[id(pairs[split])] / len(pairs[split]) for name, m in single.items()
    }
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out: Path = ROOT / config["runs_dir"] / run_id
    out.mkdir(parents=True)
    record = {
        "run_id": run_id,
        "git_commit": commit,
        "split": split,
        "config": config,
        "embedding": load_yaml("embedding.yaml"),
        "models": models,
        "weights": weights_used,
        "milliseconds_per_pair": milliseconds,
        "result": result.model_dump(),
    }
    (out / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["pair_id", *scores])
        columns = zip(*(values[1] for values in scores.values()), strict=True)
        for pair, row in zip(labelled[split], columns, strict=True):
            writer.writerow([pair.pair_id, *map(float, row)])
    title = f"Matching methods on {split} (generated by eval/scripts/compare_matchers.py)"
    text = render_comparison(result, title, config["combined"], config["rare_limit"])
    masks = parts_of(labelled[split], labelled["train"])
    own = {name: values[1] for name, values in scores.items()}
    by_part = [dict(subgroup(result, own, labels[split], mask)) for mask in masks.values()]
    sizes = [f"{n} ({mask.sum()} pairs)" for n, mask in masks.items()]
    text += (
        "\nF1 on parts of the split, with the same thresholds and the false-positive rate in "
        f"brackets:\n\n| Matcher | {' | '.join(sizes)} |\n|---|{'---|' * len(masks)}\n"
    )
    for name in scores:
        cells = [f"{m[name].f1:.3f} ({m[name].false_positive_rate or 0.0:.3f})" for m in by_part]
        text += f"| {name} | {' | '.join(cells)} |\n"
    table = ROOT / config["table_dir"] / f"matching_v3_{split}.md"
    table.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print({name: round(value, 3) for name, value in milliseconds.items()})
    print(f"commit {commit}, wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
