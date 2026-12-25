"""Score the configured matchers on the frozen benchmark."""

import json
from pathlib import Path

import yaml

from kyc.common.models import Split
from kyc.evaluation.harness import load_split, run_matchers
from kyc.evaluation.splits import read_manifest, verify_manifest
from kyc.matching.fuzzy import FuzzyMatcher

ROOT = Path(__file__).resolve().parents[2]
MATCHERS = {
    "fuzzy_raw": lambda: FuzzyMatcher(transliterate=False),
    "fuzzy_translit": lambda: FuzzyMatcher(transliterate=True),
}


def _yaml(name: str) -> dict[str, object]:
    return yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8"))


def main() -> None:
    dataset = _yaml("dataset.yaml")
    config = _yaml("matching_baselines.yaml")
    csv_path, lock_path = ROOT / dataset["manifest_csv"], ROOT / dataset["manifest_lock"]
    verify_manifest(csv_path, lock_path)
    manifest = read_manifest(csv_path)
    processed = ROOT / dataset["processed_dir"]
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    validation, _ = load_split(
        processed, Split.VALIDATION, manifest, lock["files"][Split.VALIDATION]
    )
    test, clusters = load_split(processed, Split.TEST, manifest, lock["files"][Split.TEST])
    record = run_matchers(
        [MATCHERS[name]() for name in config["matchers"]],
        validation,
        test,
        clusters,
        config=config,
        seed=config["seed"],
        n_resamples=config["n_resamples"],
        dataset_sha256=dataset["sha256"],
        split_sha256=lock["sha256"],
        repo=ROOT,
    )
    out = ROOT / config["runs_dir"] / record.run_id / "run.json"
    out.parent.mkdir(parents=True)
    out.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    for r in record.results:
        print(f"{r.matcher}: test F1 {r.test.f1:.3f}, {r.latency_ms_per_pair:.3f} ms/pair")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
