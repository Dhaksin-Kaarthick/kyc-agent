"""Download the pinned snapshot and build (or verify) the frozen splits."""

import sys
from collections import Counter
from pathlib import Path

import yaml

from kyc.common.models import Split
from kyc.evaluation.splits import (
    build_clusters,
    freeze_files,
    read_manifest,
    select_with_drops,
    verify_manifest,
    write_manifest,
)
from kyc.ingestion.opensanctions_pairs import download_snapshot, iter_company_pairs

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    config = yaml.safe_load((ROOT / "eval/configs/dataset.yaml").read_text(encoding="utf-8"))
    path = download_snapshot(config["url"], config["sha256"], ROOT / config["raw_path"])
    fractions = {Split(name): value for name, value in config["fractions"].items()}
    caps = {Split(name): value for name, value in config["caps"].items()}

    print("pass 1/3: clustering")
    clusters = build_clusters(iter_company_pairs(path))
    sizes = Counter(clusters.values())
    largest = max(sizes.values()) / len(clusters)
    print(f"  {len(clusters)} ids, {len(sizes)} clusters, largest holds {largest:.2%} of ids")

    print("pass 2/3: splitting and sampling")
    selection = select_with_drops(
        iter_company_pairs(path), clusters, config["seed"], fractions, caps
    )

    csv_path, lock_path = ROOT / config["manifest_csv"], ROOT / config["manifest_lock"]
    if csv_path.exists():
        verify_manifest(csv_path, lock_path)
        if read_manifest(csv_path) != selection.rows:
            print("error: regenerated rows differ from the frozen manifest", file=sys.stderr)
            return 1
        print("manifest verified")
    else:
        write_manifest(selection.rows, csv_path, lock_path)
        print("manifest written")

    print("pass 3/3: writing split files")
    wanted = {row.pair_id: row.split for row in selection.rows}
    out_dir = ROOT / config["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        split: (out_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n")
        for split in Split
    }
    rows: Counter[Split] = Counter()
    matches: Counter[Split] = Counter()
    try:
        for raw in iter_company_pairs(path):
            split = wanted.pop(raw.pair.pair_id, None)
            if split is None:
                continue
            handles[split].write(raw.pair.model_dump_json() + "\n")
            rows[split] += 1
            matches[split] += raw.pair.is_match
    finally:
        for handle in handles.values():
            handle.close()
    freeze_files(lock_path, {split: out_dir / f"{split}.jsonl" for split in Split})

    print(f"\n{'split':<12}{'rows':>7}{'matches':>9}{'crossing':>10}{'nameless (match/non)':>23}")
    for split in Split:
        share = matches[split] / rows[split] if rows[split] else 0.0
        nameless = f"{selection.nameless[split, True]}/{selection.nameless[split, False]}"
        print(
            f"{split:<12}{rows[split]:>7}{share:>9.1%}{selection.dropped[split]:>10}{nameless:>23}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
