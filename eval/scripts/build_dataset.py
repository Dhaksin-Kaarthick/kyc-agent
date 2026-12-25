"""Download the pinned snapshot and build (or verify) the frozen splits."""

import sys
from collections import Counter
from pathlib import Path

import yaml

from kyc.common.models import Split
from kyc.evaluation.challenge import select_cross_script
from kyc.evaluation.splits import (
    ClusterRow,
    build_clusters,
    cluster_row,
    freeze_files,
    freeze_rows,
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

    print("reading company pairs")
    pairs = list(iter_company_pairs(path))
    clusters = build_clusters(pairs)
    sizes = Counter(clusters.values())
    largest = max(sizes.values()) / len(clusters)
    print(f"  {len(clusters)} ids, {len(sizes)} clusters, largest holds {largest:.2%} of ids")

    selection = select_with_drops(pairs, clusters, config["seed"], fractions, caps)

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

    wanted = {row.pair_id: row.split for row in selection.rows}
    out_dir = ROOT / config["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        split: (out_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n")
        for split in Split
    }
    rows: Counter[Split] = Counter()
    matches: Counter[Split] = Counter()
    cluster_rows: list[ClusterRow] = []
    try:
        for raw in pairs:
            split = wanted.pop(raw.pair.pair_id, None)
            if split is None:
                continue
            handles[split].write(raw.pair.model_dump_json() + "\n")
            cluster_rows.append(cluster_row(raw, clusters))
            rows[split] += 1
            matches[split] += raw.pair.is_match
    finally:
        for handle in handles.values():
            handle.close()
    state = freeze_rows(
        sorted(cluster_rows), ROOT / config["clusters_csv"], ROOT / config["clusters_lock"]
    )
    print(f"cluster file {state}")
    freeze_files(lock_path, {split: out_dir / f"{split}.jsonl" for split in Split})

    used = {row.pair_id for row in selection.rows}
    cross = select_cross_script(pairs, clusters, config["seed"], fractions, exclude=used)
    cross_path, cross_lock = ROOT / config["cross_script_path"], ROOT / config["cross_script_lock"]
    cross_path.write_text(
        "".join(raw.pair.model_dump_json() + "\n" for raw in cross), encoding="utf-8", newline="\n"
    )
    state = freeze_rows(
        [cluster_row(raw, clusters) for raw in cross], ROOT / config["cross_script_csv"], cross_lock
    )
    freeze_files(cross_lock, {"cross_script": cross_path})
    print(f"cross-script set {state}: {len(cross)} matches")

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
