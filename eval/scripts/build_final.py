"""Freeze (or verify) the fresh test set. It builds the file and never scores it."""

from typing import Any

from common import ROOT, load_yaml

from kyc.common.models import LabelledPair, Split
from kyc.evaluation.final_set import select_final
from kyc.evaluation.splits import (
    build_clusters,
    cluster_row,
    freeze_files,
    freeze_rows,
    read_clusters,
    read_manifest,
)
from kyc.ingestion.opensanctions_pairs import download_snapshot, iter_company_pairs


def main() -> None:
    config: dict[str, Any] = load_yaml("dataset.yaml")
    path = download_snapshot(config["url"], config["sha256"], ROOT / config["raw_path"])
    pairs = list(iter_company_pairs(path))
    clusters = build_clusters(pairs)
    used = {row.pair_id for row in read_manifest(ROOT / config["manifest_csv"])}
    used |= set(read_clusters(ROOT / config["cross_script_csv"]))
    retired = read_manifest(ROOT / config["retired_manifest_csv"])
    used |= {row.pair_id for row in retired if row.split is Split.TEST}
    known: list[LabelledPair] = [raw.pair for raw in pairs if raw.pair.pair_id in used]
    chosen = select_final(
        pairs,
        clusters,
        config["seed"],
        {Split(name): value for name, value in config["fractions"].items()},
        exclude=used,
        known=known,
    )
    state = freeze_rows(
        [cluster_row(raw, clusters) for raw in chosen],
        ROOT / config["final_csv"],
        ROOT / config["final_lock"],
    )
    out = ROOT / config["final_path"]
    out.write_text(
        "".join(raw.pair.model_dump_json() + "\n" for raw in chosen), encoding="utf-8", newline="\n"
    )
    freeze_files(ROOT / config["final_lock"], {"final": out})
    matches = sum(raw.pair.is_match for raw in chosen)
    print(f"fresh test set {state}: {len(chosen)} pairs, {matches} matches")


if __name__ == "__main__":
    main()
