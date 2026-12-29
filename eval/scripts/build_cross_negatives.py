"""Build (or verify) constructed non-matches between names in different scripts."""

import csv
import json
import os
from collections.abc import Callable
from typing import Any

import numpy as np
from common import ROOT, load_yaml
from numpy.typing import NDArray
from rapidfuzz import fuzz, process

from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.challenge import only_latin, without_latin
from kyc.evaluation.cross_negatives import (
    Candidate,
    pick_negatives,
    record_key,
    restore_negatives,
)
from kyc.evaluation.harness import read_pairs
from kyc.evaluation.splits import (
    ClusterRow,
    assign_split,
    build_clusters,
    cluster_key,
    freeze_rows,
    read_clusters,
    write_frozen,
)
from kyc.ingestion.opensanctions_pairs import iter_company_pairs
from kyc.matching.embedding import load_encoder, usable_names
from kyc.matching.normalise import core_name, normalise_name

Matrix = NDArray[np.float64]


def best_per_record(
    scores: Callable[[list[str], list[str]], Matrix],
    queries: list[list[str]],
    pool: list[list[str]],
) -> Matrix:
    """Highest similarity over all names, for every query record against every pool record."""
    names = sorted({name for record in pool for name in record})
    place = {name: i for i, name in enumerate(names)}
    owners = np.repeat(np.arange(len(pool)), [len(record) for record in pool])
    columns = np.array([place[name] for record in pool for name in record])
    out = np.zeros((len(queries), len(pool)))
    for i, record in enumerate(queries):
        best = scores(record, names).max(axis=0)[columns]
        np.maximum.at(out[i], owners, best)
    return out


def main() -> None:
    dataset: dict[str, Any] = load_yaml("dataset.yaml")
    models = load_yaml("embedding.yaml")
    os.environ.setdefault("HF_HOME", str(ROOT / models["model_cache"]))
    fractions = {Split(name): value for name, value in dataset["fractions"].items()}
    pairs = list(iter_company_pairs(ROOT / dataset["raw_path"]))
    clusters = build_clusters(pairs)
    pool: dict[CompanyRecord, Candidate] = {}
    for raw in pairs:
        for record, ids in ((raw.pair.left, raw.left_ids), (raw.pair.right, raw.right_ids)):
            cluster = clusters[min(ids)]
            in_test = assign_split(cluster, dataset["seed"], fractions) is Split.TEST
            if in_test and only_latin(record) and record.countries:
                pool.setdefault(record, Candidate(min(ids), cluster_key(cluster), record))
    candidates = sorted(pool.values(), key=lambda c: (c.record_id, c.record.names))

    cross_lock = json.loads((ROOT / dataset["cross_script_lock"]).read_text(encoding="utf-8"))
    cross = read_pairs(ROOT / dataset["cross_script_path"], cross_lock["files"]["cross_script"])
    cross_clusters = read_clusters(ROOT / dataset["cross_script_csv"])
    queries = []
    for pair in cross:
        record = pair.left if without_latin(pair.left) else pair.right
        queries.append(Candidate(pair.pair_id, cross_clusters[pair.pair_id].left, record))
    print(f"{len(queries)} records without Latin letters, {len(candidates)} Latin candidates")

    def romanised(record: CompanyRecord) -> list[str]:
        names = {normalise_name(core_name(n), transliterate=True) for n in record.names}
        return sorted(names - {""}) or ["-"]

    def by_spelling(left: list[str], right: list[str]) -> Matrix:
        return np.asarray(process.cdist(left, right, scorer=fuzz.WRatio), dtype=np.float64) / 100

    [base] = [c for c in models["candidates"] if c["name"] == models["chosen"]]
    vectors: dict[int, Any] = {}

    def by_model(left: list[str], right: list[str]) -> Matrix:
        encoder = load_encoder(base["model"], base["revision"], base["prefix"], 256)
        if id(right) not in vectors:
            vectors[id(right)] = encoder.encode(right)
        return np.asarray(encoder.encode(left) @ vectors[id(right)].T, dtype=np.float64)

    def natural(record: CompanyRecord) -> list[str]:
        return usable_names(record) or ["-"]

    for group, names_of, similarity in (
        ("spelling", romanised, by_spelling),
        ("model", natural, by_model),
    ):
        files = dataset["cross_negatives"][group]
        versions = ROOT / files["versions"]
        chosen: list[LabelledPair]
        if versions.exists():
            # Already frozen: rebuild the same pairs, because picking uses today's name cleaning.
            with versions.open(encoding="utf-8", newline="") as file:
                chosen = restore_negatives(queries, candidates, dict(csv.reader(file)))
        else:
            matrix = best_per_record(
                similarity,
                [names_of(q.record) for q in queries],
                [names_of(c.record) for c in candidates],
            )
            chosen = pick_negatives(queries, candidates, matrix)
        partner = {c.record: c.cluster for c in candidates}
        own = {q.record: q.cluster for q in queries}
        rows = [ClusterRow(p.pair_id, own[p.left], partner[p.right]) for p in chosen]
        state = freeze_rows(sorted(rows), ROOT / files["csv"], ROOT / files["lock"])
        ordered = sorted(chosen, key=lambda p: p.pair_id)
        out = ROOT / files["path"]
        text = "".join(pair.model_dump_json() + "\n" for pair in ordered)
        write_frozen(ROOT / files["lock"], "pairs", out, text)
        with versions.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerows([pair.pair_id, record_key(pair.right)] for pair in ordered)
        print(f"{group}: {len(chosen)} constructed non-matches, {state}")
        for pair in ordered[:4]:
            print(
                "  ",
                pair.left.names[:1],
                pair.left.countries,
                "|",
                pair.right.names[:1],
                pair.right.countries,
            )


if __name__ == "__main__":
    main()
