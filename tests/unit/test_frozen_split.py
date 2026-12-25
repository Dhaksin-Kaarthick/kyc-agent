from pathlib import Path

import pytest

from kyc.evaluation.splits import read_clusters, read_manifest, verify_manifest

SPLITS = Path(__file__).resolve().parents[2] / "eval" / "splits"


@pytest.mark.parametrize("name", ["pairs_v1", "pairs_v2", "pairs_v2.clusters", "cross_script_v1"])
def test_committed_manifest_matches_lock(name: str) -> None:
    verify_manifest(SPLITS / f"{name}.csv", SPLITS / f"{name}.lock.json")


def test_cluster_file_covers_every_frozen_pair() -> None:
    clusters = read_clusters(SPLITS / "pairs_v2.clusters.csv")
    rows = read_manifest(SPLITS / "pairs_v2.csv")
    assert set(clusters) == {row.pair_id for row in rows}
    assert all(clusters[row.pair_id].left == row.cluster for row in rows)


def test_cross_script_set_is_disjoint_from_pairs_v2() -> None:
    extra = set(read_clusters(SPLITS / "cross_script_v1.csv"))
    assert extra
    assert extra.isdisjoint(row.pair_id for row in read_manifest(SPLITS / "pairs_v2.csv"))
