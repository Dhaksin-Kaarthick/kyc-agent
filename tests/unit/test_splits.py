import hashlib
import random
from pathlib import Path

import pytest

from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.splits import (
    ClusterRow,
    assign_split,
    build_clusters,
    cluster_key,
    freeze_files,
    freeze_rows,
    read_clusters,
    select_rows,
    select_with_drops,
    verify_manifest,
    write_frozen,
    write_manifest,
)
from kyc.ingestion.opensanctions_pairs import RawPair

FRACTIONS = {Split.TRAIN: 0.5, Split.VALIDATION: 0.15, Split.CALIBRATION: 0.15, Split.TEST: 0.2}
NO_CAPS = {split: 10_000 for split in Split}
SEED = 20261225


def _record(*names: str) -> CompanyRecord:
    return CompanyRecord(names=names, countries=(), registration_numbers=())


def _pair(left: str, right: str, match: bool, referents: tuple[str, ...] = ()) -> RawPair:
    record = _record("Acme")
    pair_id = hashlib.sha256(f"{left}|{right}|{match}".encode()).hexdigest()
    pair = LabelledPair(pair_id=pair_id, left=record, right=record, is_match=match)
    return RawPair(pair, frozenset({left, *referents}), frozenset({right}))


def _many() -> list[RawPair]:
    rng = random.Random(0)
    return [
        _pair(f"e{rng.randrange(400)}", f"e{rng.randrange(400)}", rng.random() < 0.3)
        for _ in range(500)
    ]


def test_positive_pairs_share_a_cluster() -> None:
    clusters = build_clusters([_pair("b", "c", True), _pair("a", "b", True)])
    assert {clusters["a"], clusters["b"], clusters["c"]} == {"a"}


def test_negative_pairs_do_not_merge_clusters() -> None:
    clusters = build_clusters([_pair("a", "b", False)])
    assert clusters["a"] != clusters["b"]


def test_shared_referent_merges_clusters() -> None:
    pairs = [_pair("a", "x", False, referents=("r",)), _pair("b", "y", False, referents=("r",))]
    clusters = build_clusters(pairs)
    assert clusters["a"] == clusters["b"]
    assert clusters["x"] != clusters["y"]


def test_assignment_follows_the_fractions() -> None:
    counts = dict.fromkeys(Split, 0)
    for index in range(20_000):
        counts[assign_split(f"c{index}", SEED, FRACTIONS)] += 1
    for split, fraction in FRACTIONS.items():
        assert counts[split] / 20_000 == pytest.approx(fraction, abs=0.02)


def test_no_cluster_appears_in_two_splits() -> None:
    pairs = _many()
    clusters = build_clusters(pairs)
    rows = select_rows(pairs, clusters, SEED, FRACTIONS, NO_CAPS)
    by_id = {raw.pair.pair_id: raw for raw in pairs}
    seen: dict[str, Split] = {}
    for row in rows:
        raw = by_id[row.pair_id]
        for side in (raw.left_ids, raw.right_ids):
            assert seen.setdefault(clusters[min(side)], row.split) == row.split
        assert row.cluster == cluster_key(clusters[min(raw.left_ids)])
    assert rows


def test_selection_ignores_input_order() -> None:
    pairs = _many()
    shuffled = random.Random(1).sample(pairs, len(pairs))
    caps = {split: 20 for split in Split}
    first = select_rows(pairs, build_clusters(pairs), SEED, FRACTIONS, caps)
    second = select_rows(shuffled, build_clusters(shuffled), SEED, FRACTIONS, caps)
    assert first == second


def test_caps_are_respected() -> None:
    pairs = _many()
    caps = {split: 7 for split in Split}
    rows = select_rows(pairs, build_clusters(pairs), SEED, FRACTIONS, caps)
    for split in Split:
        assert sum(row.split == split for row in rows) <= 7


def test_duplicate_pairs_are_kept_once() -> None:
    pairs = [_pair("a", "b", True)] * 3 + [_pair("c", "d", False)] * 3
    one_split = {split: float(split is Split.TRAIN) for split in Split}
    rows = select_rows(pairs, build_clusters(pairs), SEED, one_split, NO_CAPS)
    assert len(rows) == 2


@pytest.mark.parametrize("cap", [20, 10_000])
def test_each_split_has_equal_matches_and_non_matches(cap: int) -> None:
    pairs = _many()
    caps = {split: cap for split in Split}
    rows = select_rows(pairs, build_clusters(pairs), SEED, FRACTIONS, caps)
    is_match = {raw.pair.pair_id: raw.pair.is_match for raw in pairs}
    for split in Split:
        labels = [is_match[row.pair_id] for row in rows if row.split == split]
        assert labels.count(True) == labels.count(False) <= cap // 2


def test_edited_manifest_is_rejected(tmp_path: Path) -> None:
    pairs = _many()
    rows = select_rows(pairs, build_clusters(pairs), SEED, FRACTIONS, NO_CAPS)
    csv_path, lock_path = tmp_path / "v.csv", tmp_path / "v.lock.json"
    write_manifest(rows, csv_path, lock_path)
    verify_manifest(csv_path, lock_path)
    text = csv_path.read_bytes()
    csv_path.write_bytes(text.replace(b"test", b"tesT", 1))
    with pytest.raises(ValueError, match="frozen"):
        verify_manifest(csv_path, lock_path)


def test_split_file_hashes_are_frozen_once(tmp_path: Path) -> None:
    lock = tmp_path / "v.lock.json"
    write_manifest([], tmp_path / "v.csv", lock)
    data = tmp_path / "test.jsonl"
    data.write_bytes(b"one\n")
    freeze_files(lock, {Split.TEST: data})
    verify_manifest(tmp_path / "v.csv", lock)
    freeze_files(lock, {Split.TEST: data})
    data.write_bytes(b"two\n")
    with pytest.raises(ValueError, match="content"):
        freeze_files(lock, {Split.TEST: data})


@pytest.mark.parametrize("names", [(), ("",), ("---",)])
def test_pairs_with_a_nameless_side_are_excluded_and_counted(names: tuple[str, ...]) -> None:
    named = [_pair("a", "b", True), _pair("c", "d", False)]
    nameless = _pair("e", "f", True)
    nameless = nameless._replace(pair=nameless.pair.model_copy(update={"right": _record(*names)}))
    one_split = {split: float(split is Split.TRAIN) for split in Split}
    pairs = [*named, nameless]
    selection = select_with_drops(pairs, build_clusters(pairs), SEED, one_split, NO_CAPS)
    assert {row.pair_id for row in selection.rows} == {raw.pair.pair_id for raw in named}
    assert selection.nameless[Split.TRAIN, True] == 1
    assert sum(selection.nameless.values()) == 1


def test_frozen_rows_are_written_once_then_verified(tmp_path: Path) -> None:
    csv_path, lock_path = tmp_path / "c.csv", tmp_path / "c.lock.json"
    rows = [ClusterRow("p1", "a", "b"), ClusterRow("p2", "c", "c")]
    assert freeze_rows(rows, csv_path, lock_path) == "written"
    assert freeze_rows(rows, csv_path, lock_path) == "verified"
    assert read_clusters(csv_path) == {"p1": ("a", "b"), "p2": ("c", "c")}
    with pytest.raises(ValueError, match="frozen"):
        freeze_rows(rows[:1], csv_path, lock_path)


def test_a_frozen_file_is_checked_before_it_is_replaced(tmp_path: Path) -> None:
    lock, data = tmp_path / "a.lock.json", tmp_path / "a.jsonl"
    lock.write_text("{}", encoding="utf-8")
    write_frozen(lock, "pairs", data, "one\n")
    write_frozen(lock, "pairs", data, "one\n")
    with pytest.raises(ValueError, match="differs from the frozen"):
        write_frozen(lock, "pairs", data, "two\n")
    assert data.read_bytes() == b"one\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.jsonl", "a.lock.json"]
