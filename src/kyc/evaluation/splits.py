"""Leakage-safe, deterministic splitting of labelled pairs, frozen by checksum."""

import csv
import hashlib
import io
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from kyc.common.models import CompanyRecord, Split
from kyc.evaluation.metrics import ClusterPair
from kyc.ingestion.opensanctions_pairs import RawPair
from kyc.matching.normalise import normalise_name


class SplitRow(NamedTuple):
    """One frozen benchmark row. ``cluster`` is a hash, so no source id is published."""

    pair_id: str
    split: Split
    cluster: str


class ClusterRow(NamedTuple):
    """Both sides' hashed clusters for one pair."""

    pair_id: str
    left: str
    right: str


class Selection(NamedTuple):
    """Sampled rows, and how many pairs were left out and why."""

    rows: list[SplitRow]
    dropped: dict[Split, int]
    nameless: dict[tuple[Split, bool], int]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cluster_key(label: str) -> str:
    """Publishable form of a cluster label."""
    return _hash(label)


def build_clusters(pairs: Iterable[RawPair]) -> dict[str, str]:
    """Map every source id to its cluster, labelled by the smallest id in it."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(nodes: Iterable[str]) -> None:
        iterator = iter(nodes)
        root = find(next(iterator))
        for node in iterator:
            other = find(node)
            if other != root:
                # The smaller id stays root, so labels do not depend on input order.
                root, other = sorted((root, other))
                parent[other] = root

    for raw in pairs:
        union(raw.left_ids)
        union(raw.right_ids)
        if raw.pair.is_match:
            union((*raw.left_ids, *raw.right_ids))
    return {node: find(node) for node in parent}


def cluster_row(raw: RawPair, clusters: Mapping[str, str]) -> ClusterRow:
    """The publishable clusters of both sides of a pair."""
    left, right = (cluster_key(clusters[min(ids)]) for ids in (raw.left_ids, raw.right_ids))
    return ClusterRow(raw.pair.pair_id, left, right)


def assign_split(cluster: str, seed: int, fractions: Mapping[Split, float]) -> Split:
    """Place a cluster by hashing it, so the result never depends on file order."""
    digest = hashlib.sha256(f"{seed}:{cluster}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / 2**64
    cumulative = 0.0
    for split in Split:
        cumulative += fractions[split]
        if point < cumulative:
            return split
    return Split.TEST


def _has_name(record: CompanyRecord) -> bool:
    return any(normalise_name(name, transliterate=False) for name in record.names)


def select_with_drops(
    pairs: Iterable[RawPair],
    clusters: Mapping[str, str],
    seed: int,
    fractions: Mapping[Split, float],
    caps: Mapping[Split, int],
) -> Selection:
    """Sample equal matches and non-matches per split, ``cap // 2`` of each at most.

    Pairs where a side has no usable name are excluded (D-021); they still shape clusters.
    Pairs whose sides fall in different splits are dropped. That removes far more
    non-matches than matches, which is why each label is sampled separately (D-020).
    """
    candidates: dict[tuple[Split, bool], dict[str, str]] = {
        (split, label): {} for split in Split for label in (True, False)
    }
    dropped = dict.fromkeys(Split, 0)
    nameless = {key: 0 for key in candidates}
    for raw in pairs:
        left = clusters[min(raw.left_ids)]
        right = clusters[min(raw.right_ids)]
        split = assign_split(left, seed, fractions)
        if not (_has_name(raw.pair.left) and _has_name(raw.pair.right)):
            nameless[split, raw.pair.is_match] += 1
            continue
        if assign_split(right, seed, fractions) != split:
            dropped[split] += 1
            continue
        candidates[split, raw.pair.is_match][raw.pair.pair_id] = cluster_key(left)
    rows: list[SplitRow] = []
    for split in Split:
        groups = [candidates[split, label] for label in (True, False)]
        quota = min(caps[split] // 2, *(len(group) for group in groups))
        picked: dict[str, str] = {}
        for group in groups:
            for pair_id in sorted(group, key=lambda i: _hash(f"{seed}:{i}"))[:quota]:
                picked[pair_id] = group[pair_id]
        rows.extend(SplitRow(pair_id, split, key) for pair_id, key in sorted(picked.items()))
    return Selection(rows, dropped, nameless)


def select_rows(
    pairs: Iterable[RawPair],
    clusters: Mapping[str, str],
    seed: int,
    fractions: Mapping[Split, float],
    caps: Mapping[Split, int],
) -> list[SplitRow]:
    """The sampled rows only. See :func:`select_with_drops`."""
    return select_with_drops(pairs, clusters, seed, fractions, caps).rows


def write_manifest(rows: Sequence[SplitRow], csv_path: Path, lock_path: Path) -> None:
    """Freeze ``rows``: write the manifest and the checksum that guards it."""
    _write_locked(_csv_bytes(SplitRow._fields, rows), len(rows), csv_path, lock_path)


def _csv_bytes(fields: Sequence[str], rows: Iterable[Sequence[str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    return buffer.getvalue().encode()


def _write_locked(content: bytes, count: int, csv_path: Path, lock_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(content)
    lock = {"sha256": hashlib.sha256(content).hexdigest(), "rows": count}
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_manifest(csv_path: Path) -> list[SplitRow]:
    """Load the frozen rows."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        return [
            SplitRow(row["pair_id"], Split(row["split"]), row["cluster"])
            for row in csv.DictReader(handle)
        ]


def verify_manifest(csv_path: Path, lock_path: Path) -> None:
    """Raise ``ValueError`` if the manifest no longer matches its recorded checksum."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != lock["sha256"]:
        raise ValueError(f"frozen split {csv_path.name} has changed; create a new version instead")


def freeze_files(lock_path: Path, files: Mapping[str, Path]) -> None:
    """Record each split file's checksum on first build; raise if a later build differs.

    The manifest fixes which pairs are in a split. This also fixes their names and labels,
    without committing any dataset content.
    """
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    found = {
        str(name): hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()
    }
    if "files" not in lock:
        lock["files"] = found
        lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
    elif lock["files"] != found:
        raise ValueError("split file content differs from the frozen checksums")


def write_frozen(lock_path: Path, name: str, path: Path, text: str) -> None:
    """Write a file only if it matches its frozen checksum, so a good copy is never overwritten."""
    draft = path.with_name(path.name + ".new")
    draft.write_text(text, encoding="utf-8", newline="\n")
    try:
        freeze_files(lock_path, {name: draft})
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def freeze_rows(rows: Sequence[ClusterRow], csv_path: Path, lock_path: Path) -> str:
    """Write rows on first build; afterwards require an identical result."""
    content = _csv_bytes(ClusterRow._fields, rows)
    if not csv_path.exists():
        _write_locked(content, len(rows), csv_path, lock_path)
        return "written"
    verify_manifest(csv_path, lock_path)
    if csv_path.read_bytes() != content:
        raise ValueError(f"regenerated rows differ from the frozen file {csv_path.name}")
    return "verified"


def read_clusters(csv_path: Path) -> dict[str, ClusterPair]:
    """Both clusters of every pair, by pair id."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        return {
            row["pair_id"]: ClusterPair(row["left"], row["right"]) for row in csv.DictReader(handle)
        }
