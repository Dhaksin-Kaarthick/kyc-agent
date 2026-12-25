"""Download and read the OpenSanctions pairwise judgement file."""

import gzip
import hashlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import orjson

from kyc.common.models import CompanyRecord, LabelledPair

COMPANY_SCHEMAS = frozenset({"Company", "Organization", "LegalEntity"})
_JUDGEMENTS = {"positive": True, "negative": False}
_CHUNK = 1 << 20


class RawPair(NamedTuple):
    """A labelled pair plus source ids, which are for clustering only."""

    pair: LabelledPair
    left_ids: frozenset[str]
    right_ids: frozenset[str]


def _sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_snapshot(url: str, sha256: str, dest: Path) -> Path:
    """Fetch ``url`` to ``dest`` unless a verified copy exists. Raises on checksum mismatch."""
    if dest.exists():
        if _sha256_of(dest) != sha256:
            raise ValueError(f"checksum mismatch for existing file {dest}; delete it and retry")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_bytes(_CHUNK):
                    digest.update(chunk)
                    handle.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"checksum mismatch for download of {url}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def _values(properties: Mapping[str, list[str]], *keys: str) -> tuple[str, ...]:
    found = (value.strip() for key in keys for value in properties.get(key, []))
    return tuple(dict.fromkeys(value for value in found if value))


def _record(entity: Mapping[str, Any]) -> CompanyRecord:
    properties = entity.get("properties", {})
    return CompanyRecord(
        names=_values(properties, "name", "alias", "previousName"),
        countries=_values(properties, "country", "jurisdiction"),
        registration_numbers=_values(properties, "registrationNumber", "innCode", "taxNumber"),
    )


def _ids(entity: Mapping[str, Any]) -> frozenset[str]:
    return frozenset({entity["id"], *entity.get("referents", [])})


def iter_company_pairs(path: Path) -> Iterator[RawPair]:
    """Yield pairs where both sides are company-like, reading one line at a time."""
    with gzip.open(path, "rb") as handle:
        for line in handle:
            raw = line.rstrip(b"\r\n")
            row = orjson.loads(raw)
            left, right = row["left"], row["right"]
            if left["schema"] not in COMPANY_SCHEMAS or right["schema"] not in COMPANY_SCHEMAS:
                continue
            judgement = row["judgement"]
            if judgement not in _JUDGEMENTS:
                raise ValueError(f"unknown judgement: {judgement!r}")
            pair = LabelledPair(
                pair_id=hashlib.sha256(raw).hexdigest(),
                left=_record(left),
                right=_record(right),
                is_match=_JUDGEMENTS[judgement],
            )
            yield RawPair(pair, _ids(left), _ids(right))
