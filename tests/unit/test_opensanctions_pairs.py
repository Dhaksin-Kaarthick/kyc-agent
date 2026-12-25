import gzip
import hashlib
import json
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from kyc.ingestion.opensanctions_pairs import download_snapshot, iter_company_pairs


def _entity(ident: str, schema: str, **properties: list[str]) -> dict[str, Any]:
    return {"id": ident, "schema": schema, "referents": [f"ref-{ident}"], "properties": properties}


def _row(left: dict[str, Any], right: dict[str, Any], judgement: str = "positive") -> str:
    return json.dumps({"left": left, "right": right, "judgement": judgement})


def _write(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "pairs.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("".join(row + "\n" for row in rows))
    return path


def test_person_pairs_are_skipped(tmp_path: Path) -> None:
    person = _row(_entity("p1", "Person"), _entity("p2", "Person"))
    company = _row(_entity("c1", "Company"), _entity("c2", "Company"))
    pairs = list(iter_company_pairs(_write(tmp_path, person, company)))
    assert len(pairs) == 1
    assert pairs[0].left_ids == {"c1", "ref-c1"}


def test_mixed_company_schemas_are_kept(tmp_path: Path) -> None:
    row = _row(_entity("a", "Organization"), _entity("b", "LegalEntity"), "negative")
    [raw] = iter_company_pairs(_write(tmp_path, row))
    assert raw.pair.is_match is False
    assert raw.pair.pair_id == hashlib.sha256(row.encode()).hexdigest()


def test_aliases_and_previous_names_are_collected(tmp_path: Path) -> None:
    left = _entity(
        "a",
        "Company",
        name=["Acme"],
        alias=["Acme Ltd", "Acme"],
        previousName=["Old Acme"],
        country=["ru"],
        jurisdiction=["cy", "ru"],
        registrationNumber=["1"],
        innCode=["2"],
        taxNumber=["1"],
    )
    [raw] = iter_company_pairs(_write(tmp_path, _row(left, _entity("b", "Company"))))
    assert raw.pair.left.names == ("Acme", "Acme Ltd", "Old Acme")
    assert raw.pair.left.countries == ("ru", "cy")
    assert raw.pair.left.registration_numbers == ("1", "2")


def test_missing_properties_give_empty_tuples(tmp_path: Path) -> None:
    bare = {"id": "a", "schema": "Company"}
    [raw] = iter_company_pairs(_write(tmp_path, _row(bare, bare)))
    assert raw.pair.left.names == ()
    assert raw.pair.left.countries == ()
    assert raw.left_ids == {"a"}


def test_unknown_judgement_raises(tmp_path: Path) -> None:
    row = _row(_entity("a", "Company"), _entity("b", "Company"), "unsure")
    with pytest.raises(ValueError, match="unsure"):
        list(iter_company_pairs(_write(tmp_path, row)))


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server(tmp_path: Path) -> Iterator[str]:
    served = tmp_path / "served"
    served.mkdir()
    (served / "f.bin").write_bytes(b"payload")
    handler = partial(_QuietHandler, directory=str(served))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


GOOD = hashlib.sha256(b"payload").hexdigest()


def test_download_is_verified_and_saved(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "out" / "f.bin"
    assert download_snapshot(f"{server}/f.bin", GOOD, dest) == dest
    assert dest.read_bytes() == b"payload"


def test_bad_checksum_leaves_no_file(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "f.bin"
    with pytest.raises(ValueError, match="checksum"):
        download_snapshot(f"{server}/f.bin", "0" * 64, dest)
    assert not dest.exists()
    assert not dest.with_name("f.bin.part").exists()


def test_valid_existing_file_is_not_downloaded_again(tmp_path: Path) -> None:
    dest = tmp_path / "f.bin"
    dest.write_bytes(b"payload")
    # An unreachable URL: any request would raise.
    assert download_snapshot("http://127.0.0.1:1/f.bin", GOOD, dest) == dest


def test_altered_existing_file_is_reported(tmp_path: Path) -> None:
    dest = tmp_path / "f.bin"
    dest.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        download_snapshot("http://127.0.0.1:1/f.bin", GOOD, dest)
