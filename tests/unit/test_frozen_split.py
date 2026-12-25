from pathlib import Path

import pytest

from kyc.evaluation.splits import verify_manifest

SPLITS = Path(__file__).resolve().parents[2] / "eval" / "splits"


@pytest.mark.parametrize("version", ["pairs_v1", "pairs_v2"])
def test_committed_manifest_matches_lock(version: str) -> None:
    verify_manifest(SPLITS / f"{version}.csv", SPLITS / f"{version}.lock.json")
