from pathlib import Path

from kyc.evaluation.splits import verify_manifest

SPLITS = Path(__file__).resolve().parents[2] / "eval" / "splits"


def test_committed_manifest_matches_lock() -> None:
    verify_manifest(SPLITS / "pairs_v1.csv", SPLITS / "pairs_v1.lock.json")
