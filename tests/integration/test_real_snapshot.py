from pathlib import Path

import pytest
import yaml

from kyc.ingestion.opensanctions_pairs import iter_company_pairs

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.data
def test_snapshot_counts() -> None:
    config = yaml.safe_load((ROOT / "eval/configs/dataset.yaml").read_text(encoding="utf-8"))
    total = matches = 0
    for raw in iter_company_pairs(ROOT / config["raw_path"]):
        total += 1
        matches += raw.pair.is_match
    assert (total, matches, total - matches) == (175_311, 90_142, 85_169)
