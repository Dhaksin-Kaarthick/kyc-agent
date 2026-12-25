"""The interface every matcher implements."""

from collections.abc import Sequence
from typing import Protocol

from kyc.common.models import CompanyRecord

RecordPair = tuple[CompanyRecord, CompanyRecord]


class Matcher(Protocol):
    """Scores how likely two records describe the same company. Never receives labels."""

    name: str

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        """One value from 0.0 to 1.0 per pair; higher means more likely the same."""
        ...
