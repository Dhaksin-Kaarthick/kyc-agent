"""The interface every matcher implements."""

from typing import Protocol

from kyc.common.models import CompanyRecord


class Matcher(Protocol):
    """Scores how likely two records describe the same company."""

    name: str

    def score(self, left: CompanyRecord, right: CompanyRecord) -> float:
        """A value from 0.0 to 1.0; higher means more likely the same."""
        ...
