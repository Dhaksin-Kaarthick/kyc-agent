"""Pydantic contracts shared across stages."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class CompanyRecord(BaseModel):
    """What a matcher may see about a company. Source identifiers are deliberately absent."""

    model_config = _FROZEN

    names: tuple[str, ...]
    countries: tuple[str, ...]
    registration_numbers: tuple[str, ...]


class LabelledPair(BaseModel):
    """Two company records and an analyst's judgement on whether they are the same."""

    model_config = _FROZEN

    pair_id: str
    left: CompanyRecord
    right: CompanyRecord
    is_match: bool


class Split(StrEnum):
    """Partition of the matching benchmark."""

    TRAIN = "train"
    VALIDATION = "validation"
    CALIBRATION = "calibration"
    TEST = "test"
