import pytest
from pydantic import ValidationError

from kyc.common.models import CompanyRecord, LabelledPair


def _record() -> CompanyRecord:
    return CompanyRecord(names=("Acme",), countries=("ru",), registration_numbers=())


def test_record_has_no_identifier_fields() -> None:
    assert set(CompanyRecord.model_fields) == {"names", "countries", "registration_numbers"}


def test_models_are_frozen_and_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        CompanyRecord.model_validate(
            {"names": [], "countries": [], "registration_numbers": [], "id": "x"}
        )
    pair = LabelledPair(pair_id="p", left=_record(), right=_record(), is_match=True)
    with pytest.raises(ValidationError):
        pair.is_match = False
