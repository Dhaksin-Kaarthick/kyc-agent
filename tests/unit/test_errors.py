import pytest

from kyc.common.models import CompanyRecord, LabelledPair
from kyc.evaluation.errors import Cause, cause_of


def _side(
    name: str, numbers: tuple[str, ...] = (), countries: tuple[str, ...] = ()
) -> CompanyRecord:
    return CompanyRecord(names=(name,), countries=countries, registration_numbers=numbers)


def _pair(left: CompanyRecord, right: CompanyRecord, *, match: bool) -> LabelledPair:
    return LabelledPair(pair_id="p", left=left, right=right, is_match=match)


@pytest.mark.parametrize(
    ("left", "right", "cause"),
    [
        (_side("Acme Ltd", ("123456",)), _side("Other", ("123456",)), Cause.SHARED_NUMBER),
        (_side("Acme Ltd"), _side("ACME LLC"), Cause.SAME_NAME),
        (_side("Acme Trading House"), _side("Acme Trading Houses"), Cause.SIMILAR_NAME),
        (_side("Acme"), _side("Zebra Mining"), Cause.OTHER),
    ],
)
def test_causes_of_false_alarms(left: CompanyRecord, right: CompanyRecord, cause: Cause) -> None:
    assert cause_of(_pair(left, right, match=False)) is cause


@pytest.mark.parametrize(
    ("left", "right", "cause"),
    [
        (_side("Ромашка"), _side("Chamomile"), Cause.OTHER_SCRIPT),
        (_side("Acme", ("123456",)), _side("Acme", ("654321",)), Cause.NUMBER_CONFLICT),
        (_side("Acme", (), ("de",)), _side("Acme", (), ("fr",)), Cause.COUNTRY_CONFLICT),
        (_side("Acme"), _side("Zebra Mining"), Cause.NAMES_DIFFER),
        (_side("Acme Trading House"), _side("Acme Trading Houses"), Cause.OTHER),
    ],
)
def test_causes_of_missed_matches(left: CompanyRecord, right: CompanyRecord, cause: Cause) -> None:
    assert cause_of(_pair(left, right, match=True)) is cause
