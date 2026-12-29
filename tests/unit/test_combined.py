import numpy as np
import pytest

from kyc.common.models import CompanyRecord
from kyc.matching.combined import CombinedMatcher, LogisticModel, fit_logistic, signals
from kyc.matching.fuzzy import FuzzyMatcher


def _company(
    name: str, numbers: tuple[str, ...] = (), countries: tuple[str, ...] = ()
) -> CompanyRecord:
    return CompanyRecord(names=(name,), countries=countries, registration_numbers=numbers)


def test_logistic_fit_recovers_known_weights() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 2))
    truth = 1 / (1 + np.exp(-(0.5 + 2 * x[:, 0] - 1 * x[:, 1])))
    model = fit_logistic(x, rng.random(20_000) < truth, l2=1e-6)
    assert model.weights == pytest.approx((2, -1), abs=0.1)
    assert model.intercept == pytest.approx(0.5, abs=0.1)
    assert model.predict(x).mean() == pytest.approx(truth.mean(), abs=0.01)


def test_logistic_fit_survives_a_perfect_split() -> None:
    model = fit_logistic(np.array([[0.0], [1.0]] * 20), np.array([False, True] * 20), l2=1.0)
    low, high = model.predict(np.array([[0.0], [1.0]]))
    assert 0 < low < 0.5 < high < 1


def test_logistic_fit_needs_both_labels() -> None:
    with pytest.raises(ValueError, match="both"):
        fit_logistic(np.ones((3, 1)), np.array([True, True, True]), l2=1.0)


def test_signals_tell_agreement_conflict_and_missing_apart() -> None:
    both = signals(_company("A", ("123-456",), ("de",)), _company("B", ("123456", "9"), ("fr",)))
    assert both == {
        "number_agrees": 1.0,
        "number_conflicts": 0.0,
        "country_agrees": 0.0,
        "country_conflicts": 1.0,
    }
    missing = signals(_company("A", ("123456",)), _company("B"))
    assert set(missing.values()) == {0.0}


@pytest.mark.parametrize("junk", ["-", "0", "1234", "000000"])
def test_placeholder_numbers_say_nothing(junk: str) -> None:
    found = signals(_company("A", (junk,)), _company("B", (junk,)))
    assert (found["number_agrees"], found["number_conflicts"]) == (0.0, 0.0)


FUZZY = FuzzyMatcher(transliterate=True, strip_legal=True)


def _matcher(weights: tuple[float, ...], used: tuple[str, ...]) -> CombinedMatcher:
    return CombinedMatcher(
        "combined", [FUZZY], used, LogisticModel(intercept=-1.0, weights=weights)
    )


def test_a_shared_number_raises_the_score_and_a_conflict_lowers_it() -> None:
    matcher = _matcher((2.0, 3.0, -3.0), ("number_agrees", "number_conflicts"))
    base, agree, conflict = matcher.score_pairs(
        [
            (_company("Acme"), _company("Acme")),
            (_company("Acme", ("123456",)), _company("Acme", ("123456",))),
            (_company("Acme", ("123456",)), _company("Acme", ("654321",))),
        ]
    )
    assert conflict < base < agree


def test_the_number_of_weights_must_fit_the_features() -> None:
    with pytest.raises(ValueError, match="weights"):
        _matcher((1.0,), ("number_agrees",))


def test_features_are_in_a_fixed_order() -> None:
    matcher = _matcher((0.0, 0.0), ("country_agrees",))
    pair = (_company("Acme", countries=("de",)), _company("Acme", countries=("de",)))
    assert matcher.features([pair]).tolist() == [[1.0, 1.0]]
    assert matcher.feature_names == ("fuzzy_core", "country_agrees")
