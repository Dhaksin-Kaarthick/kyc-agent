"""Combine cheap signals into one match probability with a small logistic model."""

from collections.abc import Sequence, Set

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from kyc.common.models import CompanyRecord
from kyc.matching.base import Matcher, RecordPair

FloatArray = NDArray[np.float64]
MIN_NUMBER_LENGTH = 5
SIGNALS = ("number_agrees", "number_conflicts", "country_agrees", "country_conflicts")


def clean_numbers(record: CompanyRecord) -> frozenset[str]:
    """Registration numbers without punctuation; placeholders such as "0000" are dropped."""
    cleaned = ("".join(filter(str.isalnum, n)).upper() for n in record.registration_numbers)
    return frozenset(n for n in cleaned if len(n) >= MIN_NUMBER_LENGTH and len(set(n)) > 1)


def signals(left: CompanyRecord, right: CompanyRecord) -> dict[str, float]:
    """Whether numbers and countries agree or conflict. All zero when a side has none."""

    def compare(a: Set[str], b: Set[str]) -> tuple[float, float]:
        if not a or not b:
            return 0.0, 0.0
        return (0.0, 1.0) if a.isdisjoint(b) else (1.0, 0.0)

    numbers = compare(clean_numbers(left), clean_numbers(right))
    countries = compare(frozenset(left.countries), frozenset(right.countries))
    return dict(zip(SIGNALS, (*numbers, *countries), strict=True))


class LogisticModel(BaseModel):
    """Weights of a logistic regression."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intercept: float
    weights: tuple[float, ...]

    def predict(self, features: FloatArray) -> FloatArray:
        """Probability of a match for each row."""
        logits = self.intercept + features @ np.array(self.weights)
        probabilities: FloatArray = 1 / (1 + np.exp(-np.clip(logits, -500, 500)))
        return probabilities


def fit_logistic(
    features: FloatArray, labels: NDArray[np.bool_], l2: float, max_steps: int = 100
) -> LogisticModel:
    """Fit by Newton's method. ``l2`` shrinks the weights but not the intercept."""
    if labels.all() or not labels.any():
        raise ValueError("fitting needs both matches and non-matches")
    x = np.column_stack([np.ones(len(features)), features])
    penalty = np.full(x.shape[1], l2)
    penalty[0] = 0.0
    beta = np.zeros(x.shape[1])
    for _ in range(max_steps):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -500, 500)))
        gradient = x.T @ (labels - p) - penalty * beta
        curvature = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty + 1e-9)
        step = np.linalg.solve(curvature, gradient)
        beta += step
        if np.abs(step).max() < 1e-8:
            return LogisticModel(intercept=float(beta[0]), weights=tuple(map(float, beta[1:])))
    raise RuntimeError("the logistic fit did not converge")


class CombinedMatcher:
    """A logistic model over the scores of other matchers and the chosen record signals."""

    def __init__(
        self,
        name: str,
        matchers: Sequence[Matcher],
        used_signals: Sequence[str],
        model: LogisticModel | None = None,
    ) -> None:
        self.name = name
        self._matchers = matchers
        self._signals = tuple(used_signals)
        self.feature_names = (*(m.name for m in matchers), *self._signals)
        self.model = model
        if model is not None and len(model.weights) != len(self.feature_names):
            raise ValueError(f"{name} needs {len(self.feature_names)} weights")

    def features(self, pairs: Sequence[RecordPair]) -> FloatArray:
        """One row per pair, in the order of ``feature_names``."""
        columns = [np.array(m.score_pairs(pairs), dtype=np.float64) for m in self._matchers]
        found = [signals(left, right) for left, right in pairs]
        columns += [np.array([row[name] for row in found]) for name in self._signals]
        return np.column_stack(columns)

    def fit(self, pairs: Sequence[RecordPair], labels: NDArray[np.bool_], l2: float) -> None:
        """Learn the weights. Never call this with validation or test pairs."""
        self.model = fit_logistic(self.features(pairs), labels, l2)

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        """Probability of a match for each pair."""
        if self.model is None:
            raise ValueError(f"{self.name} has not been fitted")
        return [float(p) for p in self.model.predict(self.features(pairs))]
