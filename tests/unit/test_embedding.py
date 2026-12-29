import os
import sys
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from kyc.common.models import CompanyRecord
from kyc.matching.embedding import EmbeddingMatcher, load_encoder


class LetterCounts:
    """A tiny stand-in for a language model: unit-length character counts."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.seen += texts
        rows = np.zeros((len(texts), 128), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            for char in text.casefold():
                row[ord(char) % 128] += 1
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class Opposites:
    """Returns vectors pointing in opposite directions."""

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.array([[1.0], [-1.0]], dtype=np.float32)[: len(texts)]


def _company(*names: str) -> CompanyRecord:
    return CompanyRecord(names=names, countries=(), registration_numbers=())


def _score(left: CompanyRecord, right: CompanyRecord) -> float:
    [value] = EmbeddingMatcher("fake", LetterCounts()).score_pairs([(left, right)])
    return value


def test_identical_names_score_one() -> None:
    assert _score(_company("Acme Ltd"), _company("Acme Ltd")) == pytest.approx(1.0)


def test_best_alias_wins() -> None:
    assert _score(_company("Zzz", "Acme"), _company("Qqq", "Acme")) == pytest.approx(1.0)


@pytest.mark.parametrize("names", [(), ("",), ("---",)])
def test_nameless_record_scores_zero(names: tuple[str, ...]) -> None:
    assert _score(_company(*names), _company("Acme")) == 0.0
    assert _score(_company(*names), _company(*names)) == 0.0


def test_score_is_symmetric() -> None:
    left, right = _company("Acme Holdings", "AH"), _company("Acme Group")
    assert _score(left, right) == pytest.approx(_score(right, left))


def test_scores_stay_between_zero_and_one() -> None:
    pair = (_company("a"), _company("b"))
    assert EmbeddingMatcher("fake", Opposites()).score_pairs([pair]) == [0.0]
    assert _score(_company("aab"), _company("aab")) <= 1.0


def test_each_name_is_encoded_once() -> None:
    encoder = LetterCounts()
    pairs = [(_company("Acme", "B"), _company("Acme")), (_company("B"), _company(" Acme "))]
    EmbeddingMatcher("fake", encoder).score_pairs(pairs)
    assert sorted(encoder.seen) == ["Acme", "B"]


def test_many_aliases_are_scored() -> None:
    left = _company(*(f"left {i}" for i in range(300)))
    right = _company(*(f"right {i}" for i in range(299)), "left 7")
    assert _score(left, right) == pytest.approx(1.0)


def test_no_usable_names_at_all() -> None:
    encoder = LetterCounts()
    assert EmbeddingMatcher("fake", encoder).score_pairs([(_company(), _company())]) == [0.0]
    assert encoder.seen == []


def test_missing_ml_group_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    with pytest.raises(RuntimeError, match="make setup-ml"):
        load_encoder("any/model", None, "", 8)
    assert os.environ["USE_HUB_KERNELS"] == "NO"


def test_core_names_drop_the_legal_form_before_encoding() -> None:
    seen: list[str] = []

    class Spy:
        def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
            seen.extend(texts)
            return np.ones((len(texts), 1), dtype=np.float32)

    pair = (
        CompanyRecord(names=("Acme Trading Ltd",), countries=(), registration_numbers=()),
        CompanyRecord(names=("ООО Ромашка",), countries=(), registration_numbers=()),
    )
    EmbeddingMatcher("core", Spy(), core=True).score_pairs([pair])
    assert sorted(seen) == ["acme trading", "ромашка"]
    seen.clear()
    EmbeddingMatcher("plain", Spy()).score_pairs([pair])
    assert sorted(seen) == ["Acme Trading Ltd", "ООО Ромашка"]
