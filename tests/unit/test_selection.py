import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from kyc.common.models import CompanyRecord, LabelledPair, Split
from kyc.evaluation.selection import (
    ValidationResult,
    compare_on_validation,
    pick_best,
    render_selection,
)
from kyc.evaluation.splits import SplitRow
from kyc.matching.base import Matcher, RecordPair


class Constant:
    """Scores matches high only when told to, by reading the first name."""

    def __init__(self, name: str, useful: bool) -> None:
        self.name = name
        self._useful = useful

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        return [float(left.names[0] == "yes") if self._useful else 0.5 for left, _ in pairs]


def _write_validation(folder: Path) -> tuple[list[SplitRow], str]:
    pairs = [
        LabelledPair(
            pair_id=f"p{i}",
            left=CompanyRecord(
                names=("yes" if i % 2 else "no",), countries=(), registration_numbers=()
            ),
            right=CompanyRecord(names=("x",), countries=(), registration_numbers=()),
            is_match=bool(i % 2),
        )
        for i in range(10)
    ]
    content = "".join(p.model_dump_json() + "\n" for p in pairs).encode()
    (folder / "validation.jsonl").write_bytes(content)
    rows = [SplitRow(p.pair_id, Split.VALIDATION, "c") for p in pairs]
    return rows, hashlib.sha256(content).hexdigest()


def test_selection_never_loads_the_test_split(tmp_path: Path) -> None:
    rows, digest = _write_validation(tmp_path)  # there is no test.jsonl in this folder

    def matchers() -> Iterator[Matcher]:
        yield Constant("weak", False)
        yield Constant("good", True)

    results = compare_on_validation(matchers(), tmp_path, rows, digest)
    assert [r.matcher for r in results] == ["weak", "good"]
    assert results[1].metrics.f1 == 1.0
    assert pick_best(results).matcher == "good"
    assert "**good**" in render_selection(results)


def test_a_tie_goes_to_the_earlier_model(tmp_path: Path) -> None:
    rows, digest = _write_validation(tmp_path)
    [result] = compare_on_validation([Constant("small", True)], tmp_path, rows, digest)
    metrics = result.metrics.model_copy(update={"f1": result.metrics.f1 + 0.0001})
    larger = ValidationResult(matcher="large", threshold=0.5, metrics=metrics)
    assert pick_best([result, larger]).matcher == "small"


def test_no_models_is_an_error() -> None:
    with pytest.raises(ValueError):
        pick_best([])
