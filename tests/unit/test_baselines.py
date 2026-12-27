from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from pydantic import BaseModel

from kyc.common.llm import InvalidOutput
from kyc.ingestion.webz_news import Article
from kyc.scoring.baselines import ArticleRisk, FileRisk, RiskScorers, combine, mean


def _article(text: str) -> Article:
    return Article(
        article_id=text,
        url="https://real-company.example",
        site="s",
        title=f"About {text}",
        text=text,
        published=datetime(2026, 1, 1, tzinfo=UTC),
        language="english",
        companies=("Real Company",),
        ai_allowed=None,
    )


class FakeModel:
    """Gives 80 to a prompt that mentions a fine, else 0, and keeps every prompt."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete[T: BaseModel](self, prompt: str, schema: type[T]) -> T:
        self.prompts.append(prompt)
        return schema.model_validate({"score": 80 if "fined" in prompt else 0})


def test_combine_and_mean() -> None:
    assert combine([50, 50]) == pytest.approx(75)
    assert combine([100, 10]) == pytest.approx(100)
    assert mean([80, 0, 0, 0]) == pytest.approx(20)


@pytest.mark.parametrize("function", [combine, mean])
def test_no_articles_is_not_a_zero_score(function) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="no articles"):
        function([])


def _scores(articles: Sequence[Article]) -> tuple[dict[str, float | None], FakeModel]:
    model = FakeModel()
    return RiskScorers(model, copy_threshold=0.5).score("Norvane Group", articles), model


BAD = "Norvane Group was fined two million dollars for polluting the bay last Monday"
GOOD = "Norvane Group opened a large new office in Lancaster this week"


def test_all_scorers() -> None:
    scores, _ = _scores([_article(BAD), _article(BAD), _article(GOOD)])
    assert scores["mean"] == pytest.approx(160 / 3)
    assert scores["sum"] == pytest.approx(96)
    assert scores["dedup_sum"] == pytest.approx(80)
    assert scores["dedup_joint"] == 80


def test_joint_scorer_reads_only_what_is_left_after_removing_copies() -> None:
    _, model = _scores([_article(BAD), _article(BAD), _article(GOOD)])
    joint = model.prompts[-1]
    assert joint.count("<article>") == 2
    assert "Norvane Group" in joint


def test_prompts_do_not_reveal_the_real_company() -> None:
    _, model = _scores([_article(BAD), _article(GOOD)])
    assert not any("real-company" in p or "Real Company" in p for p in model.prompts)


def test_empty_file_is_refused() -> None:
    with pytest.raises(ValueError, match="no articles"):
        _scores([])


@pytest.mark.parametrize("schema", [ArticleRisk, FileRisk])
@pytest.mark.parametrize("score", [-1, 101])
def test_scores_outside_the_scale_are_invalid(schema: type[BaseModel], score: int) -> None:
    with pytest.raises(ValueError):
        schema.model_validate({"score": score})


class Unreliable(FakeModel):
    """Never manages a valid answer for a prompt of the given kind."""

    def __init__(self, fails: type[BaseModel]) -> None:
        super().__init__()
        self._fails = fails

    def complete[T: BaseModel](self, prompt: str, schema: type[T]) -> T:
        if schema is self._fails:
            raise InvalidOutput("no valid answer")
        return super().complete(prompt, schema)


def test_a_failed_article_answer_does_not_discard_the_joint_score() -> None:
    articles = [_article(BAD), _article(GOOD)]
    scores = RiskScorers(Unreliable(ArticleRisk), 0.5).score("Norvane Group", articles)
    assert scores == {"sum": None, "mean": None, "dedup_sum": None, "dedup_joint": 80}


def test_a_failed_joint_answer_is_missing_and_not_zero() -> None:
    articles = [_article(BAD), _article(GOOD)]
    scores = RiskScorers(Unreliable(FileRisk), 0.5).score("Norvane Group", articles)
    assert scores["dedup_joint"] is None
    assert scores["mean"] == 40
