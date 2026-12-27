from datetime import UTC, datetime

import pytest

from kyc.ingestion.webz_news import Article
from kyc.news.near_duplicates import drop_near_duplicates, similarity

STORY = (
    "The regulator fined Norvane Group two million dollars on Monday for polluting the bay. "
    "Officials said the plant broke its permit fifty times in two years. The company will appeal."
)
OTHER = (
    "Norvane Group opened a new office in Lancaster and plans to hire forty people next year. "
    "The chief executive said demand from local clients had grown strongly since the spring."
)


def _article(text: str, title: str = "T") -> Article:
    return Article(
        article_id=title + text[:9],
        url="u",
        site="s",
        title=title,
        text=text,
        published=datetime(2026, 1, 1, tzinfo=UTC),
        language="english",
        companies=(),
        ai_allowed=None,
    )


def test_exact_copies_leave_one_article() -> None:
    kept = drop_near_duplicates([_article(STORY)] * 9 + [_article(OTHER)], 0.5)
    assert [a.text for a in kept] == [STORY, OTHER]


def test_a_new_headline_and_missing_last_sentence_is_still_a_copy() -> None:
    edited = _article(STORY.rsplit(" The company", 1)[0], title="Update: something new")
    assert len(drop_near_duplicates([_article(STORY), edited], 0.5)) == 1


def test_unrelated_articles_both_stay() -> None:
    assert len(drop_near_duplicates([_article(STORY), _article(OTHER)], 0.1)) == 2


def test_case_and_punctuation_do_not_matter() -> None:
    assert similarity(STORY, STORY.upper().replace(".", "!")) == 1.0


def test_very_short_texts() -> None:
    assert similarity("Fined.", "Fined.") == 1.0
    assert similarity("Fined.", "Opened.") == 0.0
    assert similarity("", "") == 1.0


@pytest.mark.parametrize("threshold", [0.0, 1.5])
def test_a_threshold_that_makes_no_sense_is_refused(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        drop_near_duplicates([_article(STORY)], threshold)
