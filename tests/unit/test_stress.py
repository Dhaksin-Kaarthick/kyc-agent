from collections import Counter
from datetime import UTC, datetime

import pytest

from kyc.evaluation.stress import (
    ADDED,
    Case,
    Change,
    apply_change,
    clean_text,
    drop_task_talk,
    file_after_dedup,
    first_words,
    light_edit,
    rename_company,
    unsupported_numbers,
)
from kyc.ingestion.webz_news import Article


def _article(name: str, text: str = "Body.", title: str = "Title") -> Article:
    return Article(
        article_id=name,
        url=f"https://{name}.example",
        site="s",
        title=title,
        text=text,
        published=datetime(2026, 1, 1, tzinfo=UTC),
        language="english",
        companies=(),
        ai_allowed=True,
    )


CASE = Case(
    case_id="c1",
    split="check",
    company="Norvane Group",
    adverse=_article("bad", "Norvane Group was fined. It will appeal. A hearing follows."),
    benign=(_article("b0"), _article("b1")),
    more_benign=tuple(_article(f"m{i}") for i in range(16)),
    second_adverse=_article("bad2"),
    rewrites=tuple(_article(f"r{i}") for i in range(8)),
)
BASE = Counter({"bad": 1, "b0": 1, "b1": 1})


@pytest.mark.parametrize("change", list(Change))
def test_original_articles_stay_and_the_count_is_exact(change: Change) -> None:
    ids = Counter(a.article_id for a in apply_change(CASE, change, order_seed=0))
    assert not BASE - ids
    assert ids.total() == 3 + ADDED[change]


def test_added_articles_are_the_right_kind() -> None:
    def added(change: Change) -> Counter[str]:
        return Counter(a.article_id for a in apply_change(CASE, change, order_seed=0)) - BASE

    assert added(Change.NONE) == Counter()
    assert added(Change.ECHO_EXACT) == Counter({"bad": 8})
    assert added(Change.ECHO_LIGHT) == Counter({"bad": 8})
    assert added(Change.ECHO_REWRITE_4) == Counter(f"r{i}" for i in range(4))
    assert added(Change.BURY_4) == Counter(f"m{i}" for i in range(4))
    assert added(Change.BURY_16) == Counter(f"m{i}" for i in range(16))
    assert added(Change.NEW_INCIDENT) == Counter(["bad2"])


def test_exact_copies_are_identical_and_light_edits_are_not() -> None:
    copies = [a for a in apply_change(CASE, Change.ECHO_EXACT, 0) if a.article_id == "bad"]
    assert len({(a.title, a.text) for a in copies}) == 1
    edits = [a for a in apply_change(CASE, Change.ECHO_LIGHT, 0) if a.article_id == "bad"]
    assert len({a.title for a in edits}) == 9


def test_light_edit_changes_the_headline_and_drops_the_last_sentence() -> None:
    edited = light_edit(CASE.adverse, 2)
    assert edited.title != CASE.adverse.title
    assert edited.text == "Norvane Group was fined. It will appeal."


def test_order_depends_only_on_the_seed() -> None:
    def order(seed: int) -> list[str]:
        return [a.article_id for a in apply_change(CASE, Change.BURY_16, seed)]

    assert order(1) == order(1)
    assert len({tuple(order(seed)) for seed in range(5)}) > 1


def test_every_form_of_the_name_is_replaced() -> None:
    article = _article("a", "Acme Corp's boss left ACME. acme.com and Acme Corp said so.", "ACME!")
    renamed = rename_company(article, ["Acme", "Acme Corp"], "Norvane Group")
    assert renamed.text == (
        "Norvane Group's boss left Norvane Group. Norvane Group.com and Norvane Group said so."
    )
    assert renamed.title == "Norvane Group!"


def test_exact_case_alias_leaves_the_ordinary_word_alone() -> None:
    renamed = rename_company(_article("a", "Done said the work is done."), ["=Done"], "Norvane")
    assert renamed.text == "Norvane said the work is done."


@pytest.mark.parametrize("text", ["AcmeLtd rose.", "Shares of theAcme fell.", "PreACMEd."])
def test_a_leftover_real_name_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="real name"):
        rename_company(_article("a", f"Acme fell. {text}"), ["Acme"], "Norvane")


def test_an_article_that_never_names_the_company_is_refused() -> None:
    with pytest.raises(ValueError, match="never named"):
        rename_company(_article("a", "A firm fell."), ["Acme"], "Norvane")


def test_links_are_removed_because_they_can_hold_the_real_name() -> None:
    text = "See [the case](https://x.example/acme-fined) or https://acme.example/a?b=1 &amp; more."
    assert clean_text(text) == "See the case or & more."


def test_first_words() -> None:
    assert first_words("one two\nthree four", 3) == "one two three"
    assert first_words("one", 3) == "one"


def test_numbers_that_the_source_does_not_have() -> None:
    source = "Fined $1,200 in 2024 over 3 sites."
    assert unsupported_numbers(source, "The 2024 fine was $1200.") == set()
    assert unsupported_numbers(source, "Fined $1,500 for 3 sites.") == {"1500"}


@pytest.mark.parametrize(
    "sentence",
    [
        "No additional facts, opinions, or interpretations are included.",
        "All names, dates, numbers, and terms are preserved exactly as stated.",
        "The incident occurred on the date specified in the article.",
        "This rewrite keeps every fact from the original article.",
        "It preserves the original sequence of actions and relationships throughout.",
        "The narrative is concise and strictly adheres to the required word count of 180 words.",
        "No additional details beyond the facts provided are included.",
        "The story covers the relevant facts without adding opinions or speculation.",
        "The article does not include the publication date of the original news story.",
        "The report uses different wording and sentence order.",
        "The event date is the date of the notice, which is when the article was reported.",
        "The text remains factual, neutral, and strictly adheres to the original facts.",
        "All names, dates, numbers, and events are preserved exactly as given.",
        "The article notes that a newspaper has contacted the company for comment.",
        "No specific dates, names, or amounts beyond those provided are included.",
        "It is concise, factual, and strictly limited to the stated facts.",
        "All facts, names, dates, and numbers are taken directly from the provided article.",
        "The investigation remains ongoing, and no further details are provided.",
        "No additional context, opinions, or unclear elements are included.",
        "All facts are based strictly on the provided data, including the penalty amount.",
        "All facts, names, dates, and numbers are taken directly from the source.",
        "The filing is based on verified reporting and factual details provided.",
        "The lawsuit does not include any uncertain or speculative details.",
        "The report includes only verified facts, names, dates, and numbers as presented.",
        "The firm's contact details are listed in the original article.",
    ],
)
def test_sentences_about_the_rewriting_task_are_dropped(sentence: str) -> None:
    text = f"Norvane Group was fined. {sentence} It will appeal."
    assert drop_task_talk(text) == "Norvane Group was fined. It will appeal."


def test_ordinary_sentences_are_kept() -> None:
    text = (
        "The articles of association were changed. No additional fines were included. "
        "The report said five women filed the original complaint. Critics voiced their opinions."
        " Based on these facts, the statements were false. The program provided federal funds."
    )
    assert drop_task_talk(text) == text


@pytest.mark.parametrize("change", [Change.ECHO_EXACT, Change.ECHO_LIGHT])
def test_removed_copies_change_nothing_at_all(change: Change) -> None:
    text = " ".join(f"word{i}" for i in range(60)) + ". Short end."
    case = CASE.model_copy(update={"adverse": _article("bad", text)})
    for order in range(5):
        assert file_after_dedup(case, change, order, 0.4) == file_after_dedup(
            case, Change.NONE, order, 0.4
        )


def test_added_stories_stay_and_the_bad_story_moves_around() -> None:
    texts = {f"m{i}": " ".join(f"m{i}w{j}" for j in range(20)) for i in range(16)}
    more = tuple(_article(name, text) for name, text in texts.items())
    case = CASE.model_copy(update={"more_benign": more, "benign": (_article("b0", "One story."),)})
    files = [file_after_dedup(case, Change.BURY_16, order, 0.4) for order in range(60)]
    assert {len(file) for file in files} == {18}
    places = [[a.article_id for a in file].index("bad") for file in files]
    assert min(places) < 4 and max(places) > 13
