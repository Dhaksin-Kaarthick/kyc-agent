import csv
import re
from pathlib import Path

import pytest

from kyc.evaluation.labels import QUESTIONS, rule_slip

ANNOTATION = Path(__file__).resolve().parents[2] / "eval/annotation"
FOLLOW_UP = ("yes", "yes", "same", "investigation", "penalty", "follow_up")


def test_a_row_that_follows_the_rules_is_complete() -> None:
    assert rule_slip(FOLLOW_UP) == "Complete"


def test_an_untouched_row_has_no_message() -> None:
    assert rule_slip(("",) * 6) == ""


def test_missing_answers_are_counted() -> None:
    assert rule_slip(("yes", "yes", "same", "charge", "", "")) == "Answers missing: 2"


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        (
            ("yes", "other_company", "different", "charge", "penalty", "skip"),
            "A Q1 answer is not yes, so Q2 must be skip",
        ),
        (
            ("mentioned", "yes", "same", "charge", "charge", "copy"),
            "A Q1 answer is not yes, so Q2 must be skip",
        ),
        (
            ("yes", "yes", "skip", "charge", "charge", "skip"),
            "Both Q1 answers are yes, so Q2 cannot be skip",
        ),
        (
            ("yes", "yes", "different", "charge", "none", "skip"),
            "A Q3 stage is none, so Q2 must be not_sure",
        ),
        (
            ("yes", "yes", "same", "none", "charge", "follow_up"),
            "A Q3 stage is none, so Q2 must be not_sure",
        ),
        (
            ("yes", "yes", "different", "charge", "charge", "not_sure"),
            "Q2 is not same, so Q4 must be skip",
        ),
        (
            ("yes", "mentioned", "skip", "charge", "none", "rewrite"),
            "Q2 is not same, so Q4 must be skip",
        ),
        (
            ("yes", "yes", "same", "charge", "charge", "skip"),
            "Q2 is same, so Q4 cannot be skip",
        ),
        (
            ("yes", "yes", "same", "investigation", "penalty", "independent"),
            "B reports a later stage, so Q4 must be follow_up",
        ),
        (
            ("yes", "yes", "same", "charge", "cleared", "not_sure"),
            "B reports a later stage, so Q4 must be follow_up",
        ),
    ],
)
def test_answers_that_contradict_each_other_are_named(
    answers: tuple[str, ...], message: str
) -> None:
    assert rule_slip(answers) == message


@pytest.mark.parametrize(
    "answers",
    [
        ("yes", "yes", "same", "charge", "allegation", "independent"),
        ("yes", "yes", "same", "penalty", "penalty", "follow_up"),
        ("yes", "yes", "not_sure", "investigation", "allegation", "skip"),
        ("yes", "yes", "not_sure", "charge", "none", "skip"),
    ],
)
def test_judgements_the_rules_do_not_settle_are_left_alone(answers: tuple[str, ...]) -> None:
    assert rule_slip(answers) == "Complete"


def test_a_slip_is_named_before_the_row_is_finished() -> None:
    assert rule_slip(("mentioned", "", "same", "", "", "")).startswith("A Q1 answer is not yes")


def test_an_answer_outside_the_list_is_named() -> None:
    assert rule_slip(("yes", "yes", "same", "charge", "resolved", "follow_up")) == (
        "Not in the list: resolved"
    )


def test_a_row_needs_six_answers() -> None:
    with pytest.raises(ValueError, match="6 answers"):
        rule_slip(("yes", "yes"))


def _key(name: str) -> dict[str, tuple[str, ...]]:
    lines = (ANNOTATION / name).read_text(encoding="utf-8").splitlines()
    rows = [re.findall(r"`(\w+)`", line)[:6] for line in lines if re.match(r"\| \d+ \|", line)]
    return {str(number): tuple(row) for number, row in enumerate(rows, start=1)}


@pytest.mark.parametrize("practice", ["practice", "practice_2"])
def test_our_own_answers_follow_the_rules(practice: str) -> None:
    key = _key(f"{practice}_answers.md")
    with (ANNOTATION / f"{practice}_pairs.csv").open(encoding="utf-8", newline="") as file:
        pairs = list(csv.DictReader(file))
    assert [pair["example"] for pair in pairs] == list(key)
    assert {number: rule_slip(row) for number, row in key.items()} == dict.fromkeys(key, "Complete")


def test_the_pairs_file_does_not_give_the_answers() -> None:
    for name in ("practice_pairs.csv", "practice_2_pairs.csv"):
        with (ANNOTATION / name).open(encoding="utf-8", newline="") as file:
            for pair in csv.DictReader(file):
                assert not any(value for column, value in pair.items() if column.startswith("q"))


def test_the_guide_explains_every_answer() -> None:
    guide = (ANNOTATION / "news_incidents.md").read_text(encoding="utf-8")
    for allowed in QUESTIONS.values():
        assert all(f"| `{answer}` |" in guide for answer in allowed)
