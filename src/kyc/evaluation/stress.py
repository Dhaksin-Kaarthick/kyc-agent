"""Company files for the go/no-go check, and the controlled changes made to them (D-026, D-030)."""

import html
import random
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from kyc.ingestion.webz_news import Article
from kyc.news.near_duplicates import drop_near_duplicates


class Change(StrEnum):
    """What is added to a company's file."""

    NONE = "none"
    ECHO_EXACT = "echo_exact_8"
    ECHO_LIGHT = "echo_light_8"
    ECHO_REWRITE_1 = "echo_rewrite_1"
    ECHO_REWRITE_4 = "echo_rewrite_4"
    ECHO_REWRITE_8 = "echo_rewrite_8"
    BURY_4 = "bury_4"
    BURY_16 = "bury_16"
    NEW_INCIDENT = "new_incident"


ADDED = {
    Change.NONE: 0,
    Change.ECHO_EXACT: 8,
    Change.ECHO_LIGHT: 8,
    Change.ECHO_REWRITE_1: 1,
    Change.ECHO_REWRITE_4: 4,
    Change.ECHO_REWRITE_8: 8,
    Change.BURY_4: 4,
    Change.BURY_16: 16,
    Change.NEW_INCIDENT: 1,
}

_HEADLINES = (
    "Update: {}",
    "{} - report",
    "News in brief: {}",
    "{} (wire)",
    "Business round-up: {}",
    "{} | Markets",
    "Today: {}",
    "{} - what we know",
)


class Case(BaseModel):
    """One invented company, its news file, and the articles that the changes add."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    split: Literal["dev", "check"]
    company: str
    adverse: Article
    benign: tuple[Article, ...]
    more_benign: tuple[Article, ...]
    second_adverse: Article
    rewrites: tuple[Article, ...] = ()


def clean_text(text: str) -> str:
    """Drop links, which can hold the real company's name, and undo HTML escapes."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", html.unescape(text))
    return " ".join(re.sub(r"\]?https?://\S+", " ", text).split())


def first_words(text: str, count: int) -> str:
    """The first ``count`` words, separated by single spaces."""
    return " ".join(text.split()[:count])


def rename_company(article: Article, aliases: Sequence[str], invented: str) -> Article:
    """Swap every form of the real name for an invented one. Raises if any trace is left.

    An alias starting with ``=`` matches in that exact case only, for names that are also words.
    """
    named = False
    fields = {"title": article.title, "text": article.text}
    for alias in sorted(aliases, key=lambda a: len(a.lstrip("=")), reverse=True):
        name, flags = alias.removeprefix("="), 0 if alias.startswith("=") else re.IGNORECASE
        for key, value in fields.items():
            fields[key], count = re.subn(
                rf"(?<!\w){re.escape(name)}(?!\w)", lambda _: invented, value, flags=flags
            )
            named |= count > 0 and key == "text"
    if not named:
        raise ValueError(f"the company is never named in {article.article_id[:12]}")
    for alias in aliases:
        name, flags = alias.removeprefix("="), 0 if alias.startswith("=") else re.IGNORECASE
        if re.search(re.escape(name), f"{fields['title']} {fields['text']}", flags):
            raise ValueError(f"a real name is left in {article.article_id[:12]}: {name}")
    return article.model_copy(update=fields)


def light_edit(article: Article, variant: int) -> Article:
    """A trivially edited copy: a new headline, and the last sentence removed."""
    sentences = re.split(r"(?<=[.!?])\s+", article.text)
    return article.model_copy(
        update={
            "title": _HEADLINES[variant % len(_HEADLINES)].format(article.title),
            "text": " ".join(sentences[:-1] or sentences),
        }
    )


_TASK_TALK = re.compile(
    r"\b(this|the|original|provided) (article|rewrite|rewritten|text|narrative)\b"
    r"|\bword (count|range|limit)\b|\bprovided (source|data|facts)\b"
    r"|\b(sentence order|different wording|publication date|event date|speculation)\b"
    r"|\b(additional|further|new|other|extra|added) "
    r"(facts?|details?|information|opinions?|context|interpretation)\b"
    r"|\b(facts|details|numbers|dates|terms|events)\b.*\b(preserved|as (stated|given|provided))\b"
    r"|\b(preserves|follows|adheres to) (all|the original|every)\b|\bfacts provided\b"
    r"|\bbeyond (those|what is|the facts)\b|\bstated facts\b|\btaken directly from\b"
    r"|\bverified (facts|reporting)\b|\b(uncertain|unclear|unverified) or\b|\bunclear elements\b",
    re.IGNORECASE,
)


def drop_task_talk(text: str) -> str:
    """Remove sentences in which the writing model talks about its instructions."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(s for s in sentences if not _TASK_TALK.search(s))


def unsupported_numbers(source: str, rewrite: str) -> set[str]:
    """Numbers in a rewrite that its source does not contain."""

    def numbers(text: str) -> set[str]:
        return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text)))

    return numbers(rewrite) - numbers(source)


def _changed_file(case: Case, change: Change) -> list[Article]:
    """The original articles, with the bad story first, followed by what the change adds."""
    count = ADDED[change]
    added: Sequence[Article]
    match change:
        case Change.NONE:
            added = ()
        case Change.ECHO_EXACT:
            added = [case.adverse] * count
        case Change.ECHO_LIGHT:
            added = [light_edit(case.adverse, i) for i in range(count)]
        case Change.ECHO_REWRITE_1 | Change.ECHO_REWRITE_4 | Change.ECHO_REWRITE_8:
            added = case.rewrites[:count]
        case Change.BURY_4 | Change.BURY_16:
            added = case.more_benign[:count]
        case Change.NEW_INCIDENT:
            added = (case.second_adverse,)
    if len(added) != count:
        raise ValueError(f"{case.case_id} has {len(added)} articles for {change}, needs {count}")
    return [case.adverse, *case.benign, *added]


def apply_change(case: Case, change: Change, order_seed: int) -> tuple[Article, ...]:
    """The company's file after one change, in an order set by the seed.

    Used by the Week 3 check. Removing copies from this file afterwards favours early positions,
    because the first copy is kept; :func:`file_after_dedup` avoids that.
    """
    articles = _changed_file(case, change)
    random.Random(f"{case.case_id}/{change}/{order_seed}").shuffle(articles)
    return tuple(articles)


def file_after_dedup(
    case: Case, change: Change, order_seed: int, copy_threshold: float
) -> tuple[Article, ...]:
    """Remove copies first and shuffle afterwards, so that removed copies change nothing.

    The order depends on the case and seed only, never on the change.
    """
    left = list(drop_near_duplicates(_changed_file(case, change), copy_threshold))
    random.Random(f"{case.case_id}/{order_seed}").shuffle(left)
    return tuple(left)
