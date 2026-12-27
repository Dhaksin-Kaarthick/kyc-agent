import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from kyc.ingestion.webz_news import Article, blocked_sites, read_articles, usable


def _raw(**changes: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "url": "https://news.example/a",
        "title": "  Acme fined  ",
        "text": "Acme was fined.\n\nIt will appeal.",
        "published": "2026-01-15T10:00:00.000+02:00",
        "language": "english",
        "entities": {"organizations": [{"name": "acme", "sentiment": "negative"}]},
        "thread": {"site": "news.example"},
        "ai_allow": True,
    }
    return raw | changes


def _zip(path: Path, entries: dict[str, Any]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content if isinstance(content, str) else json.dumps(content))
    return path


def test_fields_are_mapped(tmp_path: Path) -> None:
    [article] = read_articles(_zip(tmp_path / "a.zip", {"d/article_1.json": _raw()})).articles
    assert article.title == "Acme fined"
    assert article.text == "Acme was fined.\n\nIt will appeal."
    assert article.published == datetime(2026, 1, 15, 8, tzinfo=UTC)
    assert (article.site, article.language) == ("news.example", "english")
    assert article.companies == ("acme",)
    assert article.ai_allowed is True
    assert len(article.article_id) == 64


def test_id_depends_on_url_and_text(tmp_path: Path) -> None:
    entries = {
        "1.json": _raw(),
        "2.json": _raw(text="Other."),
        "3.json": _raw(url="https://b.example"),
    }
    articles = read_articles(_zip(tmp_path / "a.zip", entries)).articles
    assert len({a.article_id for a in articles}) == 3


def test_repeated_article_is_kept_once(tmp_path: Path) -> None:
    loaded = read_articles(_zip(tmp_path / "a.zip", {"1.json": _raw(), "2.json": _raw()}))
    assert (len(loaded.articles), loaded.repeated) == (1, 1)


@pytest.mark.parametrize("bad", [{"text": ""}, {"text": None}, {"text": " \n "}, {"title": None}])
def test_article_without_text_or_title_is_counted_not_kept(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    loaded = read_articles(_zip(tmp_path / "a.zip", {"1.json": _raw(**bad), "2.json": _raw()}))
    assert (len(loaded.articles), loaded.incomplete) == (1, 1)


@pytest.mark.parametrize("name", ["../x.json", "/x.json", "C:/x.json", "a/../../x.json"])
def test_unsafe_entry_name_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        read_articles(_zip(tmp_path / "a.zip", {name: _raw()}))


def test_oversized_entry_is_refused(tmp_path: Path) -> None:
    path = _zip(tmp_path / "a.zip", {"1.json": _raw(text="x" * 6_000_000)})
    with pytest.raises(ValueError, match="too large"):
        read_articles(path)


def test_missing_ai_flag_is_unknown_not_allowed(tmp_path: Path) -> None:
    raw = _raw()
    del raw["ai_allow"]
    [article] = read_articles(_zip(tmp_path / "a.zip", {"1.json": raw})).articles
    assert article.ai_allowed is None


def _article(site: str, allowed: bool | None, language: str = "english") -> Article:
    return Article(
        article_id=f"{site}{allowed}{language}",
        url=f"https://{site}",
        site=site,
        title="t",
        text="x",
        published=datetime(2026, 1, 1, tzinfo=UTC),
        language=language,
        companies=(),
        ai_allowed=allowed,
    )


def test_a_site_that_refuses_ai_use_is_left_out_everywhere() -> None:
    articles = [
        _article("no.example", False),
        _article("no.example", None),
        _article("ok.example", True),
        _article("old.example", None),
        _article("ok.example", True, "german"),
    ]
    assert blocked_sites(articles) == {"no.example"}
    assert [a.site for a in usable(articles)] == ["ok.example", "old.example"]
