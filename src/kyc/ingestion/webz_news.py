"""Read news articles from the pinned Webz.io archives. Article text is untrusted data."""

import hashlib
import zipfile
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, NamedTuple

import orjson
from pydantic import BaseModel, ConfigDict

_MAX_ENTRY_BYTES = 5_000_000


class Article(BaseModel):
    """One news article. ``ai_allowed`` is the source's flag, or None when it gave none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    article_id: str
    url: str
    site: str
    title: str
    text: str
    published: datetime
    language: str
    companies: tuple[str, ...]
    ai_allowed: bool | None


class Loaded(NamedTuple):
    """Articles read from an archive, and how many entries were left out."""

    articles: list[Article]
    incomplete: int
    repeated: int


def article_id(url: str, text: str) -> str:
    """Identify an article by its address and wording."""
    return hashlib.sha256(f"{url}\n{text}".encode()).hexdigest()


def _article(raw: Mapping[str, Any]) -> Article | None:
    title, text = (raw.get("title") or "").strip(), (raw.get("text") or "").strip()
    if not title or not text:
        return None
    organisations = (raw.get("entities") or {}).get("organizations") or []
    return Article(
        article_id=article_id(raw["url"], text),
        url=raw["url"],
        site=raw["thread"]["site"],
        title=title,
        text=text,
        published=datetime.fromisoformat(raw["published"]).astimezone(UTC),
        language=raw["language"],
        companies=tuple(dict.fromkeys(entry["name"] for entry in organisations)),
        ai_allowed=raw.get("ai_allow"),
    )


def _check_entry(entry: zipfile.ZipInfo) -> None:
    path = PurePosixPath(entry.filename)
    if path.is_absolute() or PureWindowsPath(entry.filename).drive or ".." in path.parts:
        raise ValueError(f"unsafe entry name in archive: {entry.filename!r}")
    if entry.file_size > _MAX_ENTRY_BYTES:
        raise ValueError(f"entry is too large: {entry.filename!r}")


def read_articles(path: Path) -> Loaded:
    """Read every article in one archive, in memory. Nothing is extracted to disk."""
    found: dict[str, Article] = {}
    incomplete = repeated = 0
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        for entry in entries:
            _check_entry(entry)
        for entry in entries:
            if not entry.filename.endswith(".json"):
                continue
            article = _article(orjson.loads(archive.read(entry)))
            if article is None:
                incomplete += 1
            elif article.article_id in found:
                repeated += 1
            else:
                found[article.article_id] = article
    return Loaded(list(found.values()), incomplete, repeated)


def blocked_sites(articles: Iterable[Article]) -> set[str]:
    """Sites with at least one article flagged as not allowed for AI use."""
    return {article.site for article in articles if article.ai_allowed is False}


def usable(articles: Iterable[Article]) -> list[Article]:
    """English articles from sites that never refused AI use."""
    pool = list(articles)
    blocked = blocked_sites(pool)
    return [a for a in pool if a.language == "english" and a.site not in blocked]
