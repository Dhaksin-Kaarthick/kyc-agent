"""Verify the pinned news archives and save the usable articles locally (never committed)."""

from collections import Counter
from pathlib import Path
from urllib.parse import quote

import yaml

from kyc.ingestion.opensanctions_pairs import download_snapshot
from kyc.ingestion.webz_news import Article, blocked_sites, read_articles, usable

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    config = yaml.safe_load((ROOT / "eval/configs/news.yaml").read_text(encoding="utf-8"))
    articles: dict[str, Article] = {}
    incomplete = repeated = 0
    for name, sha256 in config["files"].items():
        url = f"{config['base_url']}/{quote(name)}"
        loaded = read_articles(download_snapshot(url, sha256, ROOT / config["raw_dir"] / name))
        incomplete += loaded.incomplete
        repeated += loaded.repeated + sum(a.article_id in articles for a in loaded.articles)
        articles |= {a.article_id: a for a in loaded.articles}
    kept = sorted(usable(articles.values()), key=lambda a: a.article_id)
    out = ROOT / config["articles_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(a.model_dump_json() + "\n" for a in kept), "utf-8", newline="\n")

    english = [a for a in articles.values() if a.language == "english"]
    companies = Counter(name for a in kept for name in a.companies)
    print(f"{len(articles)} articles, {incomplete} without title or text, {repeated} repeated")
    print(f"{len(english)} in English, {len(blocked_sites(articles.values()))} sites refuse AI use")
    print(f"{len(kept)} kept, {sum(a.ai_allowed is None for a in kept)} with no AI flag")
    print(f"{sum(n > 1 for n in companies.values())} organisations named in 2 or more articles")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
