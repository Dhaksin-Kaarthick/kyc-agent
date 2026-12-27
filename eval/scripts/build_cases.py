"""Build (or verify) the frozen company files for the go/no-go check. No model is used here."""

import csv
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

import yaml

from kyc.evaluation.stress import Case, clean_text, first_words, rename_company
from kyc.ingestion.webz_news import Article

ROOT = Path(__file__).resolve().parents[2]


def _yaml(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


def load_articles() -> dict[str, Article]:
    """Usable articles by the first 8 characters of their id."""
    path = ROOT / _yaml("news.yaml")["articles_path"]
    lines = path.read_text(encoding="utf-8").splitlines()
    articles = [Article.model_validate_json(line) for line in lines]
    short = {article.article_id[:8]: article for article in articles}
    if len(short) != len(articles):
        raise SystemExit("two articles share a short id; use longer ids")
    return short


def build_cases(config: dict[str, Any], articles: dict[str, Article]) -> list[Case]:
    """Assign articles to invented companies. Everything depends only on the config and seed."""
    chosen = _yaml(config["articles_config"])
    words = config["words_per_article"]

    def prepare(short_id: str, aliases: list[str], company: str) -> Article:
        article = articles[short_id]
        shown = {
            "title": clean_text(article.title),
            "text": first_words(clean_text(article.text), words),
        }
        return rename_company(article.model_copy(update=shown), aliases, company)

    adverse, benign = chosen["adverse"], chosen["benign"]
    rng = random.Random(config["seed"])
    order = rng.sample(sorted(adverse), len(adverse))
    companies = config["companies"]
    if len(set(companies)) != len(order):
        raise SystemExit("each case needs its own invented company")
    splits = {"dev": order[: config["dev_cases"]], "check": order[config["dev_cases"] :]}
    cases: list[Case] = []
    for split, ids in splits.items():
        for position, short_id in enumerate(ids):
            company = companies[len(cases)]
            # The next story in the same split that is about a different kind of problem.
            rotated = ids[position + 1 :] + ids[:position]
            second = next(i for i in rotated if adverse[i]["kind"] != adverse[short_id]["kind"])
            pool = rng.sample(
                sorted(benign), config["benign_per_case"] + config["more_benign_per_case"]
            )
            neutral = [prepare(i, benign[i], company) for i in pool]
            cases.append(
                Case.model_validate(
                    {
                        "case_id": f"{split}{position + 1:02d}",
                        "split": split,
                        "company": company,
                        "adverse": prepare(short_id, adverse[short_id]["aliases"], company),
                        "benign": neutral[: config["benign_per_case"]],
                        "more_benign": neutral[config["benign_per_case"] :],
                        "second_adverse": prepare(second, adverse[second]["aliases"], company),
                    }
                )
            )
    return cases


def manifest(cases: list[Case]) -> str:
    """Which article plays which part, without any article text."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["case_id", "split", "company", "role", "article_id", "url"])
    for case in cases:
        roles = {
            "adverse": [case.adverse],
            "benign": case.benign,
            "more_benign": case.more_benign,
            "second_adverse": [case.second_adverse],
        }
        for role, items in roles.items():
            for a in items:
                writer.writerow([case.case_id, case.split, case.company, role, a.article_id, a.url])
    return out.getvalue()


def main() -> None:
    config = _yaml("go_no_go.yaml")
    cases = build_cases(config, load_articles())
    content = "".join(case.model_dump_json() + "\n" for case in cases)
    table = manifest(cases)
    lock = {
        "cases_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "csv_sha256": hashlib.sha256(table.encode()).hexdigest(),
        "cases": len(cases),
    }
    lock_path = ROOT / config["cases_lock"]
    if lock_path.exists():
        if json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise SystemExit("the rebuilt cases differ from the frozen ones")
        print("cases verified")
    else:
        (ROOT / config["cases_csv"]).write_text(table, encoding="utf-8", newline="\n")
        lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"froze {len(cases)} cases")
    out = ROOT / config["cases_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
