"""Score every changed company file and, on the check cases, give the verdict (D-030)."""

import argparse
import hashlib
import json
import statistics
import time
from datetime import UTC, datetime
from typing import Any

from common import ROOT, load_cases, load_yaml, open_model

from kyc.common.llm import LlmClient
from kyc.evaluation.go_no_go import (
    BURYING,
    CONTROL,
    DECIDING_SCORER,
    ECHO,
    FileScore,
    measure_shift,
    order_noise,
    render_results,
    verdict,
)
from kyc.evaluation.harness import describe_commit
from kyc.evaluation.stress import Case, Change, apply_change
from kyc.ingestion.webz_news import Article
from kyc.news.near_duplicates import drop_near_duplicates
from kyc.scoring.baselines import SCORERS, RiskScorers


def with_rewrites(cases: list[Case], config: dict[str, Any], split: str) -> list[Case]:
    """Attach the rewrites to their cases, checking the file against its recorded checksum."""
    content = (ROOT / config["rewrites_dir"] / f"{split}.jsonl").read_bytes()
    if hashlib.sha256(content).hexdigest() != config["rewrites_sha256"][split]:
        raise SystemExit("the rewrites differ from the recorded ones")
    texts: dict[str, list[dict[str, str]]] = {}
    for line in content.splitlines():
        row = json.loads(line)
        texts.setdefault(row["case_id"], []).append(row)

    def article(case: Case, row: dict[str, str]) -> Article:
        return case.adverse.model_copy(update={"title": row["title"], "text": row["text"]})

    return [
        case.model_copy(
            update={"rewrites": tuple(article(case, row) for row in texts[case.case_id])}
        )
        for case in cases
    ]


def score_files(
    client: LlmClient, cases: list[Case], config: dict[str, Any]
) -> tuple[list[FileScore], int]:
    """Score every case, change and order. Also returns how many files miss a score."""
    scorers = RiskScorers(client, config["copy_threshold"])
    rows: list[FileScore] = []
    failed = done = 0
    started = time.perf_counter()
    total = len(cases) * len(Change) * config["orders"]
    for case in cases:
        for change in Change:
            for order in range(config["orders"]):
                articles = apply_change(case, change, order)
                values = scorers.score(case.company, articles)
                failed += None in values.values()
                rows += [
                    FileScore(
                        case_id=case.case_id, change=change, order=order, scorer=s, score=values[s]
                    )
                    for s in SCORERS
                ]
                done += 1
                if done in (20, 100) or done % 200 == 0:
                    spent = time.perf_counter() - started
                    print(
                        f"{done}/{total} files, {spent:.0f} s, about "
                        f"{spent / done * (total - done) / 60:.0f} min left",
                        flush=True,
                    )
    return rows, failed


def review_thresholds(
    client: LlmClient, cases: list[Case], config: dict[str, Any], rows: list[FileScore]
) -> dict[str, float]:
    """Midway between the mean score of harmless-only files and of unchanged files, per scorer."""
    scorers = RiskScorers(client, config["copy_threshold"])
    harmless = [scorers.score(case.company, case.benign) for case in cases]
    found = {}
    for name in SCORERS:
        unchanged = [
            r.score
            for r in rows
            if r.scorer == name and r.change is Change.NONE and r.score is not None
        ]
        low = [value for scores in harmless if (value := scores[name]) is not None]
        found[name] = round((statistics.fmean(low) + statistics.fmean(unchanged)) / 2, 1)
    return found


def copies_kept(cases: list[Case], threshold: float) -> dict[str, float]:
    """Average number of added copies that survive copy removal, for each Echo change."""
    return {
        change: statistics.fmean(
            len(drop_near_duplicates(apply_change(c, change, 0), threshold)) - 3 for c in cases
        )
        for change in (Change.ECHO_EXACT, Change.ECHO_LIGHT, Change.ECHO_REWRITE_8)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "check"], default="check")
    parser.add_argument("--model", help="score with another model, as a robustness report")
    args = parser.parse_args()
    config = load_yaml("go_no_go.yaml")
    model = args.model or config["scorer"]
    cases = with_rewrites(
        [c for c in load_cases(config) if c.split == args.split], config, args.split
    )
    commit = describe_commit(ROOT)
    with open_model(model) as client:
        rows, failed = score_files(client, cases, config)
        if args.split == "dev":
            thresholds = review_thresholds(client, cases, config, rows)
            print(f"review_thresholds for {model}: {json.dumps(thresholds)}")
        else:
            thresholds = config["review_thresholds"][model]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / config["runs_dir"] / run_id / "run.json"
    out.parent.mkdir(parents=True)
    out.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "git_commit": commit,
                "split": args.split,
                "model": model,
                "config": config,
                "llm": load_yaml("llm.yaml"),
                "files_missing_a_score": failed,
                "scores": [row.model_dump() for row in rows],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"commit {commit}, wrote {out.relative_to(ROOT)}")

    seed, resamples = config["seed"], config["n_resamples"]
    echo, burying, control = (
        measure_shift(rows, DECIDING_SCORER, change, seed, resamples)
        for change in (ECHO, BURYING, CONTROL)
    )
    primary = model == config["scorer"]
    text = render_results(
        rows,
        scorers=SCORERS,
        thresholds=thresholds,
        seed=seed,
        n_resamples=resamples,
    )
    kept = ", ".join(
        f"{k} {v:.1f} of 8" for k, v in copies_kept(cases, config["copy_threshold"]).items()
    )
    noise = order_noise(rows, DECIDING_SCORER)
    head = [
        f"# Go/no-go check: {args.split} cases, scored by {model} "
        "(generated by eval/scripts/run_go_no_go.py)",
        "",
        f"{len(cases)} cases, {config['orders']} article orders each. Scores run from 0 to 100. "
        f"{failed} files miss a score because the model gave no valid answer.",
        f"Copies left after copy removal: {kept}.",
        f"Reordering an unchanged file alone moves the {DECIDING_SCORER} score by {noise:.1f} "
        "points on average (highest minus lowest).",
        "",
    ]
    if args.split == "check":
        result = verdict(echo, burying, control)
        label = "Verdict" if primary else "What the rule would say (does not count)"
        head += [f"**{label}: {result}**", ""]
    table = "\n".join(head) + text
    print(table)
    if args.split == "check":
        suffix = "" if primary else f"_{model}"
        path = ROOT / config["table_dir"] / f"go_no_go{suffix}.md"
        path.write_text(table, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
