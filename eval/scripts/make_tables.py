"""Write result tables from the most recent run."""

import argparse
from pathlib import Path
from typing import Any

from kyc.evaluation.harness import (
    RunRecord,
    check_config,
    load_run_config,
    render_seed_summary,
    render_table,
)

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="matching_baselines.yaml")
    name = parser.parse_args().config
    config: dict[str, Any] = load_run_config(ROOT / "eval/configs", name)
    runs = sorted((ROOT / config["runs_dir"]).glob("*/run.json"))
    if not runs:
        raise SystemExit("no runs found; run eval/scripts/run_matching.py first")
    record = RunRecord.model_validate_json(runs[-1].read_text(encoding="utf-8"))
    check_config(record, config)
    if record.git_dirty:
        print("warning: this run was made with uncommitted changes")
    out = ROOT / config["table_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_table(record) + render_seed_summary(record), encoding="utf-8", newline="\n"
    )
    print(f"wrote {out.relative_to(ROOT)} from run {record.run_id}")


if __name__ == "__main__":
    main()
