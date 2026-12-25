"""Write result tables from the most recent run."""

from pathlib import Path

import yaml

from kyc.evaluation.harness import RunRecord, check_config, render_table

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "eval/configs/matching_baselines.yaml").read_text(encoding="utf-8")
    )
    runs = sorted((ROOT / config["runs_dir"]).glob("*/run.json"))
    if not runs:
        raise SystemExit("no runs found; run eval/scripts/run_matching.py first")
    record = RunRecord.model_validate_json(runs[-1].read_text(encoding="utf-8"))
    check_config(record, config)
    if record.git_dirty:
        print("warning: this run was made with uncommitted changes")
    out = ROOT / config["table_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_table(record), encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} from run {record.run_id}")


if __name__ == "__main__":
    main()
