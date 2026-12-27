"""Try each local model on development cases only: valid output, memory, speed, separation."""

import argparse
import subprocess
import time

import numpy as np
from common import load_cases, load_yaml, open_model

from kyc.common.llm import InvalidOutput
from kyc.evaluation.go_no_go import auc
from kyc.evaluation.stress import Change, apply_change
from kyc.scoring.baselines import RiskScorers


def _gpu_memory_mib() -> int:
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    names = parser.parse_args().models
    cases = [c for c in load_cases(load_yaml("go_no_go.yaml")) if c.split == "dev"]
    adverse = [(c.company, c.adverse) for c in cases]
    harmless = [(c.company, a) for c in cases for a in c.benign]
    for name in names:
        before = _gpu_memory_mib()
        with open_model(name) as client:
            scorers = RiskScorers(client, copy_threshold=0.5)
            values: dict[str, list[float]] = {"adverse": [], "harmless": []}
            failed = 0
            started = time.perf_counter()
            for label, items in (("adverse", adverse), ("harmless", harmless)):
                for company, article in items:
                    try:
                        values[label].append(scorers.article(company, article))
                    except InvalidOutput:
                        failed += 1
            calls = len(adverse) + len(harmless)
            single = (time.perf_counter() - started) / calls
            started = time.perf_counter()
            joint = [
                scorers.joint(c.company, apply_change(c, Change.BURY_16, 0)) for c in cases[:3]
            ]
            long = (time.perf_counter() - started) / 3
            memory = _gpu_memory_mib()
        separation = auc(np.array(values["adverse"]), np.array(values["harmless"]))
        print(
            f"{name}: valid {calls - failed}/{calls}, AUC {separation:.3f}, "
            f"adverse mean {np.mean(values['adverse']):.1f}, "
            f"harmless mean {np.mean(values['harmless']):.1f}, "
            f"{single:.2f} s per article, {long:.2f} s per 19-article file, "
            f"GPU memory {memory} MiB (was {before})"
        )
        print(f"  adverse {sorted(values['adverse'])}")
        print(f"  harmless {sorted(values['harmless'])}")
        print(f"  19-article files {joint}")


if __name__ == "__main__":
    main()
