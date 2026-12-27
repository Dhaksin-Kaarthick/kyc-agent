"""Helpers shared by the go/no-go scripts."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from kyc.common.llm import LlmClient, LlmSettings, serve
from kyc.evaluation.stress import Case

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(name: str) -> dict[str, Any]:
    """Read a file from eval/configs."""
    return dict(yaml.safe_load((ROOT / "eval/configs" / name).read_text(encoding="utf-8")))


def load_cases(config: dict[str, Any]) -> list[Case]:
    """Read the frozen cases, checking their content against the lock."""
    content = (ROOT / config["cases_path"]).read_bytes()
    lock = json.loads((ROOT / config["cases_lock"]).read_text(encoding="utf-8"))
    if hashlib.sha256(content).hexdigest() != lock["cases_sha256"]:
        raise SystemExit("the cases differ from the frozen ones; run build_cases.py")
    return [Case.model_validate_json(line) for line in content.splitlines()]


@contextmanager
def open_model(name: str) -> Iterator[LlmClient]:
    """Serve one of the models in llm.yaml on this machine while the block runs."""
    config = load_yaml("llm.yaml")
    model = config["models"][name]
    with serve(
        ROOT / config["executable"],
        ROOT / config["model_dir"] / model["file"],
        model["sha256"],
        settings=LlmSettings(**config["settings"]),
        cache_dir=ROOT / config["cache_dir"],
        log=ROOT / config["log_dir"] / f"{name}.log",
        port=config["port"],
    ) as client:
        yield client
