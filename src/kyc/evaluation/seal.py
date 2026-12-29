"""Let a test set be scored once, and later only by exactly the same code, settings and models."""

import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path


class SealError(RuntimeError):
    """The test set may not be scored now."""


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if done.returncode:
        raise SealError(done.stderr.strip())
    return done.stdout.strip()


def code_state(repo: Path, paths: Sequence[str]) -> dict[str, str]:
    """The git object id of each path, refusing when any of them has uncommitted changes."""
    if _git(repo, "status", "--porcelain", "--", *paths):
        raise SealError("commit every change to the code and settings first")
    return {path: _git(repo, "rev-parse", f"HEAD:{path}") for path in paths}


def open_seal(seal: Path, *, ready: bool, state: Mapping[str, str]) -> bool:
    """Record the first opening. Returns False when the same state only repeats the result."""
    if not ready:
        raise SealError("the fresh test set stays closed until every method is ready (D-032)")
    if seal.exists():
        if json.loads(seal.read_text(encoding="utf-8"))["state"] != dict(state):
            raise SealError("already opened with other code, settings or models; not reusable")
        return False
    content = {"opened": str(datetime.now(UTC)), "state": dict(state)}
    seal.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    return True
