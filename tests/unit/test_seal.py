import json
import subprocess
from pathlib import Path

import pytest

from kyc.evaluation.seal import SealError, code_state, open_seal

STATE = {"src": "a1", "config": "b2"}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    for name in ("src/code.py", "results/table.md"):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("one", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "first")
    return tmp_path


def test_a_set_that_is_not_ready_stays_closed(tmp_path: Path) -> None:
    seal = tmp_path / "opened.json"
    with pytest.raises(SealError, match="stays closed"):
        open_seal(seal, ready=False, state=STATE)
    assert not seal.exists()


def test_the_first_opening_is_recorded(tmp_path: Path) -> None:
    seal = tmp_path / "opened.json"
    assert open_seal(seal, ready=True, state=STATE) is True
    assert json.loads(seal.read_text(encoding="utf-8"))["state"] == STATE


def test_the_same_state_may_repeat_the_result(tmp_path: Path) -> None:
    seal = tmp_path / "opened.json"
    open_seal(seal, ready=True, state=STATE)
    before = seal.read_bytes()
    assert open_seal(seal, ready=True, state=dict(reversed(STATE.items()))) is False
    assert seal.read_bytes() == before


@pytest.mark.parametrize(
    "changed", [{"src": "other", "config": "b2"}, {"src": "a1"}, STATE | {"model": "c3"}]
)
def test_any_change_after_the_opening_is_refused(tmp_path: Path, changed: dict[str, str]) -> None:
    seal = tmp_path / "opened.json"
    open_seal(seal, ready=True, state=STATE)
    with pytest.raises(SealError, match="already opened"):
        open_seal(seal, ready=True, state=changed)


def test_code_state_changes_with_the_code_and_not_with_results(repo: Path) -> None:
    first = code_state(repo, ["src"])
    (repo / "results/table.md").write_text("two", encoding="utf-8")
    assert code_state(repo, ["src"]) == first
    (repo / "src/code.py").write_text("two", encoding="utf-8")
    _git(repo, "commit", "-qam", "second")
    assert code_state(repo, ["src"]) != first


@pytest.mark.parametrize("name", ["src/code.py", "src/new.py"])
def test_uncommitted_code_is_refused(repo: Path, name: str) -> None:
    (repo / name).write_text("changed", encoding="utf-8")
    with pytest.raises(SealError, match="commit"):
        code_state(repo, ["src"])


def test_an_unknown_path_is_refused(repo: Path) -> None:
    with pytest.raises(SealError, match="missing"):
        code_state(repo, ["missing"])
