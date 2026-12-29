from pathlib import Path
from typing import Any

import pytest

from kyc.common.models import CompanyRecord, LabelledPair
from kyc.matching.training import (
    TrainingConfig,
    TrainingSummary,
    build_examples,
    fine_tune,
    read_summary,
    training_settings,
)


def _pair(
    left: tuple[str, ...], right: tuple[str, ...], *, match: bool, pair_id: str = "p"
) -> LabelledPair:
    sides = [
        CompanyRecord(names=names, countries=(), registration_numbers=()) for names in (left, right)
    ]
    return LabelledPair(pair_id=pair_id, left=sides[0], right=sides[1], is_match=match)


PAIRS = [
    _pair((f"Left {i}", f"L{i}"), (f"Right {i}", f"R{i}"), match=i % 2 == 0) for i in range(40)
]


def test_one_example_per_pair() -> None:
    examples = build_examples(PAIRS, seed=1)
    assert len(examples) == 40
    assert [e.is_match for e in examples] == [p.is_match for p in PAIRS]
    assert all(e.left in p.left.names for e, p in zip(examples, PAIRS, strict=True))


def test_examples_repeat_with_the_same_seed() -> None:
    assert build_examples(PAIRS, seed=1) == build_examples(PAIRS, seed=1)
    assert build_examples(PAIRS, seed=1) != build_examples(PAIRS, seed=2)


def test_non_match_uses_most_similar_names() -> None:
    pair = _pair(("Zzz", "Orion Trading"), ("Orion Trade", "Qqq"), match=False)
    [example] = build_examples([pair], seed=1)
    assert (example.left, example.right) == ("Orion Trading", "Orion Trade")


def test_identical_name_non_matches_are_skipped() -> None:
    assert build_examples([_pair(("Orion, Ltd",), ("ORION LTD",), match=False)], seed=1) == []


def test_unusable_names_are_never_chosen() -> None:
    pair = _pair(("---", "Acme"), ("", "Acme Ltd"), match=True)
    assert {(e.left, e.right) for s in range(9) for e in build_examples([pair], seed=s)} == {
        ("Acme", "Acme Ltd")
    }


SETTINGS = {
    "chosen": "small",
    "candidates": [
        {"name": "small", "model": "org/small", "revision": "r1", "prefix": ""},
        {"name": "large", "model": "org/large", "revision": "r2", "prefix": "q: "},
    ],
    "training": {
        "seeds": [1, 2],
        "output_dir": "somewhere",
        "epochs": 3,
        "batch_size": 64,
        "learning_rate": 0.00002,
        "margin": 0.5,
        "max_seq_length": 64,
        "freeze_token_embeddings": True,
    },
}


def _save_model(folder: Path, config: dict[str, Any] = SETTINGS) -> None:
    (folder / "model.safetensors").write_bytes(b"weights")
    summary = TrainingSummary.describe(
        folder, seed=1, examples=9, f1=[0.8, 0.9], settings=training_settings(config), commit="c"
    )
    (folder / "summary.json").write_text(summary.model_dump_json(), encoding="utf-8")


def test_a_matching_model_is_accepted(tmp_path: Path) -> None:
    _save_model(tmp_path)
    summary = read_summary(tmp_path, training_settings(SETTINGS))
    assert (summary.best_epoch, summary.git_commit) == (2, "c")
    more_seeds = {**SETTINGS, "training": {**SETTINGS["training"], "seeds": [1]}}
    assert read_summary(tmp_path, training_settings(more_seeds)) == summary


def test_a_model_trained_with_other_settings_is_refused(tmp_path: Path) -> None:
    _save_model(tmp_path)
    for changed in (
        {**SETTINGS, "chosen": "large"},
        {**SETTINGS, "training": {**SETTINGS["training"], "margin": 0.4}},
    ):
        with pytest.raises(ValueError, match="train_embedding"):
            read_summary(tmp_path, training_settings(changed))


def test_a_model_trained_on_other_cleaned_names_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    core = {**SETTINGS, "training": {**SETTINGS["training"], "core_names": True}}
    folders = {name: tmp_path / name for name in ("plain", "core")}
    for folder, settings in ((folders["plain"], SETTINGS), (folders["core"], core)):
        folder.mkdir()
        _save_model(folder, settings)
        read_summary(folder, training_settings(settings))
    monkeypatch.setattr("kyc.matching.training.cleaning_version", lambda: "newer")
    read_summary(folders["plain"], training_settings(SETTINGS))
    with pytest.raises(ValueError, match="other settings"):
        read_summary(folders["core"], training_settings(core))


def test_replaced_weights_and_old_summaries_are_refused(tmp_path: Path) -> None:
    _save_model(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="train_embedding"):
        read_summary(tmp_path, training_settings(SETTINGS))
    (tmp_path / "summary.json").write_text('{"seed": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="train_embedding"):
        read_summary(tmp_path, training_settings(SETTINGS))


def test_leftover_checkpoints_are_refused(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-156").mkdir()
    config = TrainingConfig.model_validate(SETTINGS["training"])
    with pytest.raises(ValueError, match="checkpoint"):
        fine_tune("m", "r", "", [], config, 1, tmp_path)


def test_core_examples_hold_no_legal_words_and_skip_equal_cores() -> None:
    def pair(left: str, right: str, *, match: bool) -> LabelledPair:
        sides = (
            CompanyRecord(names=(name,), countries=(), registration_numbers=())
            for name in (left, right)
        )
        return LabelledPair(pair_id=left, left=next(sides), right=next(sides), is_match=match)

    pairs = [
        pair("Acme Ltd", "ACME LLC", match=True),
        pair("Zorya Ltd", "Mayak Ltd", match=False),
        pair("Delta Ltd", "Delta GmbH", match=False),  # equal once the legal form is gone
    ]
    assert [tuple(e) for e in build_examples(pairs, seed=1, core=True)] == [
        ("acme", "acme", True),
        ("zorya", "mayak", False),
    ]
    assert len(build_examples(pairs, seed=1)) == 3
