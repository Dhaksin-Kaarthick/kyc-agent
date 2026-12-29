"""Turn labelled pairs into training examples and fine-tune an embedding model."""

import gc
import hashlib
import random
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from rapidfuzz import fuzz

from kyc.common.models import LabelledPair
from kyc.matching.embedding import disable_hub_code, usable_names
from kyc.matching.normalise import cleaning_version, normalise_name


class TrainingExample(NamedTuple):
    """Two names and whether they belong to the same company."""

    left: str
    right: str
    is_match: bool


def _normal(name: str) -> str:
    return normalise_name(name, transliterate=False)


def _hardest(left: list[str], right: list[str]) -> tuple[str, str]:
    keys = {name: _normal(name) for name in (*left, *right)}
    return max(product(left, right), key=lambda p: fuzz.token_sort_ratio(keys[p[0]], keys[p[1]]))


def build_examples(
    pairs: Sequence[LabelledPair], seed: int, *, core: bool = False
) -> list[TrainingExample]:
    """One example per pair: random names for a match, the most similar names for a non-match.

    A non-match whose chosen names are identical is skipped; names alone cannot separate it.
    """
    rng = random.Random(seed)
    examples = []
    for pair in pairs:
        left, right = (usable_names(side, core=core) for side in (pair.left, pair.right))
        if not left or not right:
            continue
        if pair.is_match:
            a, b = rng.choice(left), rng.choice(right)
        else:
            a, b = _hardest(left, right)
            if _normal(a) == _normal(b):
                continue
        examples.append(TrainingExample(a, b, pair.is_match))
    return examples


class TrainingConfig(BaseModel):
    """Fixed fine-tuning settings, read from eval/configs/embedding.yaml."""

    model_config = ConfigDict(extra="ignore")

    epochs: int
    batch_size: int
    learning_rate: float
    margin: float
    max_seq_length: int
    freeze_token_embeddings: bool
    core_names: bool = False


def training_settings(config: Mapping[str, Any]) -> dict[str, JsonValue]:
    """Everything that shapes a trained model, including how names are cleaned, except its seed."""
    [base] = [c for c in config["candidates"] if c["name"] == config["chosen"]]
    options = {k: v for k, v in config["training"].items() if k not in {"seeds", "output_dir"}}
    if options.get("core_names"):
        options["cleaning"] = cleaning_version()
    return {k: base[k] for k in ("model", "revision", "prefix")} | options


def _weights_sha256(folder: Path) -> str:
    with (folder / "model.safetensors").open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class TrainingSummary(BaseModel):
    """What produced a trained model; saved beside its weights."""

    seed: int
    examples: int
    best_epoch: int
    f1: list[float]
    settings: dict[str, JsonValue]
    git_commit: str
    weights_sha256: str

    @classmethod
    def describe(
        cls,
        folder: Path,
        *,
        seed: int,
        examples: int,
        f1: list[float],
        settings: dict[str, JsonValue],
        commit: str,
    ) -> Self:
        """Describe the weights in ``folder``; ``f1`` holds one validation score per epoch."""
        return cls(
            seed=seed,
            examples=examples,
            best_epoch=f1.index(max(f1)) + 1,
            f1=f1,
            settings=settings,
            git_commit=commit,
            weights_sha256=_weights_sha256(folder),
        )


def read_summary(folder: Path, settings: dict[str, JsonValue]) -> TrainingSummary:
    """Read a model's summary, refusing one made with other settings or with changed weights."""
    advice = "run eval/scripts/train_embedding.py again"
    try:
        text = (folder / "summary.json").read_text(encoding="utf-8")
        summary = TrainingSummary.model_validate_json(text)
    except (OSError, ValidationError) as error:
        raise ValueError(f"{folder} has no usable training summary; {advice}") from error
    if summary.settings != settings:
        raise ValueError(f"{folder} was trained with other settings; {advice}")
    if summary.weights_sha256 != _weights_sha256(folder):
        raise ValueError(f"the weights in {folder} changed after training; {advice}")
    return summary


def release_gpu_memory() -> None:
    """Free a finished trainer's memory; otherwise scoring spills out of the GPU."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def fine_tune(
    model: str,
    revision: str,
    prefix: str,
    examples: Sequence[TrainingExample],
    config: TrainingConfig,
    seed: int,
    out: Path,
) -> list[Path]:
    """Fine-tune on ``examples`` and return one checkpoint folder per epoch, in order."""
    if any(out.glob("checkpoint-*")):
        raise ValueError(f"{out} still holds checkpoints from an earlier run")
    disable_hub_code()
    try:
        from datasets import Dataset
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )
        from sentence_transformers.losses import OnlineContrastiveLoss
        from transformers import set_seed
    except ImportError as error:
        raise RuntimeError("training needs the ml group: run make setup-ml") from error

    set_seed(seed)
    encoder = SentenceTransformer(model, revision=revision)
    encoder.max_seq_length = config.max_seq_length
    if config.freeze_token_embeddings:
        frozen = [p for name, p in encoder.named_parameters() if "word_embeddings" in name]
        if not frozen:
            raise ValueError(f"no word embeddings found to freeze in {model}")
        for parameter in frozen:
            parameter.requires_grad = False
    data = Dataset.from_dict(
        {
            "left": [prefix + e.left for e in examples],
            "right": [prefix + e.right for e in examples],
            "label": [int(e.is_match) for e in examples],
        }
    )
    arguments = SentenceTransformerTrainingArguments(
        output_dir=str(out),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        fp16=True,
        seed=seed,
        data_seed=seed,
        save_strategy="epoch",
        save_only_model=True,
        logging_steps=50,
        report_to=[],
    )
    SentenceTransformerTrainer(
        model=encoder,
        args=arguments,
        train_dataset=data,
        loss=OnlineContrastiveLoss(encoder, margin=config.margin),
    ).train()
    checkpoints = sorted(out.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    if len(checkpoints) != config.epochs:
        raise RuntimeError(f"expected {config.epochs} checkpoints, found {len(checkpoints)}")
    return checkpoints
