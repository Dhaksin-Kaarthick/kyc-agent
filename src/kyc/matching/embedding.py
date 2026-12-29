"""Match company names by the similarity of their multilingual embeddings."""

import os
import unicodedata
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from kyc.common.models import CompanyRecord
from kyc.matching.base import RecordPair
from kyc.matching.normalise import core_name, normalise_name


class Encoder(Protocol):
    """Turns texts into unit-length vectors, one row each."""

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Encode ``texts`` in order."""
        ...


def usable_names(record: CompanyRecord, *, core: bool = False) -> list[str]:
    """Names in natural form, or normalised without their legal form when ``core`` is set."""
    names = [name for name in record.names if normalise_name(name, transliterate=False)]
    if core:
        return list(dict.fromkeys(core_name(name) for name in names))
    return [" ".join(unicodedata.normalize("NFKC", name).split()) for name in names]


class EmbeddingMatcher:
    """Highest cosine similarity over every pair of names."""

    def __init__(
        self,
        name: str,
        encoder: Encoder,
        weights_sha256: str | None = None,
        *,
        core: bool = False,
    ) -> None:
        self.name = name
        self._core = core
        self.weights_sha256 = weights_sha256
        self._encoder = encoder

    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]:
        """Score each pair; 0.0 when either side has no usable name."""
        sides = [
            (usable_names(left, core=self._core), usable_names(right, core=self._core))
            for left, right in pairs
        ]
        texts = sorted({name for pair in sides for side in pair for name in side})
        if not texts:
            return [0.0] * len(pairs)
        position = {text: i for i, text in enumerate(texts)}
        vectors = self._encoder.encode(texts)

        def score(left: list[str], right: list[str]) -> float:
            if not left or not right:
                return 0.0
            a, b = (vectors[[position[name] for name in side]] for side in (left, right))
            return float(np.clip((a @ b.T).max(), 0.0, 1.0))

        return [score(left, right) for left, right in sides]


def disable_hub_code() -> None:
    """Stop transformers from fetching and running extra compiled code from the Hub.

    It would be an unpinned download, so results could change without any change here.
    Must run before transformers is imported.
    """
    os.environ["USE_HUB_KERNELS"] = "NO"


class _SentenceEncoder:
    def __init__(self, model: str, revision: str | None, prefix: str, batch_size: int) -> None:
        disable_hub_code()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("embedding models need the ml group: run make setup-ml") from error
        self._model = SentenceTransformer(model, revision=revision)
        self._prefix = prefix
        self._batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = self._model.encode(
            [self._prefix + text for text in texts],
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def load_encoder(model: str, revision: str | None, prefix: str, batch_size: int) -> Encoder:
    """Load a sentence-transformers model, on the GPU when there is one."""
    return _SentenceEncoder(model, revision, prefix, batch_size)
