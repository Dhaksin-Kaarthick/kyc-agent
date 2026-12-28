"""A small client for a language model served on this machine.

The model gets no tools. It can only return JSON that fits the requested schema.
"""

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

# Room for the chat template's own tokens, which the prompt count leaves out.
_TEMPLATE_TOKENS = 64
_START_SECONDS = 120.0


class InvalidOutput(ValueError):
    """The model gave no usable answer, twice."""


class PromptTooLong(ValueError):
    """The prompt and its answer do not fit in the model's context."""


class LlmSettings(BaseModel):
    """Everything besides the model and prompt that can change an answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    context_tokens: int
    max_output_tokens: int
    seed: int


def as_data(*, title: str, text: str) -> str:
    """Wrap an article so the prompt can tell it apart from instructions."""

    def safe(value: str) -> str:
        # Chat models read tokens such as <|im_end|> as control signals, even inside a message.
        value = re.sub(r"<\s*\|", "(", re.sub(r"\|\s*>", ")", value))
        return re.sub(r"<(?=\s*/?\s*article)", "(", value, flags=re.IGNORECASE)

    return f"<article>\nTitle: {safe(title)}\n{safe(text)}\n</article>"


class LlmClient:
    """Asks a served model for schema-valid JSON and remembers valid answers."""

    def __init__(
        self, http: httpx.Client, *, model_sha256: str, settings: LlmSettings, cache_dir: Path
    ) -> None:
        self._http = http
        self._model = model_sha256
        self._settings = settings
        self._cache = cache_dir / model_sha256[:12]

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = self._http.post(path, json=body)
        response.raise_for_status()
        return dict(response.json())

    def _check_length(self, prompt: str) -> None:
        tokens = len(self._post("/tokenize", {"content": prompt})["tokens"])
        limit = self._settings.context_tokens - self._settings.max_output_tokens - _TEMPLATE_TOKENS
        if tokens > limit:
            raise PromptTooLong(f"the prompt has {tokens} tokens; at most {limit} fit")

    def _ask(self, prompt: str, schema: dict[str, Any], attempt: int) -> str:
        reply = self._post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                # A second try at temperature 0 would repeat the first, so it varies slightly.
                "temperature": 0.3 if attempt else 0,
                "seed": self._settings.seed + attempt,
                "max_tokens": self._settings.max_output_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
                "chat_template_kwargs": {"enable_thinking": False},
                # Reusing an earlier prompt's state can change the last digits of a result.
                "cache_prompt": False,
            },
        )
        [choice] = reply["choices"]
        return "" if choice["finish_reason"] == "length" else choice["message"]["content"] or ""

    def complete[T: BaseModel](self, prompt: str, schema: type[T]) -> T:
        """Answer ``prompt`` as a ``schema`` object. Raises rather than inventing a default."""
        shape = schema.model_json_schema()
        key = json.dumps([self._model, prompt, shape, self._settings.model_dump()], sort_keys=True)
        path = self._cache / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if path.exists():
            return schema.model_validate_json(path.read_text(encoding="utf-8"))
        self._check_length(prompt)
        error: ValidationError | None = None
        for attempt in range(2):
            try:
                answer = schema.model_validate_json(self._ask(prompt, shape, attempt))
            except ValidationError as problem:
                error = problem
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(answer.model_dump_json(), encoding="utf-8")
            return answer
        raise InvalidOutput("the model gave no valid answer in two tries") from error


def _verify(path: Path, sha256: str) -> None:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != sha256:
            raise ValueError(f"checksum mismatch for {path.name}; delete it and download again")


@contextmanager
def serve(
    executable: Path,
    model: Path,
    sha256: str,
    *,
    settings: LlmSettings,
    cache_dir: Path,
    log: Path,
    port: int,
) -> Iterator[LlmClient]:  # pragma: no cover - needs the model program and a GPU
    """Run the pinned model on this machine only, and stop it afterwards."""
    _verify(model, sha256)
    command = [str(executable), "--model", str(model), "--host", "127.0.0.1", "--port", str(port)]
    command += ["--ctx-size", str(settings.context_tokens), "--gpu-layers", "all"]
    command += ["--parallel", "1", "--offline", "--no-ui", "--no-slots"]
    # By default the server keeps up to 8 GB of old prompts in main memory. We never reuse them.
    command += ["--cache-ram", "0"]
    # A second barrier behind as_data(): user text is never parsed for control tokens.
    command += ["--no-chat-input-special"]
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("w", encoding="utf-8") as output,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300.0) as http,
    ):
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + _START_SECONDS
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"the model server did not start; see {log}")
                try:
                    if http.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.5)
            yield LlmClient(http, model_sha256=sha256, settings=settings, cache_dir=cache_dir)
        finally:
            process.terminate()
            process.wait(timeout=30)
