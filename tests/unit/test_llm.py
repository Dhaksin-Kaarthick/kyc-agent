import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, Field

from kyc.common.llm import InvalidOutput, LlmClient, LlmSettings, PromptTooLong

SETTINGS = LlmSettings(context_tokens=1000, max_output_tokens=50, seed=1)


class Risk(BaseModel):
    score: int = Field(ge=0, le=100)


class Server:
    """Answers like the model server, giving the listed replies in order."""

    def __init__(self, *replies: str, tokens: int = 10, finish: str = "stop") -> None:
        self.replies = list(replies)
        self.tokens = tokens
        self.finish = finish
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * self.tokens})
        self.requests.append(body)
        choice = {"message": {"content": self.replies.pop(0)}, "finish_reason": self.finish}
        return httpx.Response(200, json={"choices": [choice]})


@pytest.fixture
def client(tmp_path: Path) -> Callable[..., LlmClient]:
    def build(server: Server, model: str = "m" * 64) -> LlmClient:
        http = httpx.Client(transport=httpx.MockTransport(server), base_url="http://127.0.0.1")
        return LlmClient(http, model_sha256=model, settings=SETTINGS, cache_dir=tmp_path)

    return build


def test_valid_json_is_parsed(client: Callable[..., LlmClient]) -> None:
    server = Server('{"score": 40}')
    assert client(server).complete("p", Risk) == Risk(score=40)
    [request] = server.requests
    assert request["temperature"] == 0
    assert request["response_format"]["json_schema"]["schema"] == Risk.model_json_schema()
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tools" not in request


@pytest.mark.parametrize("bad", ["not json", '{"score": 140}', "{}", ""])
def test_invalid_output_is_retried_once_then_refused(
    client: Callable[..., LlmClient], bad: str
) -> None:
    recovered = Server(bad, '{"score": 7}')
    assert client(recovered).complete("a", Risk).score == 7
    failing = Server(bad, bad, '{"score": 7}')
    with pytest.raises(InvalidOutput):
        client(failing).complete("b", Risk)
    assert len(failing.requests) == 2


def test_the_retry_is_not_the_same_request(client: Callable[..., LlmClient]) -> None:
    server = Server("bad", '{"score": 7}')
    client(server).complete("p", Risk)
    first, second = server.requests
    # The same request at temperature 0 would only repeat the same mistake.
    assert (first["temperature"], first["seed"]) != (second["temperature"], second["seed"])


def test_output_cut_off_by_the_limit_is_invalid(client: Callable[..., LlmClient]) -> None:
    with pytest.raises(InvalidOutput):
        client(Server('{"score": 4}', '{"score": 4}', finish="length")).complete("p", Risk)


def test_repeated_call_uses_the_cache(client: Callable[..., LlmClient]) -> None:
    server = Server('{"score": 40}')
    assert client(server).complete("p", Risk) == client(server).complete("p", Risk)
    assert len(server.requests) == 1


def test_cache_depends_on_prompt_model_and_schema(client: Callable[..., LlmClient]) -> None:
    class Other(BaseModel):
        score: int

    server = Server(*(f'{{"score": {i}}}' for i in range(4)))
    client(server).complete("p", Risk)
    client(server).complete("q", Risk)
    client(server, model="n" * 64).complete("p", Risk)
    client(server).complete("p", Other)
    assert len(server.requests) == 4


def test_failures_are_not_cached(client: Callable[..., LlmClient]) -> None:
    server = Server("bad", "bad", '{"score": 1}')
    with pytest.raises(InvalidOutput):
        client(server).complete("p", Risk)
    assert client(server).complete("p", Risk).score == 1


def test_prompt_that_does_not_fit_is_refused(client: Callable[..., LlmClient]) -> None:
    server = Server('{"score": 1}', tokens=960)
    with pytest.raises(PromptTooLong, match="960"):
        client(server).complete("p", Risk)
    assert server.requests == []


def test_server_error_is_not_an_answer(tmp_path: Path) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(500)), base_url="http://127.0.0.1"
    )
    client = LlmClient(http, model_sha256="m", settings=SETTINGS, cache_dir=tmp_path)
    with pytest.raises(httpx.HTTPStatusError):
        client.complete("p", Risk)
