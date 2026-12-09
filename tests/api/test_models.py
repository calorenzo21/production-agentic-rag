"""
The models a client can offer to write an Answer, listed through /models, with Ollama faked at its HTTP edge. The API
starts against a real PostgreSQL and OpenSearch, both disposable, which the listing never reaches.
"""

from collections.abc import Iterator

import pytest
from httpx import AsyncClient
from src.config import get_settings

from tests.fake_ollama import Failure, FakeOllama

MODELS = "/api/v1/models"
# What the API answers when Ollama does not answer or fails, whatever the failure, so that its text never reaches the caller.
LLM_UNAVAILABLE = {"detail": "LLM service is currently unavailable"}


@pytest.fixture
def ollama_model_without_a_tag(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """
    OLLAMA_MODEL names a model without its tag, which Ollama takes as latest. The API reads the settings once per process,
    so they are read again at its next startup, and again after the test.
    """
    model = "qwen2.5"
    monkeypatch.setenv("OLLAMA_MODEL", model)
    get_settings.cache_clear()
    yield model
    get_settings.cache_clear()


async def test_only_the_models_that_can_write_an_answer_are_listed_so_not_an_embedding_model(
    client: AsyncClient, ollama: FakeOllama
) -> None:
    # As the native Ollama, 0.40.18 on the maintainer's Mac, tells their capabilities.
    ollama.has("llama3.2:1b", "completion", "tools")
    ollama.has("bge-m3:latest", "embedding")
    ollama.has("qwen2.5vl:7b", "completion", "vision")

    response = await client.get(MODELS)

    assert response.status_code == 200, response.text
    assert response.json()["models"] == ["llama3.2:1b", "qwen2.5vl:7b"]


async def test_the_default_is_ollama_model_which_is_listed_when_ollama_has_it(
    ollama_model_named_otherwise: str, client: AsyncClient, ollama: FakeOllama
) -> None:
    ollama.has("llama3.2:1b", "completion", "tools")
    ollama.has(ollama_model_named_otherwise, "completion", "tools")

    response = await client.get(MODELS)

    assert response.json() == {"default": "qwen2.5:7b", "models": ["llama3.2:1b", "qwen2.5:7b"]}


async def test_the_default_is_ollama_model_even_when_ollama_does_not_have_it_which_is_then_not_listed(
    ollama_model_named_otherwise: str, client: AsyncClient, ollama: FakeOllama
) -> None:
    ollama.has("llama3.2:1b", "completion", "tools")

    response = await client.get(MODELS)

    assert response.json() == {"default": "qwen2.5:7b", "models": ["llama3.2:1b"]}


async def test_the_default_without_a_tag_is_named_as_ollama_lists_it_so_that_it_is_found_among_the_models(
    ollama_model_without_a_tag: str, client: AsyncClient, ollama: FakeOllama
) -> None:
    # As Ollama lists a model pulled without its tag.
    ollama.has("qwen2.5:latest", "completion", "tools")

    response = await client.get(MODELS)

    assert response.json() == {"default": "qwen2.5:latest", "models": ["qwen2.5:latest"]}


async def test_a_model_removed_after_ollama_listed_it_is_left_out_rather_than_the_listing_failing(
    client: AsyncClient, ollama: FakeOllama
) -> None:
    ollama.has("llama3.2:1b", "completion", "tools")
    ollama.has("qwen2.5:7b", "completion", "tools")
    ollama.lacks("qwen2.5:7b")

    response = await client.get(MODELS)

    assert (response.status_code, response.json()["models"]) == (200, ["llama3.2:1b"])


@pytest.mark.parametrize("failure", list(Failure), ids=lambda failure: failure.value)
# Whether Ollama fails as it lists its models, or once it has, as each model's capabilities are asked for.
@pytest.mark.parametrize("path", [None, "/api/show"], ids=["on every request", "on showing a model"])
async def test_the_listing_answers_503_without_the_exceptions_text_when_ollama_does_not_answer_or_fails(
    failure: Failure, path: str | None, client: AsyncClient, ollama: FakeOllama
) -> None:
    ollama.has("llama3.2:1b", "completion", "tools")
    ollama.keeps_failing(failure, on=path)

    response = await client.get(MODELS)

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)
