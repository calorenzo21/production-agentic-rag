"""
A question answered through /stream, as the Answer is generated, against a real PostgreSQL and OpenSearch, both
disposable, with Jina AI and Ollama faked at their HTTP edges. The Papers whose Chunks an Answer is written from are
stored as the Ingestion stores them, then indexed with the indexing module, as the DAG indexes them.
"""

import asyncio
import json
from typing import Any

import pytest
from httpx import AsyncClient, Response
from src.db.interfaces.base import BaseDatabase
from starlette.types import ASGIApp, Message, Scope

from tests.fake_ollama import BreakOff, FakeOllama
from tests.fake_ollama import Failure as OllamaFailure
from tests.papers import content, hold_and_index, paper, words

STREAM = "/api/v1/stream"
ASK = "/api/v1/ask"
# A question asked by words alone, so that the Chunks it matches come back in the order of their BM25 scores.
BY_WORDS_ALONE = {"use_hybrid": False}
# What the API answers when OpenSearch fails the Search, whatever the failure, so that its text never reaches the caller.
SEARCH_UNAVAILABLE = {"detail": "Search service is currently unavailable"}
# What the API answers when Ollama does not answer or fails, whatever the failure, so that its text never reaches the caller.
LLM_UNAVAILABLE = {"detail": "LLM service is currently unavailable"}
# The event that ends a stream that fails once open, whatever the failure, so that its text never reaches the caller.
ANSWER_FAILED = {"error": "Failed to complete the answer"}


def post_scope(path: str) -> Scope:
    """
    A POST request's scope, as uvicorn builds it. Its ASGI version, 2.3, has a server tell the application that a client
    disconnected through http.disconnect only.
    """
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }


def events(response: Response) -> list[dict[str, Any]]:
    """The events of a server-sent event stream, each the JSON its data holds, in the order they came."""
    sent = response.text.split("\n\n")
    # Each event ends with a blank line, so nothing comes after the last.
    assert sent.pop() == "", response.text
    assert all(event.startswith("data: ") for event in sent), response.text
    return [json.loads(event.removeprefix("data: ")) for event in sent]


async def test_the_answer_comes_in_the_course_events_with_its_sources_as_papers_in_the_first(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    ollama.writes("Attention", " weighs each word", " [arXiv:2411.00002].")
    await hold_and_index(
        database,
        paper("2411.00001", **content(("Method", words(300, about="method") + " attention"))),
        # Its one Chunk matches best. The curator holds it at its second Version.
        paper("2411.00002", version=2, **content(("Evaluation", words(300, about="evaluation") + " attention attention"))),
    )

    response = await client.post(STREAM, json={"query": "attention", "top_k": 10, **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    assert events(response) == [
        {
            "sources": [
                {"arxiv_id": "2411.00002", "title": "The title of 2411.00002", "pdf_url": "https://arxiv.org/pdf/2411.00002v2"},
                {"arxiv_id": "2411.00001", "title": "The title of 2411.00001", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"},
            ],
            "chunks_used": 2,
            "search_mode": "bm25",
        },
        {"chunk": "Attention"},
        {"chunk": " weighs each word"},
        {"chunk": " [arXiv:2411.00002]."},
        {"answer": "Attention weighs each word [arXiv:2411.00002].", "done": True},
    ]


async def test_ollama_receives_the_prompt_of_ask_as_free_text_with_the_course_sampling_in_a_context_of_16384_tokens(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        paper("2411.00001", title="Attention in transformers", abstract="Attention weighs words."),
        paper("2411.00002", title="Recurrent networks", abstract="Some attention."),
    )

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})
    await client.post(STREAM, json={"query": "attention", **BY_WORDS_ALONE})

    asked, streamed = ollama.chat_requests
    # The course's system prompt, then the Chunks and the question, as /ask's tests find them.
    assert streamed["messages"] == asked["messages"]
    # Free text, where /ask asks for the course's structured output. The course's temperature and top_p, which Ollama
    # applies only among the options, and the context, fixed, which Ollama would otherwise choose from the memory available.
    assert ("format" in streamed, streamed.get("options")) == (False, {"temperature": 0.7, "top_p": 0.9, "num_ctx": 16384})


async def test_the_stream_is_declared_as_a_server_sent_event_stream(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    response = await client.post(STREAM, json={"query": "attention"})

    # Where the course's declares text/plain, which a client of server-sent events does not read as a stream of them.
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"


async def test_a_question_answers_503_without_the_exceptions_text_when_opensearch_does_not_answer(
    opensearch_down: None, client: AsyncClient, ollama: FakeOllama
) -> None:
    response = await client.post(STREAM, json={"query": "attention"})

    # Where the course's answers 200, with a stream whose one event says that the Search service is unavailable.
    assert (response.status_code, response.json(), ollama.chat_requests) == (503, SEARCH_UNAVAILABLE, [])


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_question_answers_503_without_the_exceptions_text_when_ollama_does_not_answer_or_fails_before_its_first_piece(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.keeps_failing(failure)

    response = await client.post(STREAM, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_a_question_answers_503_without_the_exceptions_text_when_ollama_breaks_off_before_its_first_piece(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.breaks_off(how, after=0)

    response = await client.post(STREAM, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_question_answers_422_naming_a_model_ollama_does_not_have(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.lacks("llama3.2:3b")

    response = await client.post(STREAM, json={"query": "attention", "model": "llama3.2:3b"})

    assert (response.status_code, response.json()) == (422, {"detail": "Ollama does not have the model 'llama3.2:3b'"})


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_when_ollama_breaks_off_mid_stream_the_stream_ends_with_an_error_event_without_the_exceptions_text(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs each word.")
    ollama.breaks_off(how)

    response = await client.post(STREAM, json={"query": "attention"})

    # Opened once the first piece of text came, so 200, and never done.
    assert response.status_code == 200, response.text
    *_, last_piece, error = events(response)
    assert (last_piece, error) == ({"chunk": "Attention"}, ANSWER_FAILED)


async def test_when_no_chunk_matches_a_single_event_carries_the_course_message_without_sources(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Speech recognition for children"))

    response = await client.post(STREAM, json={"query": "photosynthesis", **BY_WORDS_ALONE})

    # The course's message for /stream, which differs from its message for /ask.
    assert events(response) == [{"answer": "No relevant information found.", "sources": [], "done": True}]
    # Without asking any model to write it.
    assert ollama.chat_requests == []


async def test_a_researcher_disconnecting_mid_stream_cancels_the_generation_in_ollama(
    api: ASGIApp, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.stalls()
    # What the researcher's connection brings the API: the question, then their disconnection once the test sends it.
    # The test client cannot disconnect midway, as it waits for a response's whole body, so the test drives the API.
    received: asyncio.Queue[Message] = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": json.dumps({"query": "attention"}).encode(), "more_body": False})
    first_piece_sent = asyncio.Event()

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body" and b'"chunk"' in message["body"]:
            first_piece_sent.set()

    asking = asyncio.ensure_future(api(post_scope(STREAM), received.get, send))
    # Well within the test, as an Ollama that kept generating would stall it.
    async with asyncio.timeout(5):
        await first_piece_sent.wait()
        received.put_nowait({"type": "http.disconnect"})
        await asking

    assert ollama.generations_cancelled == 1
