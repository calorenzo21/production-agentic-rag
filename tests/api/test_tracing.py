"""
Each question to /ask, /stream and the agent's /ask-agentic and /stream-agentic traced in Langfuse, through the API,
against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina AI, Ollama and Langfuse faked at their HTTP
edges. The SDK sends the spans from its own thread, so each test reads what the fake Langfuse received once the API has
stopped, which sends the spans still pending. The Papers whose Chunks an Answer is written from are stored as the
Ingestion stores them, then indexed with the indexing module, as the DAG indexes them, once the API has created the Index
at startup.
"""

import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from opensearchpy import OpenSearch
from redis import Redis
from src import main
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase

from tests.api.streaming import STREAM, events, leaving_after_the_first_piece
from tests.api.test_ask_agentic import (
    ASK_AGENTIC,
    BY_WORDS_ALONE,
    IN_SCOPE,
    NO_RELEVANT_PAPERS_ANSWER,
    OUT_OF_SCOPE,
    STEPS,
    SUITABLE,
    UNSUITABLE,
    ask_the_agent_first,
    continuing,
    hold_two_papers,
    out_of_scope_answer,
    rephrased,
)
from tests.api.test_stream_agentic import STREAM_AGENTIC
from tests.fake_jina import Failure as JinaFailure
from tests.fake_jina import FakeJina
from tests.fake_langfuse import Failure as LangfuseFailure
from tests.fake_langfuse import FakeLangfuse, Trace
from tests.fake_ollama import BreakOff, FakeOllama
from tests.fake_ollama import Failure as OllamaFailure
from tests.papers import content, hold_and_index, paper, words

ASK = "/api/v1/ask"
# The two endpoints a question is asked through, whose traces are alike.
BOTH_ENDPOINTS = pytest.mark.parametrize("endpoint", [ASK, STREAM], ids=["ask", "stream"])

# Settings other than the defaults, as a question asks for them, so that a trace's metadata shows the ones asked for.
SETTINGS = {"model": "llama3.2:3b", "top_k": 5, "categories": ["cs.AI"]}
# The same, as a trace's metadata holds them, with use_hybrid, which the question leaves as it is by default. Each as the
# JSON value it was, which the SDK encodes it as and Langfuse decodes.
SETTINGS_METADATA = {"model": "llama3.2:3b", "top_k": 5, "use_hybrid": True, "categories": ["cs.AI"]}

StartedAPI = Callable[[], AbstractAsyncContextManager[AsyncClient]]


@pytest.fixture
def started_api(database: BaseDatabase, opensearch: OpenSearch, redis: Redis, tracing: FakeLangfuse) -> StartedAPI:
    """
    The API, with tracing on, which the test starts, with a client for it, once the disposable PostgreSQL, OpenSearch and
    Redis are set up. Once the test's block ends, the API stops, which sends the fake Langfuse the traces still pending.
    """

    @asynccontextmanager
    async def started() -> AsyncIterator[AsyncClient]:
        async with (
            LifespanManager(main.app) as manager,
            AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client,
        ):
            yield client

    return started


async def response_to(client: AsyncClient, endpoint: str, question: dict[str, Any]) -> dict[str, Any]:
    """
    The response to a question asked through the endpoint, as /ask gives it: /ask's or /ask-agentic's, or the fields of
    /stream's or /stream-agentic's events, which are /ask's, but for the pieces of text and the agent's steps.
    """
    response = await client.post(endpoint, json=question)
    assert response.status_code == 200, response.text
    if endpoint not in {STREAM, STREAM_AGENTIC}:
        body: dict[str, Any] = response.json()
        return body
    merged = {key: value for event in events(response) if "step" not in event for key, value in event.items()}
    return {key: value for key, value in merged.items() if key not in {"chunk", "done"}}


def sessions(trace: Trace) -> set[str | None]:
    """The sessions the spans of the trace carry, its root's included."""
    return {span.session_id for span in trace.spans}


@BOTH_ENDPOINTS
async def test_each_question_is_a_trace_of_its_own_whose_session_is_its_conversation_without_a_user(
    endpoint: str, started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        first = await response_to(client, endpoint, {"query": "What is attention?"})
        conversation = {"conversation_id": first["conversation_id"]}
        await response_to(client, endpoint, {"query": "What does it cost?", **conversation})
        another = await response_to(client, endpoint, {"query": "What are transformers?"})

    assert [(trace.name, trace.input, trace.session_id, trace.user_id) for trace in tracing.traces] == [
        ("rag_request", {"query": "What is attention?"}, first["conversation_id"], None),
        # The follow-up's, in the session of the Conversation it continues.
        ("rag_request", {"query": "What does it cost?"}, first["conversation_id"], None),
        ("rag_request", {"query": "What are transformers?"}, another["conversation_id"], None),
    ]
    # Every span of a question carries its session, as Langfuse copies nothing from a trace to its spans, those /stream
    # starts once it is open included.
    assert [sessions(trace) for trace in tracing.traces] == [
        {first["conversation_id"]},
        {first["conversation_id"]},
        {another["conversation_id"]},
    ]


@BOTH_ENDPOINTS
async def test_a_written_answer_is_its_traces_output_with_the_settings_asked_for_on_every_span_and_the_search_mode_on_its_root(
    endpoint: str,
    started_api: StartedAPI,
    database: BaseDatabase,
    jina: FakeJina,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    # In pieces, as /stream sends them, which its trace's output holds whole.
    ollama.writes("Attention", " weighs words", " [arXiv:2411.00001].")

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        # So that the Search that ran, by words alone, is not the one asked for.
        jina.keeps_failing(JinaFailure.SERVER_ERROR)
        await response_to(client, endpoint, {"query": "What is attention?", **SETTINGS})

    [trace] = tracing.traces
    # The Search that ran, and whether the Answer came from the cache, known once the trace has begun, in its root span's
    # metadata.
    assert ({**trace.output, "total_duration_seconds": None}, trace.root.metadata) == (
        {
            "answer": "Attention weighs words [arXiv:2411.00001].",
            "total_duration_seconds": None,
            "response_length": len("Attention weighs words [arXiv:2411.00001]."),
        },
        {"search_mode": "bm25", "cache_hit": False},
    )
    # The settings asked for, set as the trace begins, in its metadata, which every span of it carries, those /stream
    # starts once it is open included.
    assert [span.trace_metadata for span in trace.spans] == [SETTINGS_METADATA] * len(trace.spans)


async def test_a_question_without_categories_carries_the_other_settings_alone_and_langfuse_warns_of_nothing(
    started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse, caplog: pytest.LogCaptureFixture
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await response_to(client, ASK, {"query": "What is attention?", "model": "llama3.2:3b", "top_k": 5})

    [trace] = tracing.traces
    # None, for every Category, which the SDK would drop from the metadata with a warning.
    assert trace.metadata == {"model": "llama3.2:3b", "top_k": 5, "use_hybrid": True}
    warnings = [record.getMessage() for record in caplog.records if record.name.startswith("langfuse")]
    assert warnings == []


def steps(trace: Trace) -> list[tuple[str | None, str]]:
    """
    Each of the trace's observations but its root, in the order they began: its type, such as span, and its name. The SDK
    sends each once it has ended.
    """
    return [(observation.type, observation.name) for observation in trace.observations]


def errors(trace: Trace) -> list[tuple[str, str | None]]:
    """The level and the message of each of the trace's observations that has a level, as a failure's event has."""
    return [(observation.level, observation.status_message) for observation in trace.observations if observation.level]


@BOTH_ENDPOINTS
async def test_a_first_questions_trace_holds_a_span_for_each_step_and_its_answer_as_a_generation(
    endpoint: str, started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await response_to(client, endpoint, {"query": "What is attention?"})

    [trace] = tracing.traces
    # The course's, but the save, without the history or the rewrite, as it starts its Conversation.
    assert steps(trace) == [
        ("span", "query_embedding"),
        ("span", "search_retrieval"),
        ("span", "prompt_construction"),
        ("generation", "llm_generation"),
        ("span", "answer_save"),
    ]


@BOTH_ENDPOINTS
async def test_a_follow_ups_trace_begins_with_the_history_then_its_rewrite_as_a_generation(
    endpoint: str, started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        first = await response_to(client, endpoint, {"query": "What is attention?"})
        follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"]}
        await response_to(client, endpoint, {**follow_up, "use_hybrid": False})

    _, trace = tracing.traces
    # Without the embedding, as it was searched by words alone.
    assert steps(trace) == [
        ("span", "conversation_history"),
        ("generation", "query_rewrite"),
        ("span", "search_retrieval"),
        ("span", "prompt_construction"),
        ("generation", "llm_generation"),
        ("span", "answer_save"),
    ]


@BOTH_ENDPOINTS
async def test_the_answer_when_no_chunk_matches_is_its_traces_output_without_a_prompt_or_a_generation(
    endpoint: str, started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await response_to(client, endpoint, {"query": "photosynthesis", "use_hybrid": False})

    [trace] = tracing.traces
    assert (trace.output["answer"], steps(trace)) == (
        "I couldn't find any relevant information in the papers to answer your question.",
        [("span", "search_retrieval"), ("span", "answer_save")],
    )


@BOTH_ENDPOINTS
async def test_a_hit_is_marked_on_its_traces_root_with_its_answer_as_output_and_the_save_as_its_one_step(
    endpoint: str, started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes("Attention weighs words [arXiv:2411.00001].")

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await response_to(client, endpoint, {"query": "What is attention?"})
        again = await response_to(client, endpoint, {"query": "What is attention?"})

    written, hit = tracing.traces
    # Without an embedding, a Search or a generation, in the session of the Conversation it starts, marked in its root
    # span's metadata.
    assert (hit.session_id, hit.output["answer"], hit.root.metadata, steps(hit)) == (
        again["conversation_id"],
        "Attention weighs words [arXiv:2411.00001].",
        {"search_mode": "hybrid", "cache_hit": True},
        [("span", "answer_save")],
    )
    assert written.root.metadata["cache_hit"] is False


@BOTH_ENDPOINTS
async def test_the_rewrite_and_the_answer_are_generations_with_their_model_the_messages_sent_the_text_and_the_tokens(
    endpoint: str, started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        first = await response_to(client, endpoint, {"query": "What is attention?"})
        ollama.writes_next("What does attention cost?")
        # In pieces, as /stream sends them, which its generation holds whole.
        ollama.writes("It scales", " quadratically", " [arXiv:2411.00001].")
        # The tokens the model reads and writes for the rewrite, then for the Answer, which a stream's last piece reports.
        ollama.counts_tokens_next((310, 12), (1650, 96))
        follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"], "model": "llama3.2:3b"}
        await response_to(client, endpoint, follow_up)

    _, trace = tracing.traces
    rewrite, answer = [observation for observation in trace.observations if observation.type == "generation"]
    # As Ollama received them, the Answer's with the Chunks.
    asked_to_rewrite, asked_to_answer = ollama.chat_requests[-2:]
    assert (rewrite.name, rewrite.model, rewrite.input, rewrite.output, rewrite.usage) == (
        "query_rewrite",
        "llama3.2:3b",
        asked_to_rewrite["messages"],
        "What does attention cost?",
        {"input": 310, "output": 12},
    )
    assert (answer.name, answer.model, answer.input, answer.output, answer.usage) == (
        "llm_generation",
        "llama3.2:3b",
        asked_to_answer["messages"],
        "It scales quadratically [arXiv:2411.00001].",
        {"input": 1650, "output": 96},
    )


async def test_an_embedding_that_jina_fails_is_recorded_as_failed_before_the_search_by_words_alone(
    started_api: StartedAPI, database: BaseDatabase, jina: FakeJina, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        jina.keeps_failing(JinaFailure.SERVER_ERROR)
        response = await client.post(ASK, json={"query": "What is attention?"})

    [trace] = tracing.traces
    embedding, search, *_ = trace.observations
    # At the warning level, as the question goes on without it.
    assert (response.status_code, embedding.name, embedding.output["success"], embedding.level, search.name) == (
        200,
        "query_embedding",
        False,
        "WARNING",
        "search_retrieval",
    )


async def test_the_search_is_recorded_with_the_chunks_it_returned_their_papers_in_order_and_how_many_chunks_matched(
    started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(
            database,
            # Two Chunks that match, one per section, neither as well as the second Paper's.
            paper(
                "2411.00001",
                **content(
                    ("Method", words(300, about="method") + " attention"),
                    ("Results", words(300, about="result") + " attention attention"),
                ),
            ),
            # Its one Chunk matches best of all.
            paper("2411.00002", **content(("Evaluation", words(300, about="evaluation") + " attention attention attention"))),
        )
        await client.post(ASK, json={"query": "attention", "top_k": 2, "use_hybrid": False})

    [trace] = tracing.traces
    [search] = [observation for observation in trace.observations if observation.name == "search_retrieval"]
    assert (search.input, search.output) == (
        {"query": "attention", "top_k": 2},
        # The two best of the three Chunks that matched, the Papers' arXiv IDs in the order of their best Chunks.
        {"chunks_returned": 2, "unique_papers": 2, "total_hits": 3, "arxiv_ids": ["2411.00002", "2411.00001"]},
    )


@pytest.mark.parametrize(
    ("question", "ollama_fails", "status", "detail"),
    [
        pytest.param(
            {"conversation_id": str(uuid.uuid4())}, lambda ollama: None, 404, "Conversation not found", id="404 Conversation"
        ),
        pytest.param(
            {"model": "llama3.2:3b"},
            lambda ollama: ollama.lacks("llama3.2:3b"),
            422,
            "Ollama does not have the model 'llama3.2:3b'",
            id="422 model",
        ),
        pytest.param(
            {},
            lambda ollama: ollama.keeps_failing(OllamaFailure.SERVER_ERROR),
            503,
            "LLM service is currently unavailable",
            id="503 Ollama",
        ),
    ],
)
# Through /stream, each fails before the stream opens.
@BOTH_ENDPOINTS
async def test_a_failed_question_keeps_its_status_and_message_and_ends_its_trace_as_an_error_with_them(
    endpoint: str,
    question: dict[str, str],
    ollama_fails: Callable[[FakeOllama], None],
    status: int,
    detail: str,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        ollama_fails(ollama)
        response = await client.post(endpoint, json={"query": "What is attention?", **question})

    [trace] = tracing.traces
    assert (response.status_code, response.json(), trace.output, errors(trace)) == (
        status,
        {"detail": detail},
        {"error": f"{status}: {detail}"},
        [("ERROR", f"{status}: {detail}")],
    )


async def test_a_stream_that_ends_with_an_error_event_ends_its_trace_as_an_error_with_that_events_message(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes("Attention", " weighs each word.")
    # Once the stream is open, after its first piece.
    ollama.breaks_off(BreakOff.REPORTS_AN_ERROR)

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        response = await client.post(STREAM, json={"query": "What is attention?"})

    [trace] = tracing.traces
    *_, error = events(response)
    assert (error, trace.output, errors(trace)) == (
        {"error": "Failed to complete the answer"},
        {"error": "Failed to complete the answer"},
        [("ERROR", "Failed to complete the answer")],
    )
    # The Answer's generation ended with the stream, and nothing was saved.
    assert steps(trace)[:4] == [
        ("span", "query_embedding"),
        ("span", "search_retrieval"),
        ("span", "prompt_construction"),
        ("generation", "llm_generation"),
    ]
    assert "answer_save" not in [name for _, name in steps(trace)]


async def test_a_researcher_disconnecting_mid_stream_ends_its_trace_as_an_error_with_a_message(
    database: BaseDatabase, opensearch: OpenSearch, redis: Redis, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.stalls()

    # Driven through ASGI, as the test client cannot disconnect midway.
    async with LifespanManager(main.app) as manager:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await leaving_after_the_first_piece(manager.app, {"query": "What is attention?"})

    [trace] = tracing.traces
    disconnected = "The researcher disconnected before the Answer was done"
    assert (trace.output, errors(trace)) == ({"error": disconnected}, [("ERROR", disconnected)])
    # The Answer's generation ended with the stream, and nothing was saved.
    assert ("generation", "llm_generation") in steps(trace)
    assert "answer_save" not in [name for _, name in steps(trace)]


async def test_a_question_that_fails_after_its_search_keeps_the_settings_and_the_search_mode_in_its_trace(
    started_api: StartedAPI, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        # So that the Search that ran, by words alone, is not the one asked for.
        jina.keeps_failing(JinaFailure.SERVER_ERROR)
        ollama.keeps_failing(OllamaFailure.SERVER_ERROR)
        response = await client.post(ASK, json={"query": "What is attention?", **SETTINGS})

    [trace] = tracing.traces
    assert (response.status_code, trace.metadata, trace.root.metadata) == (503, SETTINGS_METADATA, {"search_mode": "bm25"})


# Apart from the one above, as OpenSearch is down before the API starts, where Jina and Ollama fail once a Paper is indexed.
async def test_a_question_whose_search_fails_keeps_the_settings_and_the_search_mode_it_ran_with_in_its_trace(
    opensearch_down: None, started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        response = await client.post(ASK, json={"query": "What is attention?", **SETTINGS})

    [trace] = tracing.traces
    assert (response.status_code, trace.metadata, trace.root.metadata) == (503, SETTINGS_METADATA, {"search_mode": "hybrid"})


@pytest.mark.parametrize("failure", list(LangfuseFailure), ids=lambda failure: failure.value)
async def test_when_langfuse_does_not_answer_or_fails_each_question_keeps_its_answer_and_its_status(
    failure: LangfuseFailure,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A second for each export, so that the API stops within the 5 seconds the test waits for, where the SDK would wait
    # 30 for an export Langfuse does not answer, and retry one it refuses for as long. The API reads the settings again
    # at its next startup, and again after the test.
    monkeypatch.setenv("LANGFUSE__TIMEOUT", "1")
    get_settings.cache_clear()
    tracing.keeps_failing(failure)

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        asked = time.monotonic()
        answered = await client.post(ASK, json={"query": "What is attention?"})
        not_found = await client.post(ASK, json={"query": "What is attention?", "conversation_id": str(uuid.uuid4())})
        both_answered_after = time.monotonic() - asked

    assert (answered.status_code, answered.json()["answer"], not_found.status_code, not_found.json()) == (
        200,
        ollama.answer,
        404,
        {"detail": "Conversation not found"},
    )
    # Langfuse received nothing, and neither question waited for it, which the SDK gives up on after a second.
    assert (tracing.traces, both_answered_after < 1) == ([], True)


@pytest.mark.parametrize("failure", list(LangfuseFailure), ids=lambda failure: failure.value)
async def test_when_langfuse_does_not_answer_or_fails_each_stream_keeps_its_events_and_each_failure_its_status(
    failure: LangfuseFailure,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A second for each export, so that the API stops within the 5 seconds the test waits for, where the SDK would wait
    # 30 for an export Langfuse does not answer, and retry one it refuses for as long. The API reads the settings again
    # at its next startup, and again after the test.
    monkeypatch.setenv("LANGFUSE__TIMEOUT", "1")
    get_settings.cache_clear()
    tracing.keeps_failing(failure)
    ollama.writes("Attention", " weighs words", " [arXiv:2411.00001].")

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        asked = time.monotonic()
        streamed = await client.post(STREAM, json={"query": "What is attention?", "use_hybrid": False})
        not_found = await client.post(STREAM, json={"query": "What is attention?", "conversation_id": str(uuid.uuid4())})
        both_answered_after = time.monotonic() - asked

    first, *rest = events(streamed)
    # A new Conversation's, as the question gave none.
    first.pop("conversation_id")
    assert (streamed.status_code, first, rest) == (
        200,
        {
            "sources": [
                {"arxiv_id": "2411.00001", "title": "Attention in transformers", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"}
            ],
            "chunks_used": 1,
            "search_mode": "bm25",
            "search_query": "What is attention?",
        },
        [
            {"chunk": "Attention"},
            {"chunk": " weighs words"},
            {"chunk": " [arXiv:2411.00001]."},
            {"answer": "Attention weighs words [arXiv:2411.00001].", "done": True},
        ],
    )
    assert (not_found.status_code, not_found.json()) == (404, {"detail": "Conversation not found"})
    # Langfuse received nothing, and neither question waited for it, which the SDK gives up on after a second.
    assert (tracing.traces, both_answered_after < 1) == ([], True)


@BOTH_ENDPOINTS
async def test_a_question_keeps_its_503_when_opensearch_does_not_answer_and_ends_its_trace_as_an_error_with_it(
    endpoint: str, opensearch_down: None, started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        response = await client.post(endpoint, json={"query": "What is attention?"})

    [trace] = tracing.traces
    assert (response.status_code, errors(trace)) == (503, [("ERROR", "503: Search service is currently unavailable")])


async def test_each_question_to_the_agent_is_a_trace_of_its_own_in_its_conversations_session_whose_id_it_returns(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        first = await ask_the_agent_first(client, ollama, "attention")
        ollama.writes_next("What does attention cost?", IN_SCOPE, SUITABLE)
        follow_up = {"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE}
        continued = await response_to(client, ASK_AGENTIC, follow_up)
        another = await ask_the_agent_first(client, ollama, "speech recognition")

    # The course's agent's trace name, without a user.
    assert [(trace.id, trace.name, trace.input, trace.session_id, trace.user_id) for trace in tracing.traces] == [
        (first["trace_id"], "agentic_rag_request", {"query": "attention"}, first["conversation_id"], None),
        # The follow-up's, in the session of the Conversation it continues.
        (continued["trace_id"], "agentic_rag_request", {"query": "What does it cost?"}, first["conversation_id"], None),
        (another["trace_id"], "agentic_rag_request", {"query": "speech recognition"}, another["conversation_id"], None),
    ]
    # Every span of a question carries its session, as Langfuse copies nothing from a trace to its spans.
    assert [sessions(trace) for trace in tracing.traces] == [
        {first["conversation_id"]},
        {first["conversation_id"]},
        {another["conversation_id"]},
    ]


async def test_the_agents_trace_holds_a_generation_for_each_judgement_and_the_answer_and_a_span_for_each_other_step(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        ollama.writes_next(IN_SCOPE, SUITABLE)
        # By words and meaning, so that the Search begins with the embedding.
        await response_to(client, ASK_AGENTIC, {"query": "attention"})

    [trace] = tracing.traces
    # The scope judgement and the judgement of the Chunks under the course's agent's names, the other steps under /ask's,
    # without the history, as the question starts its Conversation.
    assert steps(trace) == [
        ("generation", "guardrail_validation"),
        ("span", "query_embedding"),
        ("span", "search_retrieval"),
        ("generation", "document_grading"),
        ("span", "prompt_construction"),
        ("generation", "llm_generation"),
        ("span", "answer_save"),
    ]


async def test_a_follow_ups_trace_holds_the_history_its_standalone_question_and_each_search_with_the_chunks_it_found(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        first = await ask_the_agent_first(client, ollama, "attention")
        ollama.writes_next("What does attention cost?", IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)
        await response_to(client, ASK_AGENTIC, {"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})

    _, trace = tracing.traces
    # Without the embeddings, as it was searched by words alone.
    assert steps(trace) == [
        ("span", "conversation_history"),
        ("generation", "query_rewrite"),
        ("generation", "guardrail_validation"),
        ("span", "search_retrieval"),
        ("generation", "document_grading"),
        ("generation", "query_rewriting"),
        ("span", "search_retrieval"),
        ("generation", "document_grading"),
        ("span", "prompt_construction"),
        ("generation", "llm_generation"),
        ("span", "answer_save"),
    ]
    # Each Search, for the Standalone question, then for the Rephrased question, with the Chunks and Papers it found.
    assert [(search.input, search.output) for search in trace.observations if search.name == "search_retrieval"] == [
        (
            {"query": "What does attention cost?", "top_k": 3},
            {"chunks_returned": 1, "unique_papers": 1, "total_hits": 1, "arxiv_ids": ["2411.00001"]},
        ),
        (
            {"query": "speech recognition", "top_k": 3},
            {"chunks_returned": 1, "unique_papers": 1, "total_hits": 1, "arxiv_ids": ["2411.00002"]},
        ),
    ]


async def test_each_of_the_agents_generations_has_its_model_the_messages_sent_what_the_model_wrote_and_the_tokens(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        first = await ask_the_agent_first(client, ollama, "attention")
        ollama.writes_next("What does attention cost?", IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)
        ollama.writes("Children's speech is recognised [arXiv:2411.00002].")
        # The tokens the model reads and writes for each request, in order.
        ollama.counts_tokens_next((310, 12), (420, 31), (650, 44), (380, 27), (640, 39), (1650, 96))
        follow_up = {"query": "What does it cost?", **continuing(first), "model": "llama3.2:3b", **BY_WORDS_ALONE}
        await response_to(client, ASK_AGENTIC, follow_up)

    _, trace = tracing.traces
    generations = [observation for observation in trace.observations if observation.type == "generation"]
    # As Ollama received them, after the first question's three.
    sent = [request["messages"] for request in ollama.chat_requests[3:]]
    assert [(generation.name, generation.model, generation.input) for generation in generations] == [
        ("query_rewrite", "llama3.2:3b", sent[0]),
        ("guardrail_validation", "llama3.2:3b", sent[1]),
        ("document_grading", "llama3.2:3b", sent[2]),
        ("query_rewriting", "llama3.2:3b", sent[3]),
        ("document_grading", "llama3.2:3b", sent[4]),
        ("llm_generation", "llama3.2:3b", sent[5]),
    ]
    # The Standalone question and the Answer as text, and each judgement and the Rephrased question as the structured
    # output the model wrote, the scope judgement's with its score.
    assert [(generation.output, generation.usage) for generation in generations] == [
        ("What does attention cost?", {"input": 310, "output": 12}),
        (IN_SCOPE, {"input": 420, "output": 31}),
        (UNSUITABLE, {"input": 650, "output": 44}),
        (rephrased("speech recognition"), {"input": 380, "output": 27}),
        (SUITABLE, {"input": 640, "output": 39}),
        ("Children's speech is recognised [arXiv:2411.00002].", {"input": 1650, "output": 96}),
    ]


@pytest.mark.parametrize(
    ("judgements", "refusal", "metadata", "refused_after"),
    [
        # No Search ran, so none is on its root.
        ((OUT_OF_SCOPE,), out_of_scope_answer("photosynthesis"), {}, [("generation", "guardrail_validation")]),
        # The last Search's.
        (
            (IN_SCOPE, rephrased("photosynthesis in plants")),
            NO_RELEVANT_PAPERS_ANSWER,
            {"search_mode": "bm25"},
            [
                ("generation", "guardrail_validation"),
                ("span", "search_retrieval"),
                ("generation", "query_rewriting"),
                ("span", "search_retrieval"),
            ],
        ),
    ],
    ids=["out of scope", "no relevant papers"],
)
async def test_a_refusal_is_its_traces_output_without_a_prompt_or_an_answers_generation(
    judgements: tuple[dict[str, Any], ...],
    refusal: str,
    metadata: dict[str, str],
    refused_after: list[tuple[str, str]],
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    ollama.writes_next(*judgements)

    async with started_api() as client:
        await hold_two_papers(database)
        await response_to(client, ASK_AGENTIC, {"query": "photosynthesis", **BY_WORDS_ALONE})

    [trace] = tracing.traces
    # The Searches found no Chunk, so no model judged them.
    assert (trace.output["answer"], trace.root.metadata, steps(trace)) == (
        refusal,
        metadata,
        [*refused_after, ("span", "answer_save")],
    )


async def test_the_agents_trace_carries_the_settings_asked_for_on_every_span_and_the_search_that_ran_on_its_root(
    started_api: StartedAPI, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes_next(IN_SCOPE, SUITABLE)

    async with started_api() as client:
        await hold_two_papers(database)
        # So that the Search that ran, by words alone, is not the one asked for.
        jina.keeps_failing(JinaFailure.SERVER_ERROR)
        await response_to(client, ASK_AGENTIC, {"query": "attention", **SETTINGS})

    [trace] = tracing.traces
    assert (trace.root.metadata, [span.trace_metadata for span in trace.spans]) == (
        {"search_mode": "bm25"},
        [SETTINGS_METADATA] * len(trace.spans),
    )


@pytest.mark.parametrize("step", list(STEPS))
async def test_a_question_ollama_fails_at_any_of_the_agents_steps_ends_its_trace_as_an_error_with_its_status_and_message(
    step: str, started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    judgements, answered = STEPS[step]
    ollama.writes_next(*judgements)
    ollama.fails_next(*[None] * answered, OllamaFailure.SERVER_ERROR)

    async with started_api() as client:
        await hold_two_papers(database)
        response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    [trace] = tracing.traces
    failed = "503: LLM service is currently unavailable"
    assert (response.status_code, trace.output, errors(trace)) == (503, {"error": failed}, [("ERROR", failed)])
    assert "answer_save" not in [name for _, name in steps(trace)]


@pytest.mark.parametrize(
    ("question", "fails", "status", "detail"),
    [
        pytest.param(
            {"conversation_id": str(uuid.uuid4())}, lambda ollama: None, 404, "Conversation not found", id="404 Conversation"
        ),
        pytest.param(
            {"model": "llama3.2:3b"},
            lambda ollama: ollama.lacks("llama3.2:3b"),
            422,
            "Ollama does not have the model 'llama3.2:3b'",
            id="422 model",
        ),
        pytest.param(
            {},
            lambda ollama: ollama.writes_next({"score": 150, "reason": "Beyond the scale."}),
            503,
            "LLM service is currently unavailable",
            id="503 unusable judgement",
        ),
    ],
)
async def test_a_question_the_agent_fails_keeps_its_status_and_message_and_ends_its_trace_as_an_error_with_them(
    question: dict[str, str],
    fails: Callable[[FakeOllama], None],
    status: int,
    detail: str,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        fails(ollama)
        response = await client.post(ASK_AGENTIC, json={"query": "attention", **question})

    [trace] = tracing.traces
    assert (response.status_code, response.json(), trace.output, errors(trace)) == (
        status,
        {"detail": detail},
        {"error": f"{status}: {detail}"},
        [("ERROR", f"{status}: {detail}")],
    )


async def test_a_follow_up_whose_standalone_question_ollama_fails_ends_its_trace_as_an_error_with_its_status_and_message(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        first = await ask_the_agent_first(client, ollama, "attention")
        ollama.fails_next(OllamaFailure.SERVER_ERROR)
        response = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", **continuing(first)})

    _, trace = tracing.traces
    failed = "503: LLM service is currently unavailable"
    assert (response.status_code, trace.output, errors(trace)) == (503, {"error": failed}, [("ERROR", failed)])


async def test_a_question_the_agent_fails_to_save_keeps_its_500_and_ends_its_trace_as_an_error_with_it(
    postgresql_refusing_answers: None, started_api: StartedAPI, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    # Refused, so that its Answer reaches the saving without a Search.
    ollama.writes_next(OUT_OF_SCOPE)

    async with started_api() as client:
        response = await client.post(ASK_AGENTIC, json={"query": "How do I bake bread?"})

    [trace] = tracing.traces
    failed = "500: Failed to process question"
    assert (response.status_code, trace.output, errors(trace)) == (500, {"error": failed}, [("ERROR", failed)])


async def test_a_question_the_agent_searches_keeps_its_503_when_opensearch_does_not_answer_and_ends_its_trace_with_it(
    opensearch_down: None, started_api: StartedAPI, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes_next(IN_SCOPE)

    async with started_api() as client:
        response = await client.post(ASK_AGENTIC, json={"query": "attention"})

    [trace] = tracing.traces
    failed = "503: Search service is currently unavailable"
    # With the search_mode the failed Search ran with.
    assert (response.status_code, errors(trace), trace.root.metadata) == (
        503,
        [("ERROR", failed)],
        {"search_mode": "hybrid"},
    )


async def test_with_tracing_off_the_agents_answer_has_no_trace_id(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)

    answer = await ask_the_agent_first(client, ollama, "attention")

    assert answer["trace_id"] is None


@pytest.mark.parametrize("failure", list(LangfuseFailure), ids=lambda failure: failure.value)
async def test_when_langfuse_does_not_answer_or_fails_each_question_to_the_agent_keeps_its_answer_and_its_status(
    failure: LangfuseFailure,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A second for each export, so that the API stops within the 5 seconds the test waits for, where the SDK would wait
    # 30 for an export Langfuse does not answer, and retry one it refuses for as long. The API reads the settings again
    # at its next startup, and again after the test.
    monkeypatch.setenv("LANGFUSE__TIMEOUT", "1")
    get_settings.cache_clear()
    tracing.keeps_failing(failure)
    ollama.writes_next(IN_SCOPE, SUITABLE)

    async with started_api() as client:
        await hold_two_papers(database)
        asked = time.monotonic()
        answered = await client.post(ASK_AGENTIC, json={"query": "attention"})
        not_found = await client.post(ASK_AGENTIC, json={"query": "attention", "conversation_id": str(uuid.uuid4())})
        both_answered_after = time.monotonic() - asked

    assert (answered.status_code, answered.json()["answer"], not_found.status_code, not_found.json()) == (
        200,
        ollama.answer,
        404,
        {"detail": "Conversation not found"},
    )
    # Langfuse received nothing, and neither question waited for it, which the SDK gives up on after a second.
    assert (tracing.traces, both_answered_after < 1) == ([], True)


async def test_each_question_streamed_by_the_agent_is_a_trace_in_its_conversations_session_whose_id_its_first_event_carries(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        ollama.writes_next(IN_SCOPE, SUITABLE)
        first = await response_to(client, STREAM_AGENTIC, {"query": "attention", **BY_WORDS_ALONE})
        ollama.writes_next("What does attention cost?", IN_SCOPE, SUITABLE)
        follow_up = {"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE}
        continued = await response_to(client, STREAM_AGENTIC, follow_up)

    # The agent's trace name, with its Answer once saved.
    assert [(trace.id, trace.name, trace.input, trace.session_id, trace.output["answer"]) for trace in tracing.traces] == [
        (first["trace_id"], "agentic_rag_request", {"query": "attention"}, first["conversation_id"], first["answer"]),
        (continued["trace_id"], "agentic_rag_request", {"query": "What does it cost?"}, first["conversation_id"], ollama.answer),
    ]
    # Every span of a question carries its session, those started in the stream, once it is open, included.
    assert [sessions(trace) for trace in tracing.traces] == [{first["conversation_id"]}] * 2


async def test_the_agents_streamed_trace_holds_the_spans_and_generations_its_trace_through_ask_agentic_holds(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        # The same follow-up, which rephrases its Standalone question, through each endpoint, in a Conversation of its own.
        for endpoint in (ASK_AGENTIC, STREAM_AGENTIC):
            ollama.writes_next(IN_SCOPE, SUITABLE)
            first = await response_to(client, endpoint, {"query": "attention", **BY_WORDS_ALONE})
            ollama.writes_next("What does attention cost?", IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)
            ollama.counts_tokens_next((310, 12), (420, 31), (650, 44), (380, 27), (640, 39), (1650, 96))
            await response_to(client, endpoint, {"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})

    _, asked, _, streamed = tracing.traces

    def observed(trace: Trace) -> list[tuple[Any, ...]]:
        """Each observation, with what it read, but for its Conversation's id, what it wrote, its model and its tokens."""
        return [
            (
                observation.type,
                observation.name,
                None if observation.name in {"conversation_history", "answer_save"} else observation.input,
                observation.output,
                observation.model,
                observation.usage,
            )
            for observation in trace.observations
        ]

    assert observed(streamed) == observed(asked)
    # The Answer's generation, which the stream wrote in pieces, with its text whole and the tokens Ollama's last piece
    # carried.
    assert (observed(streamed)[-2][1], observed(streamed)[-2][3:]) == (
        "llm_generation",
        (ollama.answer, "llama3.2:1b", {"input": 1650, "output": 96}),
    )


@pytest.mark.parametrize(
    ("question", "fails", "status", "detail"),
    [
        pytest.param(
            {"conversation_id": str(uuid.uuid4())}, lambda ollama: None, 404, "Conversation not found", id="404 Conversation"
        ),
        pytest.param(
            {"model": "llama3.2:3b"},
            lambda ollama: ollama.lacks("llama3.2:3b"),
            422,
            "Ollama does not have the model 'llama3.2:3b'",
            id="422 model",
        ),
    ],
)
async def test_a_question_the_agent_refuses_before_its_stream_opens_ends_its_trace_as_an_error_with_its_status_and_message(
    question: dict[str, str],
    fails: Callable[[FakeOllama], None],
    status: int,
    detail: str,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        fails(ollama)
        response = await client.post(STREAM_AGENTIC, json={"query": "attention", **question})

    [trace] = tracing.traces
    assert (response.status_code, trace.output, errors(trace)) == (
        status,
        {"error": f"{status}: {detail}"},
        [("ERROR", f"{status}: {detail}")],
    )


@pytest.mark.parametrize(
    ("judgements", "fails", "failed"),
    [
        pytest.param(
            (IN_SCOPE, SUITABLE),
            lambda ollama: ollama.breaks_off(BreakOff.REPORTS_AN_ERROR),
            "LLM service is currently unavailable",
            id="ollama breaking off the answer",
        ),
        pytest.param(
            ({"score": 150, "reason": "Beyond the scale."},),
            lambda ollama: None,
            "LLM service is currently unavailable",
            id="unusable judgement",
        ),
    ],
)
async def test_a_stream_the_agent_ends_with_an_error_event_ends_its_trace_as_an_error_with_that_events_message(
    judgements: tuple[dict[str, Any], ...],
    fails: Callable[[FakeOllama], None],
    failed: str,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    ollama.writes_next(*judgements)
    fails(ollama)

    async with started_api() as client:
        await hold_two_papers(database)
        response = await client.post(STREAM_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    [trace] = tracing.traces
    assert (events(response)[-1], trace.output, errors(trace)) == ({"error": failed}, {"error": failed}, [("ERROR", failed)])
    assert "answer_save" not in [name for _, name in steps(trace)]


async def test_a_stream_whose_search_fails_once_open_ends_its_trace_as_an_error_with_its_events_message(
    opensearch_down: None, started_api: StartedAPI, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes_next(IN_SCOPE)

    async with started_api() as client:
        response = await client.post(STREAM_AGENTIC, json={"query": "attention"})

    [trace] = tracing.traces
    failed = "Search service is currently unavailable"
    # With the search_mode the failed Search ran with, and nothing saved.
    assert (events(response)[-1], errors(trace), trace.root.metadata) == (
        {"error": failed},
        [("ERROR", failed)],
        {"search_mode": "hybrid"},
    )
    assert "answer_save" not in [name for _, name in steps(trace)]


async def test_a_researcher_leaving_the_agents_stream_ends_its_trace_as_an_error_with_a_message(
    database: BaseDatabase, opensearch: OpenSearch, redis: Redis, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.stalls()

    # Driven through ASGI, as the test client cannot disconnect midway.
    async with LifespanManager(main.app) as manager:
        await hold_two_papers(database)
        await leaving_after_the_first_piece(manager.app, {"query": "attention", **BY_WORDS_ALONE}, STREAM_AGENTIC)

    [trace] = tracing.traces
    disconnected = "The researcher disconnected before the Answer was done"
    assert (trace.output, errors(trace)) == ({"error": disconnected}, [("ERROR", disconnected)])
    # The Answer's generation ended with the stream, and nothing was saved.
    assert ("generation", "llm_generation") in steps(trace)
    assert "answer_save" not in [name for _, name in steps(trace)]


@pytest.mark.parametrize("failure", list(LangfuseFailure), ids=lambda failure: failure.value)
async def test_when_langfuse_does_not_answer_or_fails_each_stream_of_the_agent_keeps_its_events_and_each_failure_its_status(
    failure: LangfuseFailure,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A second for each export, so that the API stops within the 5 seconds the test waits for, where the SDK would wait
    # 30 for an export Langfuse does not answer, and retry one it refuses for as long. The API reads the settings again
    # at its next startup, and again after the test.
    monkeypatch.setenv("LANGFUSE__TIMEOUT", "1")
    get_settings.cache_clear()
    tracing.keeps_failing(failure)
    ollama.writes_next(IN_SCOPE, SUITABLE)

    async with started_api() as client:
        await hold_two_papers(database)
        asked = time.monotonic()
        streamed = await client.post(STREAM_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})
        not_found = await client.post(STREAM_AGENTIC, json={"query": "attention", "conversation_id": str(uuid.uuid4())})
        both_answered_after = time.monotonic() - asked

    sent = events(streamed)
    [first] = [event for event in sent if "sources" in event]
    assert (streamed.status_code, [event.get("step") for event in sent[:4]], first["sources"], sent[-1]) == (
        200,
        # Each step, then the first event.
        ["scope", "search", "grade", None],
        [{"arxiv_id": "2411.00001", "title": "Attention in transformers", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"}],
        {"answer": ollama.answer, "done": True},
    )
    # The trace's id, though Langfuse never received the trace.
    assert re.fullmatch(r"[0-9a-f]{32}", first["trace_id"])
    assert (not_found.status_code, not_found.json()) == (404, {"detail": "Conversation not found"})
    # Langfuse received nothing, and neither question waited for it, which the SDK gives up on after a second.
    assert (tracing.traces, both_answered_after < 1) == ([], True)


def tags(trace: Trace) -> set[tuple[str, ...]]:
    """The tags the spans of the trace carry, each span's together, its root's included."""
    return {tuple(span.tags) for span in trace.spans}


async def test_each_question_is_tagged_on_every_span_with_the_endpoint_that_answered_it_and_that_tag_alone(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    question = {"query": "attention", **BY_WORDS_ALONE}

    async with started_api() as client:
        await hold_two_papers(database)
        await response_to(client, ASK, question)
        await response_to(client, STREAM, question)
        ollama.writes_next(IN_SCOPE, SUITABLE)
        await response_to(client, ASK_AGENTIC, question)
        ollama.writes_next(IN_SCOPE, SUITABLE)
        await response_to(client, STREAM_AGENTIC, question)

    # Its path without /api/v1, on every span, as Langfuse copies nothing from a trace to its spans, those a stream starts
    # once it is open included, so that /ask's traces can be told from /stream's, and /ask-agentic's from /stream-agentic's.
    assert [(trace.name, tags(trace)) for trace in tracing.traces] == [
        ("rag_request", {("ask",)}),
        ("rag_request", {("stream",)}),
        ("agentic_rag_request", {("ask-agentic",)}),
        ("agentic_rag_request", {("stream-agentic",)}),
    ]


@pytest.mark.parametrize(
    ("written_through", "endpoint", "tag"),
    [pytest.param(STREAM, ASK, "ask", id="ask"), pytest.param(ASK, STREAM, "stream", id="stream")],
)
async def test_a_hit_is_tagged_on_every_span_with_the_endpoint_that_answered_it_not_the_one_that_wrote_its_answer(
    written_through: str, endpoint: str, tag: str, started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await response_to(client, written_through, {"query": "What is attention?"})
        await response_to(client, endpoint, {"query": "What is attention?"})

    _, hit = tracing.traces
    assert (hit.root.metadata["cache_hit"], tags(hit)) == (True, {(tag,)})


@pytest.mark.parametrize(
    ("endpoint", "tag"),
    [
        pytest.param(ASK, "ask", id="ask"),
        pytest.param(STREAM, "stream", id="stream"),
        pytest.param(ASK_AGENTIC, "ask-agentic", id="ask-agentic"),
        pytest.param(STREAM_AGENTIC, "stream-agentic", id="stream-agentic"),
    ],
)
async def test_a_failed_questions_trace_is_tagged_on_every_span_with_its_endpoint_one_whose_stream_never_opens_included(
    endpoint: str, tag: str, started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        response = await client.post(endpoint, json={"query": "What is attention?", "conversation_id": str(uuid.uuid4())})

    [trace] = tracing.traces
    # Through /stream and /stream-agentic, it fails before the stream opens, so its trace ends before it.
    assert (response.status_code, errors(trace), tags(trace)) == (404, [("ERROR", "404: Conversation not found")], {(tag,)})


@pytest.mark.parametrize(
    ("endpoint", "tag", "judgements", "failed"),
    [
        pytest.param(STREAM, "stream", (), "Failed to complete the answer", id="stream"),
        pytest.param(
            STREAM_AGENTIC, "stream-agentic", (IN_SCOPE, SUITABLE), "LLM service is currently unavailable", id="stream-agentic"
        ),
    ],
)
async def test_a_stream_that_ends_with_an_error_event_is_tagged_on_every_span_with_its_endpoint(
    endpoint: str,
    tag: str,
    judgements: tuple[dict[str, Any], ...],
    failed: str,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
) -> None:
    ollama.writes_next(*judgements)
    # Once the stream is open, after the Answer's first piece.
    ollama.breaks_off(BreakOff.REPORTS_AN_ERROR)

    async with started_api() as client:
        await hold_two_papers(database)
        response = await client.post(endpoint, json={"query": "attention", **BY_WORDS_ALONE})

    [trace] = tracing.traces
    # Its event at the error level included, recorded in the stream.
    assert (events(response)[-1], errors(trace), tags(trace)) == ({"error": failed}, [("ERROR", failed)], {(tag,)})
