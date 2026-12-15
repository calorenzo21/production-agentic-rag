"""
Each question to /ask traced in Langfuse, through the API, against a real PostgreSQL, OpenSearch and Redis, all disposable,
with Jina AI, Ollama and Langfuse faked at their HTTP edges. The SDK sends the traces from its own thread, so each test
reads what the fake Langfuse received once the API has stopped, which sends the traces still pending. The Papers whose
Chunks an Answer is written from are stored as the Ingestion stores them, then indexed with the indexing module, as the
DAG indexes them, once the API has created the Index at startup.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from opensearchpy import OpenSearch
from redis import Redis
from src import main
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase

from tests.fake_jina import Failure as JinaFailure
from tests.fake_jina import FakeJina
from tests.fake_langfuse import Failure as LangfuseFailure
from tests.fake_langfuse import FakeLangfuse, Trace
from tests.fake_ollama import Failure as OllamaFailure
from tests.fake_ollama import FakeOllama
from tests.papers import content, hold_and_index, paper, words

ASK = "/api/v1/ask"

# Settings other than the defaults, as a question asks for them, so that a trace's metadata shows the ones asked for.
SETTINGS = {"model": "llama3.2:3b", "top_k": 5, "categories": ["cs.AI"]}
# The same, as a trace's metadata holds them, with use_hybrid, which the question leaves as it is by default.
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


async def test_each_question_is_a_trace_of_its_own_whose_session_is_its_conversation_without_a_user(
    started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        first = (await client.post(ASK, json={"query": "What is attention?"})).json()
        conversation = {"conversation_id": first["conversation_id"]}
        await client.post(ASK, json={"query": "What does it cost?", **conversation})
        another = (await client.post(ASK, json={"query": "What are transformers?"})).json()

    assert [(trace.name, trace.input, trace.session_id, trace.user_id) for trace in tracing.traces] == [
        ("rag_request", {"query": "What is attention?"}, first["conversation_id"], None),
        # The follow-up's, in the session of the Conversation it continues.
        ("rag_request", {"query": "What does it cost?"}, first["conversation_id"], None),
        ("rag_request", {"query": "What are transformers?"}, another["conversation_id"], None),
    ]


async def test_a_written_answer_is_its_traces_output_with_the_settings_asked_for_and_the_search_mode_as_its_metadata(
    started_api: StartedAPI, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes("Attention weighs words [arXiv:2411.00001].")

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        # So that the Search that ran, by words alone, is not the one asked for.
        jina.keeps_failing(JinaFailure.SERVER_ERROR)
        await client.post(ASK, json={"query": "What is attention?", **SETTINGS})

    [trace] = tracing.traces
    assert ({**trace.output, "total_duration_seconds": None}, trace.metadata) == (
        {
            "answer": "Attention weighs words [arXiv:2411.00001].",
            "total_duration_seconds": None,
            "response_length": len("Attention weighs words [arXiv:2411.00001]."),
        },
        {**SETTINGS_METADATA, "search_mode": "bm25", "cache_hit": False},
    )


def steps(trace: Trace) -> list[tuple[str, str | None, bool]]:
    """Each of the trace's observations, in the order they began: its type, such as span, its name, and whether it ended."""
    return [(observation.type, observation.name, observation.ended) for observation in trace.observations]


async def test_a_first_questions_trace_holds_a_span_for_each_step_and_its_answer_as_a_generation(
    started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await client.post(ASK, json={"query": "What is attention?"})

    [trace] = tracing.traces
    # The course's, but the save, without the history or the rewrite, as it starts its Conversation.
    assert steps(trace) == [
        ("span", "query_embedding", True),
        ("span", "search_retrieval", True),
        ("span", "prompt_construction", True),
        ("generation", "llm_generation", True),
        ("span", "answer_save", True),
    ]


async def test_a_follow_ups_trace_begins_with_the_history_then_its_rewrite_as_a_generation(
    started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        first = (await client.post(ASK, json={"query": "What is attention?"})).json()
        follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"]}
        await client.post(ASK, json={**follow_up, "use_hybrid": False})

    _, trace = tracing.traces
    # Without the embedding, as it was searched by words alone.
    assert steps(trace) == [
        ("span", "conversation_history", True),
        ("generation", "query_rewrite", True),
        ("span", "search_retrieval", True),
        ("span", "prompt_construction", True),
        ("generation", "llm_generation", True),
        ("span", "answer_save", True),
    ]


async def test_the_answer_when_no_chunk_matches_is_its_traces_output_without_a_prompt_or_a_generation(
    started_api: StartedAPI, database: BaseDatabase, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await client.post(ASK, json={"query": "photosynthesis", "use_hybrid": False})

    [trace] = tracing.traces
    assert (trace.output["answer"], steps(trace)) == (
        "I couldn't find any relevant information in the papers to answer your question.",
        [("span", "search_retrieval", True), ("span", "answer_save", True)],
    )


async def test_a_hit_is_marked_in_its_traces_metadata_with_its_answer_as_output_and_the_save_as_its_one_step(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    ollama.writes("Attention weighs words [arXiv:2411.00001].")

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        await client.post(ASK, json={"query": "What is attention?"})
        again = (await client.post(ASK, json={"query": "What is attention?"})).json()

    written, hit = tracing.traces
    # Without an embedding, a Search or a generation, in the session of the Conversation it starts.
    assert (hit.session_id, hit.output["answer"], hit.metadata["search_mode"], hit.metadata["cache_hit"], steps(hit)) == (
        again["conversation_id"],
        "Attention weighs words [arXiv:2411.00001].",
        "hybrid",
        True,
        [("span", "answer_save", True)],
    )
    assert written.metadata["cache_hit"] is False


async def test_the_rewrite_and_the_answer_are_generations_with_their_model_the_messages_sent_the_text_and_the_tokens(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        first = (await client.post(ASK, json={"query": "What is attention?"})).json()
        ollama.writes_next("What does attention cost?")
        ollama.writes("It scales quadratically [arXiv:2411.00001].")
        # The tokens the model reads and writes for the rewrite, then for the Answer.
        ollama.counts_tokens_next((310, 12), (1650, 96))
        follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"], "model": "llama3.2:3b"}
        await client.post(ASK, json=follow_up)

    _, trace = tracing.traces
    rewrite, answer = [observation for observation in trace.observations if observation.type == "generation"]
    # As Ollama received them, the Answer's with the Chunks.
    asked_to_rewrite, asked_to_answer = ollama.chat_requests[-2:]
    assert (rewrite.name, rewrite.model, rewrite.input, rewrite.output, rewrite.usage) == (
        "query_rewrite",
        "llama3.2:3b",
        asked_to_rewrite["messages"],
        "What does attention cost?",
        {"input": 310, "output": 12, "unit": "TOKENS"},
    )
    assert (answer.name, answer.model, answer.input, answer.output, answer.usage) == (
        "llm_generation",
        "llama3.2:3b",
        asked_to_answer["messages"],
        "It scales quadratically [arXiv:2411.00001].",
        {"input": 1650, "output": 96, "unit": "TOKENS"},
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
async def test_a_failed_question_keeps_its_status_and_message_and_ends_its_trace_as_an_error_with_them(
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
        response = await client.post(ASK, json={"query": "What is attention?", **question})

    [trace] = tracing.traces
    errors = [(observation.level, observation.status_message) for observation in trace.observations if observation.level]
    assert (response.status_code, response.json(), trace.output, errors) == (
        status,
        {"detail": detail},
        {"error": f"{status}: {detail}"},
        [("ERROR", f"{status}: {detail}")],
    )


async def test_a_question_that_fails_after_its_search_keeps_the_settings_and_the_search_mode_as_its_traces_metadata(
    started_api: StartedAPI, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        # So that the Search that ran, by words alone, is not the one asked for.
        jina.keeps_failing(JinaFailure.SERVER_ERROR)
        ollama.keeps_failing(OllamaFailure.SERVER_ERROR)
        response = await client.post(ASK, json={"query": "What is attention?", **SETTINGS})

    [trace] = tracing.traces
    assert (response.status_code, trace.metadata) == (503, {**SETTINGS_METADATA, "search_mode": "bm25"})


# Apart from the one above, as OpenSearch is down before the API starts, where Jina and Ollama fail once a Paper is indexed.
async def test_a_question_whose_search_fails_keeps_the_settings_and_the_search_mode_it_ran_with_as_its_traces_metadata(
    opensearch_down: None, started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        response = await client.post(ASK, json={"query": "What is attention?", **SETTINGS})

    [trace] = tracing.traces
    assert (response.status_code, trace.metadata) == (503, {**SETTINGS_METADATA, "search_mode": "hybrid"})


@pytest.mark.parametrize("failure", list(LangfuseFailure), ids=lambda failure: failure.value)
async def test_when_langfuse_does_not_answer_or_fails_each_question_keeps_its_answer_and_its_status(
    failure: LangfuseFailure,
    started_api: StartedAPI,
    database: BaseDatabase,
    ollama: FakeOllama,
    tracing: FakeLangfuse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One try per batch, so that the API stops within the 5 seconds the test waits for, where the SDK's 3 tries, with
    # their backoff, take longer. The API reads the settings again at its next startup, and again after the test.
    monkeypatch.setenv("LANGFUSE__MAX_RETRIES", "1")
    get_settings.cache_clear()
    tracing.keeps_failing(failure)

    async with started_api() as client:
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        answered = await client.post(ASK, json={"query": "What is attention?"})
        not_found = await client.post(ASK, json={"query": "What is attention?", "conversation_id": str(uuid.uuid4())})

    assert (answered.status_code, answered.json()["answer"], not_found.status_code, not_found.json()) == (
        200,
        ollama.answer,
        404,
        {"detail": "Conversation not found"},
    )
    # Langfuse received nothing.
    assert tracing.traces == []


async def test_a_question_keeps_its_503_when_opensearch_does_not_answer_and_ends_its_trace_as_an_error_with_it(
    opensearch_down: None, started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        response = await client.post(ASK, json={"query": "What is attention?"})

    [trace] = tracing.traces
    errors = [(observation.level, observation.status_message) for observation in trace.observations if observation.level]
    assert (response.status_code, errors) == (503, [("ERROR", "503: Search service is currently unavailable")])
