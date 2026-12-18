"""
Questions answered by the agent through /stream-agentic, which streams each of its steps as it ends, then the Answer as
/stream does, against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina AI and Ollama faked at their HTTP
edges. The fake Ollama writes each follow-up's Standalone question, each judgement and each Rephrased question as the test
sets it, as the structured output the agent asks for, then the Answer, streamed in its pieces. The Papers whose Chunks an
Answer is written from are stored as the Ingestion stores them, then indexed with the indexing module, as the DAG indexes
them.
"""

import asyncio
import uuid
from typing import Any

import pytest
from httpx import AsyncClient
from redis import Redis
from src.db.interfaces.base import BaseDatabase
from starlette.types import ASGIApp, Message

from tests.api.hanging_server import HangingServer
from tests.api.streaming import events, events_in, leaving_after_the_first_piece, post_scope, researcher_asking
from tests.api.test_ask_agentic import (
    ASK,
    BY_WORDS_ALONE,
    CONVERSATION_NOT_FOUND,
    IN_SCOPE,
    LLM_UNAVAILABLE,
    NO_RELEVANT_PAPERS_ANSWER,
    OUT_OF_SCOPE,
    SPEECH,
    SUITABLE,
    UNSUITABLE,
    ask_the_agent_first,
    continuing,
    conversations_held,
    hold_two_papers,
    opened_answers,
    out_of_scope_answer,
    rephrased,
)
from tests.fake_ollama import BreakOff, FakeOllama
from tests.fake_ollama import Failure as OllamaFailure

STREAM_AGENTIC = "/api/v1/stream-agentic"


async def test_each_step_comes_as_it_ends_then_the_answer_in_the_stream_events_with_the_trace_id_in_the_first(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)
    ollama.writes("Children's speech", " is recognised", " [arXiv:2411.00002].")

    response = await client.post(STREAM_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
    sent = events(response)
    # A new Conversation's, as the question gave none.
    conversation_id = sent[6].pop("conversation_id")
    assert uuid.UUID(conversation_id)
    assert sent == [
        {"step": "scope", "score": 82, "in_scope": True},
        {"step": "search", "attempt": 1, "query": "attention", "chunks": 1},
        {"step": "grade", "relevant": False, "reasoning": "The Chunks are about something else."},
        {"step": "rephrase", "question": "speech recognition"},
        {"step": "search", "attempt": 2, "query": "speech recognition", "chunks": 1},
        {"step": "grade", "relevant": True, "reasoning": "The Chunks explain it."},
        # /stream's first event, with the second Search's Sources, and the question as written, as the Rephrased question
        # appears only in the steps.
        {
            "sources": [SPEECH],
            "chunks_used": 1,
            "search_mode": "bm25",
            "search_query": "attention",
            # As tracing is off.
            "trace_id": None,
        },
        {"chunk": "Children's speech"},
        {"chunk": " is recognised"},
        {"chunk": " [arXiv:2411.00002]."},
        {"answer": "Children's speech is recognised [arXiv:2411.00002].", "done": True},
    ]
    # Saved with its steps, as sent, before the final event.
    [saved] = await opened_answers(client, conversation_id)
    assert (saved["text"], saved["sources"], saved["agentic"], saved["reasoning_steps"]) == (
        "Children's speech is recognised [arXiv:2411.00002].",
        [SPEECH],
        True,
        sent[:6],
    )


async def test_a_question_in_a_conversation_that_does_not_exist_answers_404_before_the_stream_opens_without_asking_a_model(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)

    response = await client.post(STREAM_AGENTIC, json={"query": "attention", "conversation_id": str(uuid.uuid4())})

    assert (response.status_code, response.json(), ollama.chat_requests) == (404, CONVERSATION_NOT_FOUND, [])


async def test_a_question_answers_422_naming_a_model_ollama_does_not_have_before_the_stream_opens_and_any_step_runs(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.lacks("llama3.2:3b")

    response = await client.post(STREAM_AGENTIC, json={"query": "attention", "model": "llama3.2:3b"})

    # Before the scope judgement, the agent's first step, asked the model anything.
    assert (response.status_code, response.json(), ollama.chat_requests) == (
        422,
        {"detail": "Ollama does not have the model 'llama3.2:3b'"},
        [],
    )
    assert await conversations_held(client) == 0


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_question_answers_503_before_the_stream_opens_when_ollama_fails_the_check_of_its_model(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.keeps_failing(failure, on="/api/show")

    response = await client.post(STREAM_AGENTIC, json={"query": "attention"})

    assert (response.status_code, response.json(), ollama.chat_requests) == (503, LLM_UNAVAILABLE, [])


@pytest.mark.parametrize(
    ("judgements", "refusal", "steps", "search_mode"),
    [
        ((OUT_OF_SCOPE,), out_of_scope_answer("photosynthesis"), ["scope"], None),
        (
            (IN_SCOPE, rephrased("photosynthesis in plants")),
            NO_RELEVANT_PAPERS_ANSWER,
            ["scope", "search", "grade", "rephrase", "search", "grade"],
            "bm25",
        ),
    ],
    ids=["out of scope", "no relevant papers"],
)
async def test_a_refusal_comes_after_its_steps_without_sources_in_one_piece_and_is_saved(
    judgements: tuple[dict[str, Any], ...],
    refusal: str,
    steps: list[str],
    search_mode: str | None,
    client: AsyncClient,
    database: BaseDatabase,
    ollama: FakeOllama,
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(*judgements)

    response = await client.post(STREAM_AGENTIC, json={"query": "photosynthesis", **BY_WORDS_ALONE})

    sent = events(response)
    *sent_steps, first, text, final = sent
    conversation_id = first.pop("conversation_id")
    assert [step["step"] for step in sent_steps] == steps
    assert (first, text, final) == (
        # No Search ran for an Out-of-scope question, and the last Search's otherwise.
        {"sources": [], "chunks_used": 0, "search_mode": search_mode, "search_query": "photosynthesis", "trace_id": None},
        {"chunk": refusal},
        {"answer": refusal, "done": True},
    )
    [saved] = await opened_answers(client, conversation_id)
    assert (saved["text"], saved["sources"], saved["agentic"], saved["reasoning_steps"]) == (refusal, [], True, sent_steps)


async def test_a_follow_ups_standalone_question_is_its_first_step_and_its_answer_continues_its_conversation(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    ollama.writes_next("What does attention cost?", IN_SCOPE, SUITABLE)

    response = await client.post(STREAM_AGENTIC, json={"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})

    standalone, scope, search, _, found, *_ = events(response)
    assert (standalone, scope["step"], search["query"]) == (
        {"step": "standalone", "question": "What does attention cost?"},
        "scope",
        "What does attention cost?",
    )
    assert (found["search_query"], found["conversation_id"]) == ("What does attention cost?", first["conversation_id"])
    answers = await opened_answers(client, first["conversation_id"])
    assert [(answer["question"], answer["search_query"]) for answer in answers] == [
        ("attention", "attention"),
        ("What does it cost?", "What does attention cost?"),
    ]
    # Rewritten and written with the first question and its Answer.
    rewrite, *_, written = ollama.chat_requests[3:]
    asked_first = [{"role": "user", "content": "attention"}, {"role": "assistant", "content": first["answer"]}]
    assert (rewrite["messages"][1:-1], written["messages"][1:-1]) == (asked_first, asked_first)


async def test_each_step_is_sent_as_it_ends_while_the_next_runs_and_a_search_that_fails_once_open_ends_the_stream(
    hanging_opensearch: HangingServer, api: ASGIApp, client: AsyncClient, ollama: FakeOllama
) -> None:
    ollama.writes_next(IN_SCOPE)
    received = researcher_asking({"query": "attention"})
    sent: list[dict[str, Any]] = []
    step_sent = asyncio.Event()

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            sent.extend(events_in(message["body"]))
            step_sent.set()

    async with hanging_opensearch.hanging() as asked:
        asking = asyncio.ensure_future(api(post_scope(STREAM_AGENTIC), received.get, send))
        # Well before opensearch-py's timeout, 10 seconds.
        async with asyncio.timeout(5):
            await asked.wait()
            await step_sent.wait()
        sent_while_searching = list(sent)
    # OpenSearch then drops the Search's connection, so that the Search fails.
    async with asyncio.timeout(5):
        await asking

    assert sent_while_searching == [{"step": "scope", "score": 82, "in_scope": True}]
    # The message /ask-agentic answers the same failure with, as the stream is open, and nothing saved.
    assert sent == [*sent_while_searching, {"error": "Search service is currently unavailable"}]
    assert await conversations_held(client) == 0


# The judgements each step needs Ollama to answer before it, and the steps sent before it fails.
STEPS_BEFORE = {
    "scope judgement": ((), []),
    "judgement of the chunks": ((IN_SCOPE,), ["scope", "search"]),
    "rephrased question": ((IN_SCOPE, UNSUITABLE), ["scope", "search", "grade"]),
    "answer": ((IN_SCOPE, SUITABLE), ["scope", "search", "grade"]),
}


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
@pytest.mark.parametrize("step", list(STEPS_BEFORE))
async def test_when_ollama_fails_at_any_step_once_open_the_stream_ends_with_an_error_event_and_saves_nothing(
    step: str, failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    judgements, steps = STEPS_BEFORE[step]
    ollama.writes_next(*judgements)
    # Ollama answers the check of the model, then each step before.
    ollama.fails_next(None, *[None] * len(judgements), failure)

    response = await client.post(STREAM_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    # Open, so 200, and never done. The Answer's start came before its generation failed.
    assert response.status_code == 200, response.text
    *before, error = events(response)
    assert ([event.get("step", "start") for event in before], error) == (
        [*steps, *(["start"] if step == "answer" else [])],
        {"error": "LLM service is currently unavailable"},
    )
    assert await conversations_held(client) == 0


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_when_ollama_breaks_off_the_answer_mid_stream_the_stream_ends_with_an_error_event_and_saves_nothing(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.writes("Attention", " weighs words.")
    ollama.breaks_off(how)

    response = await client.post(STREAM_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    *_, last_piece, error = events(response)
    assert (last_piece, error) == ({"chunk": "Attention"}, {"error": "LLM service is currently unavailable"})
    assert await conversations_held(client) == 0


@pytest.mark.parametrize(
    ("judgements", "unusable"),
    [
        ((), {"score": 150, "reason": "Beyond the scale."}),
        ((IN_SCOPE,), {"binary_score": "maybe", "reasoning": "Neither yes nor no."}),
        ((IN_SCOPE, UNSUITABLE), rephrased(" \n")),
    ],
    ids=["score beyond 100", "neither yes nor no", "blank rephrased question"],
)
async def test_a_judgement_or_rephrased_question_that_is_unusable_ends_the_stream_with_an_error_event_and_saves_nothing(
    judgements: tuple[dict[str, Any], ...],
    unusable: dict[str, Any],
    client: AsyncClient,
    database: BaseDatabase,
    ollama: FakeOllama,
) -> None:
    await hold_two_papers(database)
    # Then judgements the agent could use, so that only the unusable output fails the question.
    ollama.writes_next(*judgements, unusable, SUITABLE, SUITABLE)

    response = await client.post(STREAM_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    assert (events(response)[-1], await conversations_held(client)) == ({"error": "LLM service is currently unavailable"}, 0)


async def test_when_postgresql_fails_to_save_the_answer_the_stream_ends_with_an_error_event_without_the_exceptions_text(
    postgresql_refusing_answers: None, client: AsyncClient, ollama: FakeOllama
) -> None:
    # Refused, so that its Answer reaches the saving without a Search.
    ollama.writes_next(OUT_OF_SCOPE)

    response = await client.post(STREAM_AGENTIC, json={"query": "How do I bake bread?"})

    *_, last_piece, error = events(response)
    assert (last_piece, error, await conversations_held(client)) == (
        {"chunk": out_of_scope_answer("How do I bake bread?")},
        {"error": "Failed to process question"},
        0,
    )


async def test_a_researcher_leaving_mid_answer_cancels_its_generation_in_ollama_and_saves_nothing(
    api: ASGIApp, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.stalls()

    sent = await leaving_after_the_first_piece(api, {"query": "attention", **BY_WORDS_ALONE}, STREAM_AGENTIC)

    # The steps, the Answer's start and its first piece came while the model was still writing it.
    assert [event.get("step", next(iter(event))) for event in sent] == ["scope", "search", "grade", "sources", "chunk"]
    assert (ollama.generations_cancelled, await conversations_held(client)) == (1, 0)


async def test_the_agent_streaming_neither_reads_the_cache_nor_writes_it(
    client: AsyncClient, database: BaseDatabase, redis: Redis, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes("Cached [arXiv:2411.00001].")
    await client.post(ASK, json={"query": "attention"})
    cached = redis.keys()
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.writes("Written by the agent [arXiv:2411.00001].")

    response = await client.post(STREAM_AGENTIC, json={"query": "attention"})

    # Its Answer was written anew, though /ask cached one for the same question and settings, and nothing was cached.
    assert (events(response)[-1], redis.keys()) == ({"answer": "Written by the agent [arXiv:2411.00001].", "done": True}, cached)
