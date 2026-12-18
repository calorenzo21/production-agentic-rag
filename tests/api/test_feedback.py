"""
A researcher's judgement of the agent's Answer, sent through /feedback as a score of the trace whose id /ask-agentic
returned, through the API, against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina AI, Ollama and
Langfuse faked at their HTTP edges. The SDK sends each score from its own thread, so each test reads what the fake Langfuse
received once the API has stopped, which sends the scores still pending.
"""

import time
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

from tests.api.test_ask_agentic import ask_the_agent_first, hold_two_papers
from tests.fake_langfuse import Failure as LangfuseFailure
from tests.fake_langfuse import FakeLangfuse
from tests.fake_ollama import FakeOllama

FEEDBACK = "/api/v1/feedback"
# The course's response once a score is recorded.
RECORDED = {"success": True, "message": "Feedback recorded successfully"}
# A trace's id, as /ask-agentic returns them, 32 hexadecimal characters, for the tests where the trace it names does not
# matter, as /feedback cannot know whether Langfuse holds it.
TRACE_ID = "0123456789abcdef0123456789abcdef"

StartedAPI = Callable[[], AbstractAsyncContextManager[AsyncClient]]


@pytest.fixture
def started_api(database: BaseDatabase, opensearch: OpenSearch, redis: Redis, tracing: FakeLangfuse) -> StartedAPI:
    """
    The API, with tracing on, which the test starts, with a client for it, once the disposable PostgreSQL, OpenSearch and
    Redis are set up. Once the test's block ends, the API stops, which sends the fake Langfuse the scores still pending.
    """

    @asynccontextmanager
    async def started() -> AsyncIterator[AsyncClient]:
        async with (
            # Ten seconds to stop rather than five, as the SDK sends a batch of scores up to three times, waiting up to a
            # second, then two, between them, so with a Langfuse that does not answer, and a second's timeout, it stops
            # within six.
            LifespanManager(main.app, shutdown_timeout=10) as manager,
            AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client,
        ):
            yield client

    return started


async def test_a_score_with_its_comment_reaches_langfuse_on_the_trace_of_the_agents_answer_as_user_feedback(
    started_api: StartedAPI, database: BaseDatabase, ollama: FakeOllama, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        await hold_two_papers(database)
        answer = await ask_the_agent_first(client, ollama, "attention")
        feedback = {"trace_id": answer["trace_id"], "score": 1, "comment": "Clear, and it cites the right Paper."}
        response = await client.post(FEEDBACK, json=feedback)

    assert (response.status_code, response.json()) == (200, RECORDED)
    assert [(score["traceId"], score["name"], score["value"], score["comment"]) for score in tracing.scores] == [
        (answer["trace_id"], "user-feedback", 1, "Clear, and it cites the right Paper.")
    ]
    # The question's trace, which Langfuse shows the score on, and no other, as /feedback is not traced.
    assert [trace.id for trace in tracing.traces] == [answer["trace_id"]]


async def test_a_score_at_either_end_of_its_range_and_a_comment_of_1000_characters_reach_langfuse(
    started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        lowest = await client.post(FEEDBACK, json={"trace_id": TRACE_ID, "score": -1})
        highest = await client.post(FEEDBACK, json={"trace_id": TRACE_ID, "score": 1, "comment": "x" * 1000})

    assert [(response.status_code, response.json()) for response in (lowest, highest)] == [(200, RECORDED)] * 2
    # The SDK leaves out a comment that is None.
    assert [(score["value"], score.get("comment")) for score in tracing.scores] == [(-1, None), (1, "x" * 1000)]


@pytest.mark.parametrize(
    "feedback",
    [
        {"trace_id": TRACE_ID, "score": -1.01},
        {"trace_id": TRACE_ID, "score": 1.01},
        {"trace_id": TRACE_ID, "score": 1, "comment": "x" * 1001},
    ],
    ids=["score below -1", "score above 1", "comment over 1,000 characters"],
)
async def test_a_score_outside_minus_1_to_1_or_a_comment_over_1000_characters_answers_422_and_reaches_nothing(
    feedback: dict[str, Any], started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    async with started_api() as client:
        response = await client.post(FEEDBACK, json=feedback)

    assert (response.status_code, tracing.scores) == (422, [])


async def test_with_tracing_off_a_score_answers_503(client: AsyncClient) -> None:
    response = await client.post(FEEDBACK, json={"trace_id": TRACE_ID, "score": 1})

    # Where the course's answers 500, as it checks whether the tracer exists, which it always does, rather than tracing.
    assert (response.status_code, response.json()) == (503, {"detail": "Langfuse tracing is disabled. Cannot submit feedback."})


async def test_a_score_still_pending_when_the_response_comes_back_reaches_langfuse_once_the_api_stops(
    started_api: StartedAPI, tracing: FakeLangfuse
) -> None:
    # So that a score the request sent itself would not have reached Langfuse by the time it answered, as it takes far less
    # than half a second.
    tracing.answers_after(seconds=0.5)

    async with started_api() as client:
        response = await client.post(FEEDBACK, json={"trace_id": TRACE_ID, "score": 1})
        # The score is still pending: the request flushed nothing, which would have waited for Langfuse.
        assert (response.status_code, response.json(), tracing.scores) == (200, RECORDED, [])

    assert [(score["traceId"], score["value"]) for score in tracing.scores] == [(TRACE_ID, 1)]


@pytest.mark.parametrize("failure", list(LangfuseFailure), ids=lambda failure: failure.value)
async def test_when_langfuse_does_not_answer_or_fails_a_score_gets_the_same_response_at_once(
    failure: LangfuseFailure, started_api: StartedAPI, tracing: FakeLangfuse, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A second for each request, where the SDK would wait 30 for one Langfuse does not answer. The API reads the settings
    # again at its next startup, and again after the test.
    monkeypatch.setenv("LANGFUSE__TIMEOUT", "1")
    get_settings.cache_clear()
    tracing.keeps_failing(failure)

    async with started_api() as client:
        sent = time.monotonic()
        response = await client.post(FEEDBACK, json={"trace_id": TRACE_ID, "score": 1, "comment": "Helpful."})
        answered_after = time.monotonic() - sent

    # Langfuse received nothing, and the request did not wait for it, which the SDK gives up on after a second.
    assert (response.status_code, response.json(), tracing.scores, answered_after < 1) == (200, RECORDED, [], True)
