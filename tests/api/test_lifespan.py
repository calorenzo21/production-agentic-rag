"""
The API starting and stopping, against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina, Ollama and
Langfuse faked.
"""

import asyncio

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from opensearchpy import OpenSearch
from redis import Redis
from src.db.interfaces.base import BaseDatabase
from src.main import app

from tests.fake_jina import FakeJina
from tests.fake_langfuse import FakeLangfuse
from tests.fake_ollama import FakeOllama
from tests.papers import hold_and_index, paper


async def test_the_api_keeps_its_jina_client_open_while_it_runs_and_closes_it_when_it_stops(
    database: BaseDatabase, opensearch: OpenSearch, jina: FakeJina
) -> None:
    async with LifespanManager(app):
        assert not jina.closed

    assert jina.closed


async def test_the_api_keeps_its_ollama_client_open_while_it_runs_and_closes_it_when_it_stops(
    database: BaseDatabase, opensearch: OpenSearch, ollama: FakeOllama
) -> None:
    async with LifespanManager(app):
        assert not ollama.closed

    assert ollama.closed


async def test_the_api_keeps_its_langfuse_client_open_while_it_runs_and_closes_it_when_it_stops(
    database: BaseDatabase, opensearch: OpenSearch, tracing: FakeLangfuse
) -> None:
    async with LifespanManager(app):
        assert not tracing.closed

    assert tracing.closed


def connections(redis: Redis) -> set[str]:
    """The ids of the connections Redis holds open."""
    return {connection["id"] for connection in redis.client_list()}


async def test_the_api_keeps_its_redis_client_open_while_it_runs_and_closes_it_when_it_stops(
    database: BaseDatabase, opensearch: OpenSearch, redis: Redis
) -> None:
    before = connections(redis)

    async with LifespanManager(app) as manager:
        # The API reaches Redis only once a request needs it, as the health check does.
        async with AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client:
            await client.get("/api/v1/health")
        the_apis_connections = connections(redis) - before
        assert the_apis_connections

    # Redis drops a connection once it reads its end, a moment after the API closes it.
    for _ in range(100):
        if not connections(redis) & the_apis_connections:
            break
        await asyncio.sleep(0.01)
    assert not connections(redis) & the_apis_connections


@pytest.mark.parametrize("endpoint", ["/api/v1/ask", "/api/v1/stream"], ids=["ask", "stream"])
async def test_a_trace_still_pending_when_the_api_stops_reaches_langfuse(
    endpoint: str, database: BaseDatabase, opensearch: OpenSearch, redis: Redis, tracing: FakeLangfuse
) -> None:
    # So that what the SDK sends while the question is answered, from its own thread, has not reached Langfuse by the time
    # it is, as the question takes far less than half a second.
    tracing.answers_after(seconds=0.5)

    async with LifespanManager(app) as manager:
        # So that the Answer is written, and through /stream streamed, its trace ended by the stream.
        await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
        async with AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client:
            # Once its whole response is sent, through /stream its final event.
            response = await client.post(endpoint, json={"query": "What is attention?"})
        # The question's trace is still pending: the request flushed nothing, which would have waited for Langfuse.
        assert (response.status_code, tracing.traces) == (200, [])

    assert [trace.input for trace in tracing.traces] == [{"query": "What is attention?"}]
