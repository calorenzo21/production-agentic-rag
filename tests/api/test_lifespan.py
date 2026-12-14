"""
The API starting and stopping, against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina and Ollama faked.
"""

import asyncio

from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from opensearchpy import OpenSearch
from redis import Redis
from src.db.interfaces.base import BaseDatabase
from src.main import app

from tests.fake_jina import FakeJina
from tests.fake_ollama import FakeOllama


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
