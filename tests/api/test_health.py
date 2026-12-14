"""
The health check, through the API, against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina AI and Ollama
faked at their HTTP edges. The Papers it counts are stored as the Ingestion stores them, then indexed with the indexing
module, as the DAG indexes them, or else, when there are too many to index, their Chunks are written straight into the
Index.
"""

import asyncio

from httpx import AsyncClient
from opensearchpy import OpenSearch, helpers
from src.db.interfaces.base import BaseDatabase

from tests.api.hanging_server import HangingServer
from tests.fake_ollama import Failure, FakeOllama
from tests.papers import chunk_index, content, hold_and_index, paper, words

HEALTH = "/api/v1/health"
# A request that reaches neither OpenSearch nor Ollama.
PAPERS = "/api/v1/papers/"


async def test_the_health_check_reports_the_papers_and_the_chunks_the_index_holds(
    client: AsyncClient, database: BaseDatabase
) -> None:
    await hold_and_index(
        database,
        # Two Chunks, one per section.
        paper("2411.00001", **content(("Method", words(300, about="method")), ("Results", words(300, about="result")))),
        # One Chunk, its title and abstract, as it has no Content.
        paper("2411.00002"),
    )

    response = await client.get(HEALTH)

    assert response.json()["services"]["opensearch"] == {
        "status": "healthy",
        "message": f"Index '{chunk_index()}' with 2 Papers and 3 Chunks",
    }


async def test_the_health_check_counts_every_paper_however_many_the_index_holds(
    client: AsyncClient, opensearch: OpenSearch
) -> None:
    index = chunk_index()
    # More Papers than OpenSearch counts the distinct values of exactly: above its precision threshold, 3,000 by default
    # and 40,000 at most, it counts them only approximately.
    arxiv_ids = [f"2411.{number:05d}" for number in range(40_001)]
    # Each Paper's first Chunk, and the first Paper's second, written straight into the Index, as indexing so many Papers
    # would take too long, each with no more than its Paper's arXiv ID.
    chunks = [(f"{arxiv_id}_0", arxiv_id) for arxiv_id in arxiv_ids] + [(f"{arxiv_ids[0]}_1", arxiv_ids[0])]
    helpers.bulk(
        opensearch, ({"_index": index, "_id": chunk_id, "_source": {"arxiv_id": arxiv_id}} for chunk_id, arxiv_id in chunks)
    )
    opensearch.indices.refresh(index=index)

    response = await client.get(HEALTH)

    assert response.json()["services"]["opensearch"]["message"] == f"Index '{index}' with 40001 Papers and 40002 Chunks"


async def test_the_health_check_reports_opensearch_unhealthy_when_the_index_is_missing(
    client: AsyncClient, opensearch: OpenSearch
) -> None:
    # OpenSearch still answers, and its cluster is healthy, but it cannot count the Papers of an index that does not exist.
    opensearch.indices.delete(index=chunk_index())

    response = await client.get(HEALTH)

    assert response.json()["services"]["opensearch"]["status"] == "unhealthy"


async def test_the_api_answers_another_request_while_the_health_check_waits_for_an_opensearch_that_does_not_answer(
    hanging_opensearch: HangingServer, client: AsyncClient
) -> None:
    async with hanging_opensearch.hanging() as asked:
        health = asyncio.create_task(client.get(HEALTH))
        # Well before opensearch-py's timeout, 10 seconds, which a health check that stalls the API would wait out first.
        async with asyncio.timeout(5):
            await asked.wait()
            papers = await client.get(PAPERS)

        assert (papers.status_code, health.done()) == (200, False)
    # OpenSearch then drops the health check's connection, so that the health check answers, and ends with the test.
    await health


async def test_the_health_check_reaches_ollama_through_the_apis_ollama_client(client: AsyncClient, ollama: FakeOllama) -> None:
    running = await client.get(HEALTH)
    ollama.keeps_failing(Failure.DOWN)
    down = await client.get(HEALTH)

    # The fake Ollama answered, then failed, so the health check reached it through the client the API built at startup.
    assert [response.json()["services"]["ollama"]["status"] for response in (running, down)] == ["healthy", "unhealthy"]


async def test_the_ping_endpoint_answers_404(client: AsyncClient) -> None:
    response = await client.get("/api/v1/ping")

    assert response.status_code == 404


async def test_the_health_check_reports_redis_healthy(client: AsyncClient) -> None:
    response = await client.get(HEALTH)

    # The disposable Redis requires a password, so the API reached it with the one its settings hold.
    assert response.json()["services"]["redis"] == {"status": "healthy", "message": "Connected successfully"}


async def test_with_redis_down_the_api_starts_and_the_health_check_reports_redis_unhealthy_and_the_status_degraded(
    redis_down: None, client: AsyncClient
) -> None:
    response = await client.get(HEALTH)

    body = response.json()
    # Degraded, as when Ollama is down, which still answers 200.
    assert (response.status_code, body["status"], body["services"]["redis"]["status"]) == (200, "degraded", "unhealthy")


async def test_with_redis_hanging_the_health_check_answers_the_same_within_about_a_second(
    hanging_redis: HangingServer, client: AsyncClient
) -> None:
    async with hanging_redis.hanging() as asked:
        # Half a second more than the API waits on Redis, which a client that waited longer, or retried, would outlast.
        async with asyncio.timeout(1.5):
            response = await client.get(HEALTH)

    body = response.json()
    # Redis was asked, and never answered.
    assert asked.is_set()
    assert (response.status_code, body["status"], body["services"]["redis"]["status"]) == (200, "degraded", "unhealthy")
