import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter
from sqlalchemy import text

from ..dependencies import CacheDep, DatabaseDep, LangfuseDep, OllamaDep, OpenSearchDep, SettingsDep
from ..schemas.api.health import HealthResponse, ServiceStatus

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    settings: SettingsDep,
    database: DatabaseDep,
    opensearch_client: OpenSearchDep,
    ollama_client: OllamaDep,
    cache_client: CacheDep,
    langfuse_tracer: LangfuseDep,
) -> HealthResponse:
    """Comprehensive health check endpoint for monitoring and load balancer probes.

    :returns: Service health status with version and connectivity checks
    :rtype: HealthResponse
    """
    services: dict[str, ServiceStatus] = {}
    overall_status = "ok"

    def _check_service(name: str, check_func: Callable[..., ServiceStatus], *args: Any, **kwargs: Any) -> ServiceStatus | None:
        """Helper to standardize service health checks."""
        try:
            if kwargs.get("is_async"):
                # Handle async functions separately in the calling code
                return check_func(*args)
            result = check_func(*args)
            services[name] = result
            if result.status != "healthy":
                nonlocal overall_status
                overall_status = "degraded"
        except Exception as e:
            services[name] = ServiceStatus(status="unhealthy", message=str(e))
            overall_status = "degraded"
        return None

    # Database check
    def _check_database() -> ServiceStatus:
        with database.get_session() as session:
            session.execute(text("SELECT 1"))
        return ServiceStatus(status="healthy", message="Connected successfully")

    # OpenSearch check
    def _check_opensearch() -> ServiceStatus:
        if not opensearch_client.health_check():
            return ServiceStatus(status="unhealthy", message="Not responding")
        stats = opensearch_client.get_index_stats()
        # Unlike the course's, it reports how many Papers the Index holds too, and calls its documents what they are,
        # Chunks. When OpenSearch cannot count the Papers, as when the Index does not exist, OpenSearch is unhealthy
        # (README.md).
        paper_count = opensearch_client.count_papers()
        return ServiceStatus(
            status="healthy",
            message=(
                f"Index '{stats.get('index_name', 'unknown')}' with {paper_count} Papers and "
                f"{stats.get('document_count', 0)} Chunks"
            ),
        )

    # Run synchronous checks. Unlike the course's, in a worker thread, so that while they wait for PostgreSQL or
    # OpenSearch, the worker's other requests do not wait with them (README.md).
    await asyncio.to_thread(_check_service, "database", _check_database)
    await asyncio.to_thread(_check_service, "opensearch", _check_opensearch)

    # Handle Ollama async check separately. Unlike the course's, with the API's Ollama client, rather than one built for each
    # health check, which would hold its connections open until collected, as the client no longer closes them after
    # each request (README.md).
    try:
        ollama_health = await ollama_client.health_check()
        services["ollama"] = ServiceStatus(status=ollama_health["status"], message=ollama_health["message"])
        if ollama_health["status"] != "healthy":
            overall_status = "degraded"
    except Exception as e:
        services["ollama"] = ServiceStatus(status="unhealthy", message=str(e))
        overall_status = "degraded"

    # Not in the course's, though the course's README says it reports the cache. The cache's client is asynchronous, and
    # waits 1 second at most without retrying, so a Redis that is down or hangs degrades the status within about a second
    # (README.md).
    try:
        await cache_client.redis.ping()
        services["redis"] = ServiceStatus(status="healthy", message="Connected successfully")
    except Exception as e:
        services["redis"] = ServiceStatus(status="unhealthy", message=str(e))
        overall_status = "degraded"

    # Not in the course's. Whether Langfuse answers and accepts the project's keys, which the SDK checks by asking
    # Langfuse's public API for their project. The SDK's call blocks, so it runs in a worker thread too. With tracing off,
    # nothing needs Langfuse, so it does not degrade the status (README.md).
    def _check_langfuse(langfuse: Any) -> ServiceStatus:
        langfuse.auth_check()
        return ServiceStatus(status="healthy", message="Connected successfully")

    if langfuse_tracer.client is None:
        services["langfuse"] = ServiceStatus(status="off", message="Tracing disabled or missing credentials")
    else:
        await asyncio.to_thread(_check_service, "langfuse", _check_langfuse, langfuse_tracer.client)

    return HealthResponse(
        status=overall_status,
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
