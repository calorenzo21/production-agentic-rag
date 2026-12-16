"""API test configuration and fixtures."""

from collections.abc import AsyncIterator, Iterator
from functools import partial
from urllib.parse import urlsplit

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from opensearchpy import OpenSearch
from redis import Redis
from sqlalchemy import text
from src import main
from src.config import get_settings
from src.db.interfaces.base import BaseDatabase
from src.services.embeddings.factory import make_embeddings_service
from src.services.langfuse.factory import make_langfuse_tracer
from src.services.ollama.factory import make_ollama_client
from starlette.types import ASGIApp

from tests.api.hanging_server import HangingServer
from tests.fake_jina import FakeJina
from tests.fake_langfuse import FakeLangfuse
from tests.fake_ollama import FakeOllama


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """Async backend for testing."""
    return "asyncio"


@pytest.fixture(autouse=True)
def api_reaching_the_fake_jina(jina: FakeJina, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The API builds its Jina client at startup with the factory, which takes the transport the client reaches Jina
    through. In every API test, it passes the fake Jina's, so that no API test reaches the real Jina.
    """
    monkeypatch.setattr(main, "make_embeddings_service", partial(make_embeddings_service, transport=jina.transport))


@pytest.fixture
def ollama() -> FakeOllama:
    """Ollama, faked at its HTTP edge, which an Ollama client reaches through the fake's transport."""
    return FakeOllama()


@pytest.fixture(autouse=True)
def api_reaching_the_fake_ollama(ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The API builds its Ollama client at startup with the factory, which takes the transport the client reaches Ollama
    through. In every API test, it passes the fake Ollama's, so that no API test needs Ollama, a model or the network.
    """
    monkeypatch.setattr(main, "make_ollama_client", partial(make_ollama_client, transport=ollama.transport))


@pytest.fixture
def langfuse() -> Iterator[FakeLangfuse]:
    """
    Langfuse, faked at its edges: its OTLP endpoint on a local socket, which the SDK sends spans to, and its public API,
    which the API's tracer reaches through the fake's transport. It stops listening after the test.
    """
    fake = FakeLangfuse()
    yield fake
    fake.stop()


@pytest.fixture(autouse=True)
def api_reaching_the_fake_langfuse(langfuse: FakeLangfuse, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The API builds its tracer at startup with the factory, which takes the transport the SDK reaches Langfuse's public API
    through. In every API test, it passes the fake Langfuse's, so that no API test reaches a real Langfuse.
    """
    monkeypatch.setattr(main, "make_langfuse_tracer", partial(make_langfuse_tracer, transport=langfuse.transport))


@pytest.fixture
def tracing(langfuse: FakeLangfuse, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeLangfuse]:
    """
    Tracing on, with the keys of the fake Langfuse's project, at its address, where its OTLP endpoint listens. .env.test
    leaves it off, so that only the tests that turn it on start the SDK's threads. The API reads the settings once per
    process, so they are read again at its next startup, and again after the test.
    """
    monkeypatch.setenv("LANGFUSE__ENABLED", "true")
    monkeypatch.setenv("LANGFUSE__HOST", langfuse.url)
    monkeypatch.setenv("LANGFUSE__PUBLIC_KEY", langfuse.public_key)
    monkeypatch.setenv("LANGFUSE__SECRET_KEY", langfuse.secret_key)
    get_settings.cache_clear()
    yield langfuse
    get_settings.cache_clear()


@pytest.fixture
def ollama_model_named_otherwise(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """
    OLLAMA_MODEL names another model than the one the course's request fixes, llama3.2:1b. The API reads the settings
    once per process, so they are read again at its next startup, and again after the test.
    """
    model = "qwen2.5:7b"
    monkeypatch.setenv("OLLAMA_MODEL", model)
    get_settings.cache_clear()
    yield model
    get_settings.cache_clear()


@pytest.fixture
def hanging_opensearch(opensearch_down: None) -> HangingServer:
    """
    OpenSearch, which the test makes hang. Until then it is down, as opensearch_down makes it, so that the API starts at
    once, where a hanging OpenSearch would keep its startup waiting for opensearch-py's timeout, 10 seconds.
    """
    address = urlsplit(get_settings().opensearch.host)
    return HangingServer(address.hostname, address.port)


@pytest.fixture
def hanging_redis(redis_down: None) -> HangingServer:
    """Redis, which the test makes hang. Until then it is down, as redis_down makes it."""
    settings = get_settings().redis
    return HangingServer(settings.host, settings.port)


@pytest.fixture
def postgresql_refusing_answers(database: BaseDatabase) -> Iterator[None]:
    """
    PostgreSQL fails to save any Answer, through a trigger that raises on each, so that saving fails with an error none of
    the API's own exceptions names. The trigger is dropped after the test, before the tables are emptied.
    """
    with database.get_session() as session:
        session.execute(
            text(
                "CREATE FUNCTION refuse_an_answer() RETURNS trigger LANGUAGE plpgsql "
                "AS $$ BEGIN RAISE EXCEPTION 'PostgreSQL refuses the Answer'; END $$"
            )
        )
        session.execute(
            text("CREATE TRIGGER refuse_answers BEFORE INSERT ON answers FOR EACH ROW EXECUTE FUNCTION refuse_an_answer()")
        )
        session.commit()
    yield
    with database.get_session() as session:
        session.execute(text("DROP TRIGGER refuse_answers ON answers"))
        session.execute(text("DROP FUNCTION refuse_an_answer()"))
        session.commit()


@pytest.fixture
async def api(database: BaseDatabase, opensearch: OpenSearch, redis: Redis) -> AsyncIterator[ASGIApp]:
    """
    The API, started. It connects at startup, and creates the Index, so it starts once the disposable PostgreSQL and
    OpenSearch are set up. It reaches the disposable Redis, the fake Jina and the fake Ollama.
    """
    async with LifespanManager(main.app) as manager:
        yield manager.app


@pytest.fixture
async def client(api: ASGIApp) -> AsyncIterator[AsyncClient]:
    """HTTP client for API testing. It returns each response once the API has sent its whole body."""
    async with AsyncClient(transport=ASGITransport(app=api), base_url="http://test") as client:
        yield client
