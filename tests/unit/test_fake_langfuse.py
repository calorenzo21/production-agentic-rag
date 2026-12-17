"""
The fake Langfuse that the API's tests trace to, reached through the real SDK, as the API's tracer reaches it: its public
API through the fake's transport, and its OTLP endpoint at its address.
"""

from collections.abc import Iterator

import httpx
import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider

from tests.fake_langfuse import FakeLangfuse

TRACE_ID = "0123456789abcdef0123456789abcdef"


@pytest.fixture
def fake() -> Iterator[FakeLangfuse]:
    """The fake Langfuse, which stops listening after the test."""
    fake = FakeLangfuse()
    yield fake
    fake.stop()


@pytest.fixture
def sdk(fake: FakeLangfuse) -> Iterator[Langfuse]:
    """
    The SDK, with the fake's keys, at its address, its public API reached through the fake's transport, and a tracer
    provider of its own, so that it installs none for the whole process. It is shut down after the test.
    """
    tracer_provider = TracerProvider(shutdown_on_exit=False)
    with httpx.Client(transport=fake.transport) as http_client:
        client = Langfuse(
            public_key=fake.public_key,
            secret_key=fake.secret_key,
            base_url=fake.url,
            httpx_client=http_client,
            tracer_provider=tracer_provider,
        )
        yield client
        client.shutdown()
        tracer_provider.shutdown()


def test_a_score_the_sdk_sends_reaches_the_fake_and_the_sdk_takes_it_as_accepted(
    fake: FakeLangfuse, sdk: Langfuse, caplog: pytest.LogCaptureFixture
) -> None:
    sdk.create_score(name="user-feedback", value=1, trace_id=TRACE_ID, comment="Helpful")
    sdk.flush()

    assert [(score["traceId"], score["name"], score["value"], score["comment"]) for score in fake.scores] == [
        (TRACE_ID, "user-feedback", 1, "Helpful")
    ]
    # The SDK logs an error, and drops the batch, when Langfuse answers without the JSON body it expects.
    assert [record.getMessage() for record in caplog.records if record.name.startswith("langfuse")] == []
