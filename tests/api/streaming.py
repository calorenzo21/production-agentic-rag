"""
A researcher's side of /stream and /stream-agentic, for the API tests of a question answered through either: the events
it sends, and a researcher who does something mid-stream, such as disconnecting, which the test client cannot do.
"""

import asyncio
import json
from typing import Any

from httpx import Response
from starlette.types import ASGIApp, Message, Scope

STREAM = "/api/v1/stream"


def post_scope(path: str) -> Scope:
    """
    A POST request's scope, as uvicorn builds it. Its ASGI version, 2.3, has a server tell the application that a client
    disconnected through http.disconnect only.
    """
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }


def researcher_asking(question: dict[str, Any]) -> asyncio.Queue[Message]:
    """
    What the researcher's connection brings the API: the question, then what the test puts after it, such as their
    disconnection. The test client cannot disconnect midway, as it waits for a response's whole body, so a test that needs
    the researcher to do something mid-stream drives the API through this.
    """
    received: asyncio.Queue[Message] = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": json.dumps(question).encode(), "more_body": False})
    return received


def events(response: Response) -> list[dict[str, Any]]:
    """The events of a server-sent event stream, each the JSON its data holds, in the order they came."""
    return events_in(response.content)


def events_in(body: bytes) -> list[dict[str, Any]]:
    """The events a part of a server-sent event stream holds, as a message of the response's body, in the order they came."""
    text = body.decode()
    sent = text.split("\n\n")
    # Each event ends with a blank line, so nothing comes after the last.
    assert sent.pop() == "", text
    assert all(event.startswith("data: ") for event in sent), text
    return [json.loads(event.removeprefix("data: ")) for event in sent]


async def leaving_after_the_first_piece(api: ASGIApp, question: dict[str, Any], path: str = STREAM) -> list[dict[str, Any]]:
    """
    Ask the question through /stream, or the path given, such as /stream-agentic's, as a researcher who disconnects once
    the first piece of text has been sent, and return the events sent until then. Ollama stalls after its first piece, so
    that the stream is still open.
    """
    received = researcher_asking(question)
    sent: list[dict[str, Any]] = []
    first_piece_sent = asyncio.Event()

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            sent.extend(events_in(message["body"]))
            if any("chunk" in event for event in sent):
                first_piece_sent.set()

    asking = asyncio.ensure_future(api(post_scope(path), received.get, send))
    # Well within the test, as an Ollama that kept generating would stall it.
    async with asyncio.timeout(5):
        await first_piece_sent.wait()
        received.put_nowait({"type": "http.disconnect"})
        await asking
    return sent
