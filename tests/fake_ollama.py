"""Ollama's API over HTTP, faked for the Ollama client, which the API tests reach through the API."""

import json
from enum import Enum
from typing import Any

import httpx

# The Answer each model writes unless the test chose another.
AN_ANSWER = "An Answer written from the Chunks [arXiv:2411.00001]."


class Failure(Enum):
    """A way Ollama fails a request."""

    # Ollama is not running, so it refuses every connection.
    DOWN = "down"
    # Ollama accepts the request, but does not answer within the client's timeout.
    TIMEOUT = "timeout"
    SERVER_ERROR = "server error"


class _Transport(httpx.MockTransport):
    """The network between an Ollama client and the fake Ollama. It tells when the client closes it."""

    closed = False

    async def aclose(self) -> None:
        self.closed = True


class FakeOllama:
    """
    Ollama's API over HTTP, as the native Ollama serves it. It tells its version through /api/version, which the health
    check asks for, and through /api/chat, a model writes the Answer the test chose, as the structured output the request
    asks for, or else as text. It holds every model but those the test says it
    lacks, fails every request once the test says so, and keeps the body of each chat request it received.
    """

    def __init__(self) -> None:
        self.answer = AN_ANSWER
        self.lacking: set[str] = set()
        self.failure: Failure | None = None
        self.chat_requests: list[dict[str, Any]] = []
        self.transport = _Transport(self._respond)

    def writes(self, answer: str) -> None:
        """Have every model write this Answer."""
        self.answer = answer

    def lacks(self, model: str) -> None:
        """Have Ollama not hold the model, as when it was never pulled."""
        self.lacking.add(model)

    def keeps_failing(self, failure: Failure) -> None:
        """Fail every request from now on."""
        self.failure = failure

    @property
    def closed(self) -> bool:
        """Whether a client that reaches it through its transport was closed, which closes the client's connections."""
        return self.transport.closed

    def _respond(self, request: httpx.Request) -> httpx.Response:
        if self.failure is Failure.DOWN:
            raise httpx.ConnectError("All connection attempts failed", request=request)
        if (request.method, request.url.path) == ("GET", "/api/version"):
            return httpx.Response(200, json={"version": "0.40.18"})
        if (request.method, request.url.path) != ("POST", "/api/chat"):
            return httpx.Response(404, text="404 page not found")
        body: dict[str, Any] = json.loads(request.content)
        self.chat_requests.append(body)
        if self.failure is Failure.TIMEOUT:
            raise httpx.ReadTimeout("Ollama did not answer in time", request=request)
        if self.failure is Failure.SERVER_ERROR:
            return httpx.Response(500, json={"error": "llama runner process has terminated"})
        model = body["model"]
        if model in self.lacking:
            # As the native Ollama answers it, 0.40.18 on the maintainer's Mac.
            return httpx.Response(404, json={"error": f"model '{model}' not found"})
        # Asked for a structured output, a model writes JSON that its schema allows.
        content = json.dumps({"answer": self.answer}) if "format" in body else self.answer
        return httpx.Response(
            200,
            json={
                "model": model,
                "created_at": "2026-12-08T12:00:00.000000Z",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "done_reason": "stop",
            },
        )
