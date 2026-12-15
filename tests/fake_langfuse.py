"""Langfuse's public API over HTTP, faked for the Langfuse SDK, which the API tests reach through the API's tracer."""

import base64
import json
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import httpx

# The project the fake holds, as the stack's Langfuse creates it at its first start.
PROJECT = {"id": "agentic-rag", "name": "Agentic RAG", "metadata": {}}


class Failure(Enum):
    """A way Langfuse fails a request."""

    # Langfuse is not running, so it refuses every connection: it does not answer.
    DOWN = "down"
    SERVER_ERROR = "server error"


@dataclass
class Observation:
    """A span, a generation or an event, as the events that created and updated it left it."""

    id: str
    # span, generation or event
    type: str
    name: str | None = None
    input: Any = None
    output: Any = None
    metadata: Any = None
    level: str | None = None
    status_message: str | None = None
    model: str | None = None
    usage: Any = None
    ended: bool = False


@dataclass
class Trace:
    """A trace, as the events that created and updated it left it, with its observations in the order created."""

    id: str
    name: str | None = None
    input: Any = None
    output: Any = None
    metadata: Any = None
    session_id: str | None = None
    user_id: str | None = None
    observations: list[Observation] = field(default_factory=list)


# The fields of an event's body that the fake records, by the names the SDK sends them with.
TRACE_FIELDS = {
    "name": "name",
    "input": "input",
    "output": "output",
    "metadata": "metadata",
    "sessionId": "session_id",
    "userId": "user_id",
}
OBSERVATION_FIELDS = {
    "name": "name",
    "input": "input",
    "output": "output",
    "metadata": "metadata",
    "level": "level",
    "statusMessage": "status_message",
    "model": "model",
    "usage": "usage",
}


class FakeLangfuse:
    """
    Langfuse's public API over HTTP, as the Langfuse v3 server serves the SDK v2. It holds one project, with its keys, for
    which it lists that project through /api/public/projects, which the health check asks for, and receives the SDK's
    ingestion batches through /api/public/ingestion, recording each trace, span, generation and event they create or
    update. It refuses any other keys, as the real one does, and fails every request, or answers it late, once the test says so.
    """

    def __init__(self) -> None:
        # The project's keys, in the format make setup generates them in.
        self.public_key = f"pk-lf-{secrets.token_hex(24)}"
        self.secret_key = f"sk-lf-{secrets.token_hex(24)}"
        self.failure: Failure | None = None
        # How long it takes to answer each request, in seconds.
        self.delay = 0.0
        self._traces: dict[str, Trace] = {}
        self._observations: dict[str, Observation] = {}
        self.transport = httpx.MockTransport(self._respond)

    @property
    def traces(self) -> list[Trace]:
        """The traces received, in the order they were created."""
        return list(self._traces.values())

    def keeps_failing(self, failure: Failure) -> None:
        """Fail every request from now on."""
        self.failure = failure

    def answers_after(self, *, seconds: float) -> None:
        """
        Answer every request from now on only so many seconds after it is sent, receiving what it holds only then, as a
        Langfuse under load does.
        """
        self.delay = seconds

    def _respond(self, request: httpx.Request) -> httpx.Response:
        # In the thread the SDK sends from, or the health check's worker thread, so that no other request waits.
        time.sleep(self.delay)
        if self.failure is Failure.DOWN:
            raise httpx.ConnectError("All connection attempts failed", request=request)
        if self.failure is Failure.SERVER_ERROR:
            return httpx.Response(500, json={"message": "Internal Server Error"})
        if not self._accepts_the_keys_of(request):
            return httpx.Response(401, json={"message": "Invalid credentials"})
        route = (request.method, request.url.path)
        if route == ("GET", "/api/public/projects"):
            return httpx.Response(200, json={"data": [PROJECT]})
        if route == ("POST", "/api/public/ingestion"):
            return self._ingest(json.loads(request.content)["batch"])
        return httpx.Response(404, json={"message": "Not found"})

    def _accepts_the_keys_of(self, request: httpx.Request) -> bool:
        """Whether the request logs in with the project's keys, as the SDK does, through basic authentication."""
        expected = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
        return request.headers.get("authorization") == f"Basic {expected}"

    def _ingest(self, batch: list[dict[str, Any]]) -> httpx.Response:
        """Record each event of the batch, and answer as Langfuse does, with a status for each."""
        for event in batch:
            kind, _, _ = event["type"].partition("-")
            body = event["body"]
            if kind == "trace":
                self._record(self._trace(body["id"]), body, TRACE_FIELDS)
            elif kind in ("span", "generation", "event"):
                observation = self._observations.get(body["id"])
                if observation is None:
                    observation = self._observations[body["id"]] = Observation(id=body["id"], type=kind)
                    self._trace(body["traceId"]).observations.append(observation)
                self._record(observation, body, OBSERVATION_FIELDS)
                observation.ended = observation.ended or "endTime" in body
        return httpx.Response(207, json={"successes": [{"id": event["id"], "status": 201} for event in batch], "errors": []})

    def _trace(self, trace_id: str) -> Trace:
        """The trace with this id, recorded before its own event if an observation of it comes first."""
        if trace_id not in self._traces:
            self._traces[trace_id] = Trace(id=trace_id)
        return self._traces[trace_id]

    @staticmethod
    def _record(record: Trace | Observation, body: dict[str, Any], fields: dict[str, str]) -> None:
        """Record the fields the body holds, as an update leaves the others as they were."""
        for name, attribute in fields.items():
            if name in body:
                setattr(record, attribute, body[name])
