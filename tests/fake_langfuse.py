"""
Langfuse faked at its edges for the Langfuse SDK v5, which the API tests reach through the API's tracer: its OTLP
endpoint, on a local socket, which the SDK sends spans to through requests, and its public API, through the HTTP transport
the tracer's factory takes, which the SDK checks the keys and sends scores with.
"""

import base64
import gzip
import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest, ExportTraceServiceResponse
from opentelemetry.proto.common.v1.common_pb2 import AnyValue

# The project the fake holds, in its organisation, as the stack's Langfuse creates them at its first start. The SDK's check
# of the keys requires the organisation.
PROJECT = {
    "id": "agentic-rag",
    "name": "Agentic RAG",
    "organization": {"id": "rag-organization", "name": "RAG Organization"},
    "metadata": {},
}
# Where the SDK sends spans, under the base_url it is given.
OTLP_PATH = "/api/public/otel/v1/traces"
# The prefixes of the attributes that hold an observation's metadata, and its trace's, each key in an attribute of its own,
# its value encoded as JSON.
OBSERVATION_METADATA = "langfuse.observation.metadata."
TRACE_METADATA = "langfuse.trace.metadata."
# The attribute that holds its trace's tags, a list of strings.
TRACE_TAGS = "langfuse.trace.tags"


class Failure(Enum):
    """A way Langfuse fails a request."""

    # Langfuse is not running, so it refuses every connection: it does not answer.
    DOWN = "down"
    SERVER_ERROR = "server error"
    # Langfuse accepts every request, but never answers it.
    HANGS = "hangs"


@dataclass
class Observation:
    """A span, a generation or an event, as the SDK wrote it into the OpenTelemetry span it sent once it ended."""

    id: str
    parent_id: str | None
    name: str
    # When it began, in nanoseconds.
    start: int
    # span, generation or event
    type: str | None = None
    input: Any = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    level: str | None = None
    status_message: str | None = None
    model: str | None = None
    usage: Any = None
    # What the SDK's propagation of attributes wrote into it: its trace's session, user, metadata and tags.
    session_id: str | None = None
    user_id: str | None = None
    trace_metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class Trace:
    """
    A trace, rebuilt from its spans as Langfuse rebuilds it: its root is the span with no parent, whose name, input and
    output are the trace's, and its other observations are in the order they began.
    """

    id: str
    root: Observation
    observations: list[Observation]

    @property
    def spans(self) -> list[Observation]:
        """Every span of the trace, its root first."""
        return [self.root, *self.observations]

    @property
    def name(self) -> str:
        """The trace's name, its root span's."""
        return self.root.name

    @property
    def input(self) -> Any:
        """The trace's input, its root span's."""
        return self.root.input

    @property
    def output(self) -> Any:
        """The trace's output, its root span's."""
        return self.root.output

    @property
    def session_id(self) -> str | None:
        """The trace's session, which its root span carries."""
        return self.root.session_id

    @property
    def user_id(self) -> str | None:
        """The trace's user, which its root span carries."""
        return self.root.user_id

    @property
    def metadata(self) -> dict[str, Any]:
        """The trace's metadata, which any span of the trace may write."""
        merged: dict[str, Any] = {}
        for span in self.spans:
            merged.update(span.trace_metadata)
        return merged


class _Transport(httpx.MockTransport):
    """The network between the tracer's HTTP client and the fake's public API. It tells when the client closes it."""

    closed = False

    def close(self) -> None:
        self.closed = True


class _Server(ThreadingHTTPServer):
    """The OTLP endpoint's server, which answers each request in a thread of its own, through its fake."""

    daemon_threads = True

    def __init__(self, fake: "FakeLangfuse") -> None:
        # A free port, on loopback alone.
        super().__init__(("127.0.0.1", 0), _Handler)
        self.fake = fake


class _Handler(BaseHTTPRequestHandler):
    """A request to the OTLP endpoint, which the fake answers."""

    server: _Server

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        # The SDK v5 compresses each export with gzip.
        if self.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        status = self.server.fake._export(self.path, self.headers.get("Authorization"), body)
        if status is None:
            # Never answered: the connection closes once the fake stops.
            self.close_connection = True
            return
        response = ExportTraceServiceResponse().SerializeToString() if status == 200 else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format: str, *args: Any) -> None:
        """Log nothing, as the tests read what the fake recorded instead."""


class FakeLangfuse:
    """
    Langfuse, as the Langfuse v4 server serves the SDK v5. It holds one project, with its keys. Its OTLP endpoint listens on
    a free port of 127.0.0.1, where the tracer's base_url points, and records the spans of each export it receives,
    compressed with gzip, which the SDK sends through requests, which cannot use an httpx transport. Its public API is
    served through the transport the tracer's factory takes: it lists the project through /api/public/projects, which the
    SDK's check of the keys asks for, and records the scores the SDK sends to /api/public/scores. It refuses any other keys,
    as the real one does, and fails every request, or answers it late, once the test says so.
    """

    def __init__(self) -> None:
        # Fresh keys for each fake, in the format make setup generates them in, as the SDK keeps one client per public key,
        # and a client built again with the same key after a shutdown reuses the one shut down.
        self.public_key = f"pk-lf-{secrets.token_hex(24)}"
        self.secret_key = f"sk-lf-{secrets.token_hex(24)}"
        self.failure: Failure | None = None
        # How long it takes to answer each request, in seconds.
        self.delay = 0.0
        self._spans: list[tuple[str, Observation]] = []
        self._scores: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        # Set once the fake stops, which releases the requests it holds without an answer.
        self._stopped = threading.Event()
        self.transport = _Transport(self._respond)
        self._server = _Server(self)
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    @property
    def url(self) -> str:
        """The base URL the SDK reaches Langfuse at, where its OTLP endpoint listens."""
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    @property
    def closed(self) -> bool:
        """Whether a client that reaches its public API through its transport was closed, which closes its connections."""
        return self.transport.closed

    @property
    def traces(self) -> list[Trace]:
        """The traces received, each rebuilt from its spans, in the order their roots began."""
        with self._lock:
            spans = list(self._spans)
        by_trace: dict[str, list[Observation]] = {}
        for trace_id, observation in spans:
            by_trace.setdefault(trace_id, []).append(observation)
        traces = []
        for trace_id, observations in by_trace.items():
            roots = [observation for observation in observations if observation.parent_id is None]
            assert len(roots) == 1, f"Trace {trace_id} has {len(roots)} roots: {roots}"
            others = sorted((observation for observation in observations if observation.parent_id), key=lambda o: o.start)
            traces.append(Trace(id=trace_id, root=roots[0], observations=others))
        return sorted(traces, key=lambda trace: trace.root.start)

    @property
    def scores(self) -> list[dict[str, Any]]:
        """The scores received, each as the SDK sent it, by the API's names for its fields, such as traceId."""
        with self._lock:
            return list(self._scores)

    def keeps_failing(self, failure: Failure) -> None:
        """Fail every request from now on."""
        self.failure = failure
        if failure is Failure.DOWN:
            # So that the OTLP endpoint refuses every connection.
            self._stop_listening()

    def answers_after(self, *, seconds: float) -> None:
        """
        Answer every request from now on only so many seconds after it is sent, receiving what it holds only then, as a
        Langfuse under load does.
        """
        self.delay = seconds

    def stop(self) -> None:
        """Stop listening, and release the requests held without an answer."""
        self._stopped.set()
        self._stop_listening()

    def _stop_listening(self) -> None:
        """Stop the OTLP endpoint's server, so that it refuses every connection."""
        self._server.shutdown()
        self._server.server_close()

    def _export(self, path: str, authorization: str | None, body: bytes) -> int | None:
        """
        Record the spans of an export to the OTLP endpoint, in the thread its server answers it in, so that no other request
        waits, and return the status to answer with, or None to never answer.
        """
        time.sleep(self.delay)
        if self.failure is Failure.HANGS:
            self._stopped.wait()
            return None
        if self.failure is Failure.SERVER_ERROR:
            return 500
        if authorization != self._basic_authorization:
            return 401
        if path != OTLP_PATH:
            return 404
        export = ExportTraceServiceRequest()
        export.ParseFromString(body)
        received = [
            (span.trace_id.hex(), _observation(span))
            for resource_spans in export.resource_spans
            for scope_spans in resource_spans.scope_spans
            for span in scope_spans.spans
        ]
        with self._lock:
            self._spans.extend(received)
        return 200

    def _respond(self, request: httpx.Request) -> httpx.Response:
        """Answer a request to the public API, in the thread the SDK sends it from, or the health check's worker thread."""
        time.sleep(self.delay)
        if self.failure is Failure.DOWN:
            raise httpx.ConnectError("All connection attempts failed", request=request)
        if self.failure is Failure.HANGS:
            # Until the client gives up, as the transport has no timeout of its own.
            self._stopped.wait(request.extensions.get("timeout", {}).get("read"))
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        if self.failure is Failure.SERVER_ERROR:
            return httpx.Response(500, json={"message": "Internal Server Error"})
        if request.headers.get("authorization") != self._basic_authorization:
            return httpx.Response(401, json={"message": "Invalid credentials"})
        if (request.method, request.url.path) == ("GET", "/api/public/projects"):
            return httpx.Response(200, json={"data": [PROJECT]})
        if (request.method, request.url.path) == ("POST", "/api/public/scores"):
            # In batches, as a JSON array. The SDK drops a batch answered without this JSON body, logging an error.
            with self._lock:
                self._scores.extend(json.loads(request.content))
            return httpx.Response(202, json={"message": "Accepted"})
        return httpx.Response(404, json={"message": "Not found"})

    @property
    def _basic_authorization(self) -> str:
        """How a request logs in with the project's keys, as the SDK does, through basic authentication."""
        return "Basic " + base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()


def _observation(span: Any) -> Observation:
    """The observation the SDK wrote into an OpenTelemetry span, from the attributes it set."""
    attributes = {attribute.key: _value(attribute.value) for attribute in span.attributes}
    return Observation(
        id=span.span_id.hex(),
        parent_id=span.parent_span_id.hex() or None,
        name=span.name,
        start=span.start_time_unix_nano,
        type=attributes.get("langfuse.observation.type"),
        input=_json(attributes.get("langfuse.observation.input")),
        output=_json(attributes.get("langfuse.observation.output")),
        metadata=_metadata(attributes, OBSERVATION_METADATA),
        level=attributes.get("langfuse.observation.level"),
        status_message=attributes.get("langfuse.observation.status_message"),
        model=attributes.get("langfuse.observation.model.name"),
        usage=_json(attributes.get("langfuse.observation.usage_details")),
        session_id=attributes.get("session.id"),
        user_id=attributes.get("user.id"),
        trace_metadata=_metadata(attributes, TRACE_METADATA),
        tags=attributes.get(TRACE_TAGS, []),
    )


def _value(value: AnyValue) -> Any:
    """An attribute's value, as OpenTelemetry encodes it."""
    kind = value.WhichOneof("value")
    if kind == "array_value":
        return [_value(item) for item in value.array_value.values]
    if kind == "kvlist_value":
        return {item.key: _value(item.value) for item in value.kvlist_value.values}
    return getattr(value, kind) if kind else None


def _json(text: Any) -> Any:
    """A value the SDK serialised as JSON, or a text it sent as it is, as Langfuse reads it."""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _metadata(attributes: dict[str, Any], prefix: str) -> dict[str, Any]:
    """
    The metadata in the attributes whose keys begin with the prefix, by the rest of their keys, each value decoded from the
    JSON the SDK v5 encodes it as, strings included, as Langfuse decodes it.
    """
    return {key.removeprefix(prefix): json.loads(value) for key, value in attributes.items() if key.startswith(prefix)}
