"""Ollama's API over HTTP, faked for the Ollama client, which the API tests reach through the API."""

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from enum import Enum
from typing import Any

import httpx

# The Answer each model writes unless the test chose another, in the pieces of text a streamed Answer comes in.
AN_ANSWER_IN_PIECES = ("An Answer", " written from", " the Chunks", " [arXiv:2411.00001].")
# When the native Ollama's model runner fails mid-Answer, Ollama writes this, with its detail, as the stream's last line.
RUNNER_FAILED = "an error was encountered while running the model: unexpected EOF"
# The tokens a model reads and writes for a message, as Ollama counts them, prompt_eval_count and eval_count, unless the
# test chose others.
TOKEN_COUNTS = (512, 64)


class Failure(Enum):
    """A way Ollama fails a request."""

    # Ollama is not running, so it refuses every connection.
    DOWN = "down"
    # Ollama accepts the request, but does not answer within the client's timeout.
    TIMEOUT = "timeout"
    SERVER_ERROR = "server error"


class BreakOff(Enum):
    """A way Ollama breaks off a streamed Answer."""

    # Ollama stops, as when it is quit, so the connection closes before the stream ends.
    DISCONNECTS = "disconnects"
    # The model runner fails, so Ollama writes its error as the stream's last line, as the native Ollama does.
    REPORTS_AN_ERROR = "reports an error"


class _Transport(httpx.MockTransport):
    """The network between an Ollama client and the fake Ollama. It tells when the client closes it."""

    closed = False

    async def aclose(self) -> None:
        self.closed = True


class _Stream(httpx.AsyncByteStream):
    """
    The body of a streamed chat response, as Ollama writes it: a JSON line per piece of text of the Answer the fake's
    model writes, then one that says it is done, with the tokens the model read and wrote. It tells the fake when a client
    closes it before Ollama is through with it.
    """

    def __init__(
        self,
        fake: "FakeOllama",
        model: str,
        pieces: tuple[str, ...],
        token_counts: tuple[int, int],
        request: httpx.Request,
    ) -> None:
        self._fake = fake
        self._model = model
        self._pieces = pieces
        self._token_counts = token_counts
        self._request = request
        # Whether Ollama is through with the Answer, having written it whole, or broken it off.
        self._through = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        fake = self._fake
        for written, piece in enumerate(self._pieces):
            if fake.break_off is not None and written == fake.pieces_before_break_off:
                self._through = True
                if fake.break_off is BreakOff.DISCONNECTS:
                    raise httpx.RemoteProtocolError(
                        "peer closed connection without sending complete message body (incomplete chunked read)",
                        request=self._request,
                    )
                yield _line({"error": RUNNER_FAILED})
                return
            if fake.stalling and written == 1:
                await asyncio.Event().wait()
            yield self._piece(piece)
        self._through = True
        yield _line({**_reply(self._model, ""), **_done(*self._token_counts)})

    async def aclose(self) -> None:
        # Closing a response before Ollama is through with it closes its connection, which the native Ollama takes as
        # cancelling the generation.
        if not self._through:
            self._fake.generations_cancelled += 1

    def _piece(self, piece: str) -> bytes:
        """The line that holds a piece of text of the Answer."""
        return _line({**_reply(self._model, piece), "done": False})


class FakeOllama:
    """
    Ollama's API over HTTP, as the native Ollama serves it. It tells its version through /api/version, which the health
    check asks for, and through /api/chat, a model writes the Answer the test chose, or the message the test chose for that
    request, as the structured output the request asks for, or else as text, whole, or streamed in its pieces, one JSON
    line each, then a line that says it is done, or the structured output the test chose whole, such as a judgement's.
    Any model writes it but those the test says Ollama lacks, so that a test of a question need not say which models
    Ollama has. Through /api/tags, it lists only the models the test says it has, and through /api/show, it tells each
    one's capabilities, which the test chose, or completion alone for any other model, but for a model it lacks. It fails
    the next requests, or every request, or those to one path, once the test says so, though /api/version only when it
    is down, until the test says it recovers, breaks off or stalls every stream once the test says so, and keeps the body
    of each chat request it received. With a message written whole, and in the last line of a streamed one, it reports how
    many tokens the model read and wrote, as the native Ollama does, the counts the test chose for that request, or else
    the same for every request.
    """

    def __init__(self) -> None:
        self.pieces: tuple[str, ...] = AN_ANSWER_IN_PIECES
        # The messages the next chat requests' models write, one each, in order, before the Answer again, each with whether
        # it is written as the structured output the request asks for, or a structured output whole.
        self.next_messages: deque[tuple[str | dict[str, Any], bool]] = deque()
        # The tokens read and written of the next chat requests, one pair each, in order, before TOKEN_COUNTS again.
        self.next_token_counts: deque[tuple[int, int]] = deque()
        self.lacking: set[str] = set()
        # The models Ollama lists, in the order it lists them, each with its capabilities.
        self.listed: dict[str, tuple[str, ...]] = {}
        self.next_failures: deque[Failure | None] = deque()
        self.failure: Failure | None = None
        # The path of the requests that fail, or None when every request does.
        self.failing_path: str | None = None
        self.break_off: BreakOff | None = None
        self.pieces_before_break_off = 1
        self.stalling = False
        self.chat_requests: list[dict[str, Any]] = []
        self.generations_cancelled = 0
        self.transport = _Transport(self._respond)

    @property
    def answer(self) -> str:
        """The Answer every model writes."""
        return "".join(self.pieces)

    def writes(self, *pieces: str) -> None:
        """Have every model write the Answer these pieces of text make, in which a streamed Answer comes."""
        self.pieces = pieces

    def writes_next(self, *messages: str | dict[str, Any], as_structured_output: bool = True) -> None:
        """
        Have the models of the next chat requests write these messages, one each, in order, then the Answer again, as a
        model writes a standalone question before the Answer to a follow-up, or the agent's judgements before its Answer.
        A dict is a structured output whole, such as a judgement's, written as JSON. Not as structured output, each text
        is written as it is, whatever the request asks for, as when Ollama stops a model before its JSON is closed.
        """
        self.next_messages.extend((message, as_structured_output) for message in messages)

    def counts_tokens_next(self, *counts: tuple[int, int]) -> None:
        """
        Have Ollama count, for the next chat requests, one pair each, in order, these tokens read and written, which it
        reports as prompt_eval_count and eval_count, then TOKEN_COUNTS again.
        """
        self.next_token_counts.extend(counts)

    def lacks(self, model: str) -> None:
        """
        Have Ollama not hold the model, as when it was never pulled, or, for a model the test says it has, as when it was
        removed after /api/tags listed it.
        """
        self.lacking.add(model)

    def has(self, model: str, *capabilities: str) -> None:
        """
        Have Ollama list the model, in the order the test says it has them, with its capabilities, such as completion,
        which a model that writes text has, or embedding, which an embedding model such as bge-m3 has alone.
        """
        self.listed[model] = capabilities

    def fails_next(self, *failures: Failure | None) -> None:
        """
        Fail the next requests, one failure each, in order, then answer again. None answers its request, so that a later
        one fails, as when Ollama fails one of the agent's steps after answering those before it.
        """
        self.next_failures.extend(failures)

    def keeps_failing(self, failure: Failure, *, on: str | None = None) -> None:
        """Fail every request from now on, or only those to the path given, such as /api/show."""
        self.failure = failure
        self.failing_path = on

    def recovers(self) -> None:
        """Answer every request again from now on, as Ollama does once it is back."""
        self.failure = None
        self.failing_path = None

    def breaks_off(self, how: BreakOff, *, after: int = 1) -> None:
        """Break off every stream from now on, once it has written so many pieces of text, its first by default."""
        self.break_off = how
        self.pieces_before_break_off = after

    def stalls(self) -> None:
        """
        Stall every stream from now on after its first piece of text, as a model that takes long to write the next, until
        the client closes it.
        """
        self.stalling = True

    @property
    def closed(self) -> bool:
        """Whether a client that reaches it through its transport was closed, which closes the client's connections."""
        return self.transport.closed

    def _respond(self, request: httpx.Request) -> httpx.Response:
        failure = self._failure_for(request)
        if failure is Failure.DOWN:
            raise httpx.ConnectError("All connection attempts failed", request=request)
        route = (request.method, request.url.path)
        if route == ("GET", "/api/version"):
            return httpx.Response(200, json={"version": "0.40.18"})
        answer = {("GET", "/api/tags"): self._tags, ("POST", "/api/show"): self._show, ("POST", "/api/chat"): self._chat}
        if route not in answer:
            return httpx.Response(404, text="404 page not found")
        if route == ("POST", "/api/chat"):
            self.chat_requests.append(json.loads(request.content))
        if failure is Failure.TIMEOUT:
            raise httpx.ReadTimeout("Ollama did not answer in time", request=request)
        if failure is Failure.SERVER_ERROR:
            return httpx.Response(500, json={"error": "llama runner process has terminated"})
        return answer[route](request)

    def _failure_for(self, request: httpx.Request) -> Failure | None:
        if self.next_failures:
            return self.next_failures.popleft()
        return self.failure if self.failing_path in {None, request.url.path} else None

    def _tags(self, request: httpx.Request) -> httpx.Response:
        """
        What Ollama answers /api/tags with: the models it has, each by its name. Without the capabilities the native
        Ollama 0.40.18 adds, which Ollama's API reference does not list, so that the client reads them where the reference
        tells them, through /api/show.
        """
        return httpx.Response(200, json={"models": [{"name": model, "model": model} for model in self.listed]})

    def _show(self, request: httpx.Request) -> httpx.Response:
        """
        What Ollama answers /api/show with: a model's capabilities, among details the fake leaves out, those the test chose,
        or completion alone for a model the test did not list, as any model writes.
        """
        model = json.loads(request.content)["model"]
        if model in self.lacking:
            return _not_found(model)
        return httpx.Response(200, json={"capabilities": list(self.listed.get(model, ("completion",)))})

    def _chat(self, request: httpx.Request) -> httpx.Response:
        """What Ollama answers /api/chat with: the message the model wrote, whole, or streamed in its pieces."""
        body: dict[str, Any] = json.loads(request.content)
        model = body["model"]
        if model in self.lacking:
            return _not_found(model)
        # The message the test chose for this request, in one piece, or else the Answer.
        pieces, as_structured_output = self.pieces, True
        token_counts = self.next_token_counts.popleft() if self.next_token_counts else TOKEN_COUNTS
        if self.next_messages:
            message, as_structured_output = self.next_messages.popleft()
            # A structured output whole, such as a judgement's, as the model writes it.
            if isinstance(message, dict):
                return httpx.Response(200, json={**_reply(model, json.dumps(message)), **_done(*token_counts)})
            pieces = (message,)
        # Ollama streams unless the request says not to.
        if body.get("stream", True):
            stream = _Stream(self, model, pieces, token_counts, request)
            return httpx.Response(200, headers={"Content-Type": "application/x-ndjson"}, stream=stream)
        message = "".join(pieces)
        # Asked for a structured output, a model writes JSON that its schema allows: the message, in the property the
        # schema requires, such as a standalone question's question.
        asked_for_structured_output = "format" in body and as_structured_output
        content = json.dumps({body["format"]["required"][0]: message}) if asked_for_structured_output else message
        return httpx.Response(200, json={**_reply(model, content), **_done(*token_counts)})


def _not_found(model: str) -> httpx.Response:
    """What Ollama answers a request for a model it does not have with, as the native Ollama, 0.40.18 on the maintainer's Mac."""
    return httpx.Response(404, json={"error": f"model '{model}' not found"})


def _reply(model: str, content: str) -> dict[str, Any]:
    """What Ollama answers a chat request with: the model and the message it wrote, or part of it."""
    return {
        "model": model,
        "created_at": "2026-12-08T12:00:00.000000Z",
        "message": {"role": "assistant", "content": content},
    }


def _done(read: int, written: int) -> dict[str, Any]:
    """
    What Ollama adds to a message written whole, or to the last line of a streamed one: that it is done, and the tokens
    the model read and wrote, as prompt_eval_count and eval_count.
    """
    return {"done": True, "done_reason": "stop", "prompt_eval_count": read, "eval_count": written}


def _line(message: dict[str, Any]) -> bytes:
    """A JSON line of a streamed response."""
    return json.dumps(message).encode() + b"\n"
