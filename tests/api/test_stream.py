"""
A question answered through /stream, as the Answer is generated, against a real PostgreSQL and OpenSearch, both
disposable, with Jina AI and Ollama faked at their HTTP edges. The Papers whose Chunks an Answer is written from are
stored as the Ingestion stores them, then indexed with the indexing module, as the DAG indexes them.
"""

import asyncio
import json
import uuid
from typing import Any

import pytest
from httpx import AsyncClient, Response
from src.db.interfaces.base import BaseDatabase
from starlette.types import ASGIApp, Message, Scope

from tests.fake_ollama import BreakOff, FakeOllama
from tests.fake_ollama import Failure as OllamaFailure
from tests.papers import content, hold_and_index, paper, words

STREAM = "/api/v1/stream"
ASK = "/api/v1/ask"
# A question asked by words alone, so that the Chunks it matches come back in the order of their BM25 scores.
BY_WORDS_ALONE = {"use_hybrid": False}
# What the API answers when OpenSearch fails the Search, whatever the failure, so that its text never reaches the caller.
SEARCH_UNAVAILABLE = {"detail": "Search service is currently unavailable"}
# What the API answers when Ollama does not answer or fails, whatever the failure, so that its text never reaches the caller.
LLM_UNAVAILABLE = {"detail": "LLM service is currently unavailable"}
# The event that ends a stream that fails once open, whatever the failure, so that its text never reaches the caller.
ANSWER_FAILED = {"error": "Failed to complete the answer"}
# What the API answers a question in a Conversation that PostgreSQL does not hold.
CONVERSATION_NOT_FOUND = {"detail": "Conversation not found"}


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


async def leaving_after_the_first_piece(api: ASGIApp, question: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Ask the question through /stream as a researcher who disconnects once the first piece of text has been sent, and
    return the events sent until then. Ollama stalls after its first piece, so that the stream is still open.
    """
    received = researcher_asking(question)
    sent: list[dict[str, Any]] = []
    first_piece_sent = asyncio.Event()

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            sent.extend(events_in(message["body"]))
            if any("chunk" in event for event in sent):
                first_piece_sent.set()

    asking = asyncio.ensure_future(api(post_scope(STREAM), received.get, send))
    # Well within the test, as an Ollama that kept generating would stall it.
    async with asyncio.timeout(5):
        await first_piece_sent.wait()
        received.put_nowait({"type": "http.disconnect"})
        await asking
    return sent


async def test_the_answer_comes_in_the_course_events_with_its_sources_as_papers_in_the_first(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    ollama.writes("Attention", " weighs each word", " [arXiv:2411.00002].")
    await hold_and_index(
        database,
        paper("2411.00001", **content(("Method", words(300, about="method") + " attention"))),
        # Its one Chunk matches best. The curator holds it at its second Version.
        paper("2411.00002", version=2, **content(("Evaluation", words(300, about="evaluation") + " attention attention"))),
    )

    response = await client.post(STREAM, json={"query": "attention", "top_k": 10, **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    sent = events(response)
    # A new Conversation's, as the question gave none.
    sent[0].pop("conversation_id")
    assert sent == [
        {
            "sources": [
                {"arxiv_id": "2411.00002", "title": "The title of 2411.00002", "pdf_url": "https://arxiv.org/pdf/2411.00002v2"},
                {"arxiv_id": "2411.00001", "title": "The title of 2411.00001", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"},
            ],
            "chunks_used": 2,
            "search_mode": "bm25",
            "search_query": "attention",
        },
        {"chunk": "Attention"},
        {"chunk": " weighs each word"},
        {"chunk": " [arXiv:2411.00002]."},
        {"answer": "Attention weighs each word [arXiv:2411.00002].", "done": True},
    ]


async def test_ollama_receives_the_prompt_of_ask_as_free_text_with_the_course_sampling_in_a_context_of_16384_tokens(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        paper("2411.00001", title="Attention in transformers", abstract="Attention weighs words."),
        paper("2411.00002", title="Recurrent networks", abstract="Some attention."),
    )

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})
    await client.post(STREAM, json={"query": "attention", **BY_WORDS_ALONE})

    asked, streamed = ollama.chat_requests
    # The course's system prompt, then the Chunks and the question, as /ask's tests find them.
    assert streamed["messages"] == asked["messages"]
    # Free text, where /ask asks for the course's structured output. The course's temperature and top_p, which Ollama
    # applies only among the options, and the context, fixed, which Ollama would otherwise choose from the memory available.
    assert ("format" in streamed, streamed.get("options")) == (False, {"temperature": 0.7, "top_p": 0.9, "num_ctx": 16384})


async def test_the_stream_is_declared_as_a_server_sent_event_stream(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    response = await client.post(STREAM, json={"query": "attention"})

    # Where the course's declares text/plain, which a client of server-sent events does not read as a stream of them.
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"


async def test_a_question_answers_503_without_the_exceptions_text_when_opensearch_does_not_answer(
    opensearch_down: None, client: AsyncClient, ollama: FakeOllama
) -> None:
    response = await client.post(STREAM, json={"query": "attention"})

    # Where the course's answers 200, with a stream whose one event says that the Search service is unavailable.
    assert (response.status_code, response.json(), ollama.chat_requests) == (503, SEARCH_UNAVAILABLE, [])


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_question_answers_503_without_the_exceptions_text_when_ollama_does_not_answer_or_fails_before_its_first_piece(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.keeps_failing(failure)

    response = await client.post(STREAM, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_a_question_answers_503_without_the_exceptions_text_when_ollama_breaks_off_before_its_first_piece(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.breaks_off(how, after=0)

    response = await client.post(STREAM, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_question_answers_422_naming_a_model_ollama_does_not_have(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.lacks("llama3.2:3b")

    response = await client.post(STREAM, json={"query": "attention", "model": "llama3.2:3b"})

    assert (response.status_code, response.json()) == (422, {"detail": "Ollama does not have the model 'llama3.2:3b'"})


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_when_ollama_breaks_off_mid_stream_the_stream_ends_with_an_error_event_without_the_exceptions_text(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs each word.")
    ollama.breaks_off(how)

    response = await client.post(STREAM, json={"query": "attention"})

    # Opened once the first piece of text came, so 200, and never done.
    assert response.status_code == 200, response.text
    *_, last_piece, error = events(response)
    assert (last_piece, error) == ({"chunk": "Attention"}, ANSWER_FAILED)


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_when_ollama_breaks_off_a_first_question_mid_stream_its_conversation_answers_404(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.breaks_off(how)
    first, *_, error = events(await client.post(STREAM, json={"query": "What is attention?"}))

    response = await client.post(STREAM, json={"query": "What is attention?", "conversation_id": first["conversation_id"]})

    # Its id came in the first event, but the Conversation exists only once its first Answer is saved.
    assert (error, response.status_code, response.json()) == (ANSWER_FAILED, 404, CONVERSATION_NOT_FOUND)


async def test_when_ollama_breaks_off_a_follow_up_mid_stream_its_conversations_history_stays_as_it_was(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs words.")
    first, *_ = events(await client.post(STREAM, json={"query": "What is attention?"}))
    conversation = {"conversation_id": first["conversation_id"]}
    ollama.breaks_off(BreakOff.REPORTS_AN_ERROR)
    *_, error = events(await client.post(STREAM, json={"query": "What does it cost?", **conversation}))

    # Which Ollama breaks off too, once it has received the history.
    await client.post(STREAM, json={"query": "What does it cost?", **conversation})

    _, *history, _ = ollama.chat_requests[-1]["messages"]
    assert (error, history) == (
        ANSWER_FAILED,
        [{"role": "user", "content": "What is attention?"}, {"role": "assistant", "content": "Attention weighs words."}],
    )


async def test_when_no_chunk_matches_a_single_event_carries_the_course_message_without_sources(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Speech recognition for children"))

    response = await client.post(STREAM, json={"query": "photosynthesis", **BY_WORDS_ALONE})

    [event] = events(response)
    # A new Conversation's, as the question gave none.
    event.pop("conversation_id")
    # The course's message for /stream, which differs from its message for /ask.
    assert event == {"answer": "No relevant information found.", "sources": [], "done": True, "search_query": "photosynthesis"}
    # Without asking any model to write it.
    assert ollama.chat_requests == []


async def test_the_no_chunk_answer_enters_the_history_of_the_next_question(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    [first] = events(await client.post(STREAM, json={"query": "photosynthesis", **BY_WORDS_ALONE}))
    # Rewritten as it is written, so that its Search finds the Chunk.
    ollama.writes_next("attention")

    await client.post(STREAM, json={"query": "attention", "conversation_id": first["conversation_id"], **BY_WORDS_ALONE})

    # The first question's Answer was written by no model, so the follow-up's rewrite came first, then its Answer.
    [_, chat] = ollama.chat_requests
    _, *history, _ = chat["messages"]
    assert history == [
        {"role": "user", "content": "photosynthesis"},
        {"role": "assistant", "content": "No relevant information found."},
    ]


async def test_a_question_without_a_conversation_starts_one_whose_id_comes_in_the_first_event_and_a_question_with_it_continues_it(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    first, *_ = events(await client.post(STREAM, json={"query": "attention"}))
    follow_up, *_ = events(await client.post(STREAM, json={"query": "attention", "conversation_id": first["conversation_id"]}))
    another, *_ = events(await client.post(STREAM, json={"query": "attention"}))

    assert follow_up["conversation_id"] == first["conversation_id"] != another["conversation_id"]
    # The follow-up is rewritten, then its Answer written, with the first question and its Answer, and the other
    # Conversation's Answer without them.
    assert [len(chat["messages"]) for chat in ollama.chat_requests] == [2, 4, 4, 2]


async def test_a_follow_up_is_searched_by_the_standalone_question_its_model_rewrites_it_into_which_the_first_event_carries(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        paper("2210.03629", title="ReAct: reasoning and acting in language models", abstract="Interleaved traces and actions."),
        paper("2302.04761", title="Toolformer: language models teach themselves to use tools", abstract="Self-supervised calls."),
    )
    ollama.writes("ReAct [arXiv:2210.03629] and Toolformer [arXiv:2302.04761].")
    first, *_ = events(await client.post(STREAM, json={"query": "Which language models use tools?", **BY_WORDS_ALONE}))
    # The model rewrites the follow-up into a standalone question, before the Search and the Answer.
    ollama.writes_next("What are the limitations of Toolformer?")

    follow_up = {"query": "And what are the second one's limitations?", "conversation_id": first["conversation_id"]}
    found, *_ = events(await client.post(STREAM, json={**follow_up, **BY_WORDS_ALONE}))

    # The Paper it names, which the follow-up as written matches none of the words of.
    assert (found["search_query"], [source["arxiv_id"] for source in found["sources"]]) == (
        "What are the limitations of Toolformer?",
        ["2302.04761"],
    )


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_follow_up_answers_503_without_the_exceptions_text_before_the_stream_opens_when_its_rewrite_fails_in_ollama(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first, *_ = events(await client.post(STREAM, json={"query": "What is attention?"}))
    # Ollama fails the rewrite alone, and would write the Answer.
    ollama.fails_next(failure)

    response = await client.post(STREAM, json={"query": "What does it cost?", "conversation_id": first["conversation_id"]})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_follow_up_answers_422_naming_a_model_ollama_does_not_have_from_its_rewrite_before_the_stream_opens(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first, *_ = events(await client.post(STREAM, json={"query": "What is attention?"}))
    ollama.lacks("llama3.2:3b")

    follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"], "model": "llama3.2:3b"}
    response = await client.post(STREAM, json=follow_up)

    # The rewrite, the first request for the model, was the last: the model was not asked for an Answer.
    [_, rewrite] = ollama.chat_requests
    assert (response.status_code, response.json(), rewrite["model"]) == (
        422,
        {"detail": "Ollama does not have the model 'llama3.2:3b'"},
        "llama3.2:3b",
    )


async def test_a_question_in_a_conversation_that_does_not_exist_answers_404_before_the_stream_opens_without_an_answer(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    response = await client.post(STREAM, json={"query": "attention", "conversation_id": str(uuid.uuid4())})

    assert (response.status_code, response.json(), ollama.chat_requests) == (404, CONVERSATION_NOT_FOUND, [])


async def test_a_follow_ups_answer_is_written_with_the_last_10_questions_and_answers_in_order_before_the_last_user_message(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Answer 1")
    first, *_ = events(await client.post(STREAM, json={"query": "Attention 1?"}))
    conversation = {"conversation_id": first["conversation_id"]}
    for number in range(2, 12):
        ollama.writes(f"Answer {number}")
        await client.post(STREAM, json={"query": f"Attention {number}?", **conversation})

    await client.post(STREAM, json={"query": "Attention 12?", **conversation})

    system, *history, last = ollama.chat_requests[-1]["messages"]
    assert (system["role"], history, last["role"]) == (
        "system",
        # From the second Answer to the eleventh, without the first, each after its question as written.
        [
            message
            for number in range(2, 12)
            for message in (
                {"role": "user", "content": f"Attention {number}?"},
                {"role": "assistant", "content": f"Answer {number}"},
            )
        ],
        "user",
    )
    # Which holds the Chunks, then the question as written.
    assert "### Question:\nAttention 12?\n\n" in last["content"]


async def test_once_the_final_event_has_arrived_the_next_questions_history_holds_its_answer(
    api: ASGIApp, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs words.")
    # The researcher asks the next question the moment the final event arrives, while the API waits for it to be sent.
    received = researcher_asking({"query": "What is attention?"})
    sent: list[dict[str, Any]] = []
    follow_ups: list[Response] = []

    async def send(message: Message) -> None:
        if message["type"] != "http.response.body":
            return
        for event in events_in(message["body"]):
            sent.append(event)
            if event.get("done"):
                follow_up = {"query": "What does it cost?", "conversation_id": sent[0]["conversation_id"]}
                follow_ups.append(await client.post(STREAM, json=follow_up))

    async with asyncio.timeout(5):
        await api(post_scope(STREAM), received.get, send)

    [follow_up] = follow_ups
    _, *history, _ = ollama.chat_requests[-1]["messages"]
    assert (follow_up.status_code, history) == (
        200,
        [{"role": "user", "content": "What is attention?"}, {"role": "assistant", "content": "Attention weighs words."}],
    )


async def test_a_researcher_disconnecting_mid_stream_cancels_the_generation_in_ollama(
    api: ASGIApp, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.stalls()

    await leaving_after_the_first_piece(api, {"query": "attention"})

    assert ollama.generations_cancelled == 1


async def test_when_the_researcher_disconnects_from_a_first_question_mid_stream_its_conversation_answers_404(
    api: ASGIApp, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.stalls()
    first, *_ = await leaving_after_the_first_piece(api, {"query": "What is attention?"})

    # Through /ask, whose Answer Ollama does not stall, as it is not streamed, so that a Conversation saved anyway answers
    # 200 rather than stalling the test.
    response = await client.post(ASK, json={"query": "What is attention?", "conversation_id": first["conversation_id"]})

    # Its id came in the first event, but the Conversation exists only once its first Answer is saved.
    assert (response.status_code, response.json()) == (404, CONVERSATION_NOT_FOUND)


async def test_when_the_researcher_disconnects_from_a_follow_up_mid_stream_its_conversations_history_stays_as_it_was(
    api: ASGIApp, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs words.")
    first, *_ = events(await client.post(STREAM, json={"query": "What is attention?"}))
    conversation = {"conversation_id": first["conversation_id"]}
    ollama.stalls()
    await leaving_after_the_first_piece(api, {"query": "What does it cost?", **conversation})

    # Through /ask, whose Answer Ollama does not stall, as it is not streamed.
    await client.post(ASK, json={"query": "What does it cost?", **conversation})

    _, *history, _ = ollama.chat_requests[-1]["messages"]
    assert history == [
        {"role": "user", "content": "What is attention?"},
        {"role": "assistant", "content": "Attention weighs words."},
    ]
