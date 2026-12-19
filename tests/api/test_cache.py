"""
A Conversation's first question answered from the cache through /ask and /stream, and written anew once its Conversation
is deleted, against a real PostgreSQL, OpenSearch and Redis, all disposable, with Jina AI and Ollama faked at their HTTP
edges. The Papers whose Chunks an Answer is written from are stored as the Ingestion stores them, then indexed with the
indexing module, as the DAG indexes them.
"""

import asyncio
from typing import Any

import pytest
from httpx import AsyncClient, Response
from src.db.interfaces.base import BaseDatabase
from starlette.types import ASGIApp, Message

from tests.api.hanging_server import HangingServer
from tests.api.streaming import STREAM, events, events_in, leaving_after_the_first_piece, post_scope, researcher_asking
from tests.fake_jina import Failure as JinaFailure
from tests.fake_jina import FakeJina
from tests.fake_ollama import AN_ANSWER_IN_PIECES, BreakOff, FakeOllama
from tests.papers import hold_and_index, paper

ASK = "/api/v1/ask"
CONVERSATIONS = "/api/v1/conversations"
# A question asked by words alone, which Jina's failure does not change.
BY_WORDS_ALONE = {"use_hybrid": False}
QUESTION = "What is attention?"
# The Answer every model writes unless the test chose another.
AN_ANSWER = "".join(AN_ANSWER_IN_PIECES)
# The event that ends a stream that fails once open.
ANSWER_FAILED = {"error": "Failed to complete the answer"}
SOURCE = {"arxiv_id": "2411.00001", "title": "Attention in transformers", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"}
# An Answer in paragraphs and a list, as the interface renders an Answer as Markdown.
AN_ANSWER_IN_MARKDOWN = "Attention weighs words [arXiv:2411.00001].\n\nIt compares:\n\n- queries\n- keys"


async def test_a_first_question_asked_again_gets_the_first_answer_without_its_model_writing_another(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention weighs words [arXiv:2411.00001].")
    first = (await client.post(ASK, json={"query": QUESTION})).json()
    # What its model would write, were it asked again.
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION})

    assert response.status_code == 200, response.text
    again = response.json()
    assert (again["answer"], again["sources"], again["chunks_used"], again["search_mode"]) == (
        "Attention weighs words [arXiv:2411.00001].",
        [SOURCE],
        1,
        "hybrid",
    )
    # The first question's generation was the only one.
    assert len(ollama.chat_requests) == 1
    assert again["conversation_id"] != first["conversation_id"]


async def test_an_answer_from_the_cache_is_saved_in_a_new_conversation_with_the_settings_asked_for_which_a_follow_up_continues(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention weighs words [arXiv:2411.00001].")
    settings = {"model": "llama3.2:3b", "top_k": 5, "categories": ["cs.AI"]}
    await client.post(ASK, json={"query": QUESTION, **settings})
    again = (await client.post(ASK, json={"query": QUESTION, **settings})).json()
    conversation = f"{CONVERSATIONS}/{again['conversation_id']}"

    follow_up = await client.post(ASK, json={"query": "What does it cost?", "conversation_id": again["conversation_id"]})

    assert follow_up.status_code == 200, follow_up.text
    opened = (await client.get(conversation)).json()
    answer_from_the_cache, _ = opened["answers"]
    assert answer_from_the_cache == {
        "question": QUESTION,
        "search_query": QUESTION,
        "text": "Attention weighs words [arXiv:2411.00001].",
        "sources": [SOURCE],
        "model": "llama3.2:3b",
        "top_k": 5,
        "use_hybrid": True,
        "categories": ["cs.AI"],
        "search_mode": "hybrid",
        "chunks_used": 1,
        "agentic": False,
        "reasoning_steps": None,
        "saved_at": answer_from_the_cache["saved_at"],
    }
    # The follow-up was rewritten, then answered, with the Answer from the cache.
    _, *history, _ = ollama.chat_requests[-1]["messages"]
    assert history == [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "Attention weighs words [arXiv:2411.00001]."},
    ]


@pytest.mark.parametrize(
    "setting",
    [{"model": "llama3.2:3b"}, {"top_k": 5}, {"use_hybrid": False}, {"categories": ["cs.AI"]}],
    ids=["model", "top_k", "use_hybrid", "categories"],
)
async def test_a_first_question_asked_again_with_another_setting_gets_an_answer_written_anew(
    setting: dict[str, Any], client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    await client.post(ASK, json={"query": QUESTION})
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION, **setting})

    assert (response.json()["answer"], len(ollama.chat_requests)) == ("Another Answer.", 2)


@pytest.mark.parametrize(
    ("categories", "same_categories"),
    [(None, []), (["cs.AI", "cs.LG"], ["cs.LG", "cs.AI"])],
    ids=["none and an empty list", "in another order"],
)
async def test_a_first_question_asked_again_with_the_same_categories_written_otherwise_gets_the_first_answer(
    categories: list[str] | None, same_categories: list[str], client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    await client.post(ASK, json={"query": QUESTION, "categories": categories})
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION, "categories": same_categories})

    assert (response.json()["answer"], len(ollama.chat_requests)) == (AN_ANSWER, 1)


async def test_a_follow_up_written_as_a_cached_first_question_gets_an_answer_written_anew(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": QUESTION})).json()
    # Its model rewrites the follow-up into the question it already is, then writes its Answer.
    ollama.writes_next(QUESTION)
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION, "conversation_id": first["conversation_id"]})

    # Written with its Conversation, as a follow-up's Answer depends on it.
    assert (response.json()["answer"], len(ollama.chat_requests)) == ("Another Answer.", 3)


async def test_a_first_question_written_as_an_earlier_follow_up_gets_an_answer_written_anew(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What are transformers?"})).json()
    ollama.writes_next(QUESTION)
    await client.post(ASK, json={"query": QUESTION, "conversation_id": first["conversation_id"]})
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION})

    # Not the follow-up's Answer, which was written with its Conversation.
    assert (response.json()["answer"], len(ollama.chat_requests)) == ("Another Answer.", 4)


async def test_an_answer_whose_search_fell_back_to_words_alone_is_not_cached_so_that_asking_again_tries_words_and_meaning(
    client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    # Jina fails the first question's embedding alone.
    jina.fails_next(JinaFailure.SERVER_ERROR)
    fell_back = (await client.post(ASK, json={"query": QUESTION})).json()
    ollama.writes("Another Answer.")

    again = (await client.post(ASK, json={"query": QUESTION})).json()

    assert (fell_back["search_mode"], again["search_mode"], again["answer"]) == ("bm25", "hybrid", "Another Answer.")


async def test_an_answer_with_no_chunk_is_not_cached_so_that_asking_again_finds_papers_indexed_since(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    question = {"query": "photosynthesis", **BY_WORDS_ALONE}
    nothing_found = (await client.post(ASK, json=question)).json()
    await hold_and_index(database, paper("2411.00002", title="Photosynthesis in plants"))

    again = (await client.post(ASK, json=question)).json()

    assert (nothing_found["chunks_used"], again["chunks_used"], again["answer"]) == (0, 1, AN_ANSWER)


async def test_with_redis_down_a_first_question_asked_twice_is_answered_twice_with_an_answer_written_each_time(
    redis_down: None, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    responses = [await client.post(ASK, json={"query": QUESTION}) for _ in range(2)]

    assert ([response.status_code for response in responses], len(ollama.chat_requests)) == ([200, 200], 2)


async def test_with_redis_hanging_a_first_question_asked_twice_is_answered_twice_each_within_about_a_second(
    hanging_redis: HangingServer, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    responses = []
    async with hanging_redis.hanging() as asked:
        for _ in range(2):
            # Half a second more than the API waits on Redis, which a question that waited on it twice, to read the cache
            # then to write it, would outlast.
            async with asyncio.timeout(1.5):
                responses.append(await client.post(ASK, json={"query": QUESTION}))

    # Redis was asked, and never answered.
    assert asked.is_set()
    assert ([response.status_code for response in responses], len(ollama.chat_requests)) == ([200, 200], 2)


async def test_a_first_question_asked_again_through_stream_gets_the_first_answer_whole_in_the_events_of_a_written_answer(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes(AN_ANSWER_IN_MARKDOWN)
    first = (await client.post(ASK, json={"query": QUESTION})).json()
    ollama.writes("Another", " Answer.")

    response = await client.post(STREAM, json={"query": QUESTION})

    assert response.status_code == 200, response.text
    sent = events(response)
    conversation_id = sent[0].pop("conversation_id")
    assert sent == [
        {"sources": [SOURCE], "chunks_used": 1, "search_mode": "hybrid", "search_query": QUESTION},
        # Whole, in one piece, with its newlines, where the course's splits it on whitespace.
        {"chunk": AN_ANSWER_IN_MARKDOWN},
        {"answer": AN_ANSWER_IN_MARKDOWN, "done": True},
    ]
    # The first question's generation was the only one.
    assert len(ollama.chat_requests) == 1
    assert conversation_id != first["conversation_id"]


async def test_once_the_final_event_of_an_answer_from_the_cache_has_arrived_its_new_conversation_holds_it_with_its_settings(
    api: ASGIApp, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention weighs words [arXiv:2411.00001].")
    settings = {"model": "llama3.2:3b", "top_k": 5, "categories": ["cs.AI"]}
    await client.post(ASK, json={"query": QUESTION, **settings})
    # The researcher opens the Conversation the moment the final event arrives, while the API waits for it to be sent.
    received = researcher_asking({"query": QUESTION, **settings})
    sent: list[dict[str, Any]] = []
    opened: list[Response] = []

    async def send(message: Message) -> None:
        if message["type"] != "http.response.body":
            return
        for event in events_in(message["body"]):
            sent.append(event)
            if event.get("done"):
                opened.append(await client.get(f"{CONVERSATIONS}/{sent[0]['conversation_id']}"))

    async with asyncio.timeout(5):
        await api(post_scope(STREAM), received.get, send)

    [conversation] = opened
    assert conversation.status_code == 200, conversation.text
    [answer_from_the_cache] = conversation.json()["answers"]
    assert answer_from_the_cache == {
        "question": QUESTION,
        "search_query": QUESTION,
        "text": "Attention weighs words [arXiv:2411.00001].",
        "sources": [SOURCE],
        "model": "llama3.2:3b",
        "top_k": 5,
        "use_hybrid": True,
        "categories": ["cs.AI"],
        "search_mode": "hybrid",
        "chunks_used": 1,
        "agentic": False,
        "reasoning_steps": None,
        "saved_at": answer_from_the_cache["saved_at"],
    }
    assert len(ollama.chat_requests) == 1


async def test_a_first_question_asked_through_stream_then_through_ask_gets_the_streamed_answer_without_its_model_writing_another(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs words", " [arXiv:2411.00001].")
    first, *_ = events(await client.post(STREAM, json={"query": QUESTION}))
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION})

    assert response.status_code == 200, response.text
    again = response.json()
    assert (again["answer"], again["sources"], again["chunks_used"], again["search_mode"]) == (
        "Attention weighs words [arXiv:2411.00001].",
        [SOURCE],
        1,
        "hybrid",
    )
    assert len(ollama.chat_requests) == 1
    assert again["conversation_id"] != first["conversation_id"]


async def test_an_answer_streamed_after_its_search_fell_back_to_words_alone_is_not_cached_so_that_asking_again_tries_both(
    client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    # Jina fails the first question's embedding alone.
    jina.fails_next(JinaFailure.SERVER_ERROR)
    fell_back, *_ = events(await client.post(STREAM, json={"query": QUESTION}))
    ollama.writes("Another", " Answer.")

    again, *_, done = events(await client.post(STREAM, json={"query": QUESTION}))

    assert (fell_back["search_mode"], again["search_mode"], done["answer"]) == ("bm25", "hybrid", "Another Answer.")


async def test_a_follow_up_through_stream_written_as_a_cached_first_question_gets_an_answer_written_anew(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": QUESTION})).json()
    # Its model rewrites the follow-up into the question it already is, then writes its Answer.
    ollama.writes_next(QUESTION)
    ollama.writes("Another", " Answer.")

    response = await client.post(STREAM, json={"query": QUESTION, "conversation_id": first["conversation_id"]})

    # Written with its Conversation, as a follow-up's Answer depends on it.
    *_, done = events(response)
    assert (done["answer"], len(ollama.chat_requests)) == ("Another Answer.", 3)


async def test_a_first_question_written_as_an_earlier_follow_up_through_stream_gets_an_answer_written_anew(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first, *_ = events(await client.post(STREAM, json={"query": "What are transformers?"}))
    ollama.writes_next(QUESTION)
    await client.post(STREAM, json={"query": QUESTION, "conversation_id": first["conversation_id"]})
    ollama.writes("Another", " Answer.")

    response = await client.post(STREAM, json={"query": QUESTION})

    # Not the follow-up's Answer, which was written with its Conversation.
    *_, done = events(response)
    assert (done["answer"], len(ollama.chat_requests)) == ("Another Answer.", 4)


@pytest.mark.parametrize("how", list(BreakOff), ids=lambda how: how.value)
async def test_an_answer_whose_stream_ollama_breaks_off_is_not_cached(
    how: BreakOff, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs words.")
    ollama.breaks_off(how)
    *_, error = events(await client.post(STREAM, json={"query": QUESTION}))
    ollama.writes("Another Answer.")

    # Through /ask, whose Answer Ollama does not break off, as it is not streamed.
    response = await client.post(ASK, json={"query": QUESTION})

    assert (error, response.json()["answer"], len(ollama.chat_requests)) == (ANSWER_FAILED, "Another Answer.", 2)


async def test_an_answer_the_researcher_leaves_mid_stream_is_not_cached(
    api: ASGIApp, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.stalls()
    await leaving_after_the_first_piece(api, {"query": QUESTION})
    ollama.writes("Another Answer.")

    # Through /ask, whose Answer Ollama does not stall, as it is not streamed.
    response = await client.post(ASK, json={"query": QUESTION})

    assert (response.json()["answer"], len(ollama.chat_requests)) == ("Another Answer.", 2)


async def test_with_redis_down_a_first_question_streamed_twice_is_streamed_twice_with_an_answer_written_each_time(
    redis_down: None, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    responses = [await client.post(STREAM, json={"query": QUESTION}) for _ in range(2)]

    assert [(response.status_code, events(response)[-1]) for response in responses] == 2 * [
        (200, {"answer": AN_ANSWER, "done": True})
    ]
    assert len(ollama.chat_requests) == 2


async def test_with_redis_hanging_a_first_question_streamed_twice_is_streamed_twice_each_within_about_a_second(
    hanging_redis: HangingServer, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    responses = []
    async with hanging_redis.hanging() as asked:
        for _ in range(2):
            # Half a second more than the API waits on Redis, which a stream that waited on it twice, to read the cache
            # then to write it, would outlast.
            async with asyncio.timeout(1.5):
                responses.append(await client.post(STREAM, json={"query": QUESTION}))

    # Redis was asked, and never answered.
    assert asked.is_set()
    assert [(response.status_code, events(response)[-1]) for response in responses] == 2 * [
        (200, {"answer": AN_ANSWER, "done": True})
    ]
    assert len(ollama.chat_requests) == 2


async def test_a_first_question_asked_again_once_its_conversation_is_deleted_gets_an_answer_written_anew(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    # None the default, so that the entry removed is the one these settings wrote.
    settings = {"model": "llama3.2:3b", "top_k": 5, "use_hybrid": False, "categories": ["cs.AI"]}
    deleted = (await client.post(ASK, json={"query": QUESTION, **settings})).json()
    await client.delete(f"{CONVERSATIONS}/{deleted['conversation_id']}")
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION, **settings})

    assert (response.json()["answer"], len(ollama.chat_requests)) == ("Another Answer.", 2)


async def test_a_first_question_asked_again_once_the_conversation_a_hit_started_is_deleted_gets_an_answer_written_anew(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    await client.post(ASK, json={"query": QUESTION})
    from_the_cache = (await client.post(ASK, json={"query": QUESTION})).json()
    await client.delete(f"{CONVERSATIONS}/{from_the_cache['conversation_id']}")
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json={"query": QUESTION})

    assert (response.json()["answer"], len(ollama.chat_requests)) == ("Another Answer.", 2)


@pytest.mark.parametrize(
    "kept",
    [{"query": "What are transformers?"}, {"query": QUESTION, "top_k": 5}],
    ids=["another question", "the same question with another setting"],
)
async def test_deleting_a_conversation_leaves_the_answers_of_other_questions_or_settings_in_the_cache(
    kept: dict[str, Any], client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    deleted = (await client.post(ASK, json={"query": QUESTION})).json()
    await client.post(ASK, json=kept)
    await client.delete(f"{CONVERSATIONS}/{deleted['conversation_id']}")
    ollama.writes("Another Answer.")

    response = await client.post(ASK, json=kept)

    assert (response.json()["answer"], len(ollama.chat_requests)) == (AN_ANSWER, 2)


async def test_with_redis_down_deleting_a_conversation_answers_204_within_about_a_second_and_the_conversation_is_gone(
    redis_down: None, client: AsyncClient
) -> None:
    deleted = (await client.post(ASK, json={"query": QUESTION})).json()
    conversation = f"{CONVERSATIONS}/{deleted['conversation_id']}"

    async with asyncio.timeout(1.5):
        response = await client.delete(conversation)

    assert (response.status_code, (await client.get(conversation)).status_code) == (204, 404)


async def test_with_redis_hanging_deleting_a_conversation_answers_204_within_about_a_second_and_the_conversation_is_gone(
    hanging_redis: HangingServer, client: AsyncClient
) -> None:
    deleted = (await client.post(ASK, json={"query": QUESTION})).json()
    conversation = f"{CONVERSATIONS}/{deleted['conversation_id']}"

    async with hanging_redis.hanging() as asked:
        # Half a second more than the API waits on Redis.
        async with asyncio.timeout(1.5):
            response = await client.delete(conversation)

    # Redis was asked, and never answered.
    assert asked.is_set()
    assert (response.status_code, (await client.get(conversation)).status_code) == (204, 404)
