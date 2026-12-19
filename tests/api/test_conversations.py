"""
The Conversations PostgreSQL holds, listed, opened and deleted through the API, against a real PostgreSQL and OpenSearch,
both disposable, with Jina AI and Ollama faked at their HTTP edges. Each Conversation is started and continued through
/ask, as a researcher's questions start and continue it, unless the test asks through another endpoint.
"""

import uuid
from typing import Any

import pytest
from httpx import AsyncClient, Response
from sqlalchemy import text
from src.db.interfaces.base import BaseDatabase

from tests.api.streaming import events
from tests.api.test_ask_agentic import IN_SCOPE, SUITABLE
from tests.fake_ollama import FakeOllama
from tests.papers import hold_and_index, paper

ASK = "/api/v1/ask"
STREAM = "/api/v1/stream"
ASK_AGENTIC = "/api/v1/ask-agentic"
STREAM_AGENTIC = "/api/v1/stream-agentic"
CONVERSATIONS = "/api/v1/conversations"
# A question asked by words alone, so that the Chunks it matches come back in the order of their BM25 scores.
BY_WORDS_ALONE = {"use_hybrid": False}
# What the API answers for a Conversation that PostgreSQL does not hold.
CONVERSATION_NOT_FOUND = {"detail": "Conversation not found"}


async def ask(client: AsyncClient, question: str, **fields: Any) -> str:
    """Ask the question through /ask, by words alone, and return the id of the Conversation its Answer was saved in."""
    response = await client.post(ASK, json={"query": question, **BY_WORDS_ALONE, **fields})
    assert response.status_code == 200, response.text
    conversation_id: str = response.json()["conversation_id"]
    return conversation_id


async def opened_answers(client: AsyncClient, conversation_id: str) -> list[dict[str, Any]]:
    """The Answers the Conversation holds, as opening it returns them."""
    response = await client.get(f"{CONVERSATIONS}/{conversation_id}")
    assert response.status_code == 200, response.text
    answers: list[dict[str, Any]] = response.json()["answers"]
    return answers


async def test_the_list_names_each_conversation_by_its_first_question_the_one_whose_last_answer_is_newest_first(
    client: AsyncClient,
) -> None:
    first = await ask(client, "What is attention?")
    second = await ask(client, "What are transformers?")
    await ask(client, "What does it cost?", conversation_id=first)

    response = await client.get(CONVERSATIONS)

    assert response.status_code == 200, response.text
    listed = response.json()["conversations"]
    assert [(conversation["id"], conversation["name"]) for conversation in listed] == [
        (first, "What is attention?"),
        (second, "What are transformers?"),
    ]
    # Each began when its first Answer was saved, and comes with when its last was, the follow-up's for the first. Times
    # are compared with those its Answers hold, not across saves, as PostgreSQL's clock can step back between two.
    answers = [await opened_answers(client, conversation["id"]) for conversation in listed]
    assert [(conversation["started_at"], conversation["last_answer_saved_at"]) for conversation in listed] == [
        (held[0]["saved_at"], held[-1]["saved_at"]) for held in answers
    ]
    assert [len(held) for held in answers] == [2, 1]


async def test_the_list_holds_10_conversations_by_default_and_counts_them_all(client: AsyncClient) -> None:
    for number in range(1, 12):
        await ask(client, f"Question {number}?")

    response = await client.get(CONVERSATIONS)

    listed = response.json()
    # From the eleventh to the second, without the first, whose last Answer is the oldest.
    assert ([conversation["name"] for conversation in listed["conversations"]], listed["total"]) == (
        [f"Question {number}?" for number in range(11, 1, -1)],
        11,
    )


async def test_the_list_pages_with_limit_and_offset_as_the_paper_list_does(client: AsyncClient) -> None:
    for number in range(1, 5):
        await ask(client, f"Question {number}?")

    response = await client.get(CONVERSATIONS, params={"limit": 2, "offset": 1})

    listed = response.json()
    assert ([conversation["name"] for conversation in listed["conversations"]], listed["total"]) == (
        ["Question 3?", "Question 2?"],
        4,
    )


async def test_a_page_holds_at_most_100_conversations(client: AsyncClient) -> None:
    at_most = await client.get(CONVERSATIONS, params={"limit": 100})
    beyond = await client.get(CONVERSATIONS, params={"limit": 101})

    assert (at_most.status_code, beyond.status_code) == (200, 422)


async def test_opening_a_conversation_returns_every_answer_in_order_with_everything_it_saved(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention weighs words [arXiv:2411.00001].")
    conversation_id = await ask(client, "What is attention?", model="llama3.2:3b", top_k=5, categories=["cs.AI"])
    # Its model rewrites the follow-up into a standalone question, then writes its Answer.
    ollama.writes_next("What does attention in transformers cost?")
    ollama.writes("It scales quadratically [arXiv:2411.00001].")
    await ask(client, "What does it cost?", conversation_id=conversation_id, model="qwen2.5:7b", use_hybrid=True)

    response = await client.get(f"{CONVERSATIONS}/{conversation_id}")

    assert response.status_code == 200, response.text
    opened = response.json()
    first, follow_up = opened["answers"]
    source = {"arxiv_id": "2411.00001", "title": "Attention in transformers", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"}
    assert (first, follow_up) == (
        {
            "question": "What is attention?",
            "search_query": "What is attention?",
            "text": "Attention weighs words [arXiv:2411.00001].",
            "sources": [source],
            "model": "llama3.2:3b",
            "top_k": 5,
            "use_hybrid": False,
            "categories": ["cs.AI"],
            "search_mode": "bm25",
            "chunks_used": 1,
            "saved_at": first["saved_at"],
            # Written without the agent, so without its steps.
            "agentic": False,
            "reasoning_steps": None,
        },
        {
            "question": "What does it cost?",
            "search_query": "What does attention in transformers cost?",
            "text": "It scales quadratically [arXiv:2411.00001].",
            "sources": [source],
            "model": "qwen2.5:7b",
            "top_k": 3,
            "use_hybrid": True,
            "categories": None,
            "search_mode": "hybrid",
            "chunks_used": 1,
            "saved_at": follow_up["saved_at"],
            "agentic": False,
            "reasoning_steps": None,
        },
    )
    # It began with its first Answer.
    assert (opened["id"], opened["started_at"]) == (conversation_id, first["saved_at"])


async def test_an_earlier_answers_sources_stay_as_they_were_shown_once_their_paper_is_held_at_a_new_version(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    conversation_id = await ask(client, "What is attention?")
    await hold_and_index(database, paper("2411.00001", version=2, title="Attention in transformers, revised"))
    ollama.writes_next("What is attention in transformers?")
    await ask(client, "And in transformers?", conversation_id=conversation_id)

    response = await client.get(f"{CONVERSATIONS}/{conversation_id}")

    first, follow_up = response.json()["answers"]
    assert (first["sources"], follow_up["sources"]) == (
        [{"arxiv_id": "2411.00001", "title": "Attention in transformers", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"}],
        # The follow-up's, written from the new Version's Chunks.
        [
            {
                "arxiv_id": "2411.00001",
                "title": "Attention in transformers, revised",
                "pdf_url": "https://arxiv.org/pdf/2411.00001v2",
            }
        ],
    )


@pytest.mark.parametrize("method", ["GET", "DELETE"], ids=["opening", "deleting"])
async def test_opening_or_deleting_a_conversation_that_does_not_exist_answers_404(method: str, client: AsyncClient) -> None:
    await ask(client, "What is attention?")

    response = await client.request(method, f"{CONVERSATIONS}/{uuid.uuid4()}")

    assert (response.status_code, response.json()) == (404, CONVERSATION_NOT_FOUND)


async def test_deleting_a_conversation_removes_it_with_its_answers_so_that_opening_deleting_or_continuing_it_answers_404(
    client: AsyncClient,
) -> None:
    deleted = await ask(client, "What is attention?")
    await ask(client, "What does it cost?", conversation_id=deleted)
    kept = await ask(client, "What are transformers?")

    response = await client.delete(f"{CONVERSATIONS}/{deleted}")

    assert (response.status_code, response.content) == (204, b"")
    opened = await client.get(f"{CONVERSATIONS}/{deleted}")
    deleted_again = await client.delete(f"{CONVERSATIONS}/{deleted}")
    follow_up = {"query": "And its limitations?", "conversation_id": deleted}
    asked, streamed = await client.post(ASK, json=follow_up), await client.post(STREAM, json=follow_up)
    assert [(after.status_code, after.json()) for after in (opened, deleted_again, asked, streamed)] == [
        (404, CONVERSATION_NOT_FOUND)
    ] * 4
    # The other Conversation stays, alone.
    listed = (await client.get(CONVERSATIONS)).json()
    assert ([conversation["id"] for conversation in listed["conversations"]], listed["total"]) == ([kept], 1)


async def hold_two_papers_on_attention(database: BaseDatabase) -> None:
    """Two Papers without Content, so each has one Chunk, its title and abstract, both of which a Search for attention finds."""
    await hold_and_index(
        database,
        paper("2411.00001", title="Attention in transformers"),
        paper("2411.00002", title="Attention in speech recognition"),
    )


def first_event_or_response(response: Response) -> dict[str, Any]:
    """The response's JSON, or the first event of a stream to carry the Sources, which /stream-agentic sends after its steps."""
    if response.headers["content-type"].startswith("text/event-stream"):
        return next(sent for sent in events(response) if "sources" in sent)
    carried: dict[str, Any] = response.json()
    return carried


@pytest.mark.parametrize(
    ("endpoint", "judgements"),
    [
        pytest.param(ASK, (), id="ask"),
        pytest.param(STREAM, (), id="stream"),
        pytest.param(ASK_AGENTIC, (IN_SCOPE, SUITABLE), id="ask-agentic"),
        pytest.param(STREAM_AGENTIC, (IN_SCOPE, SUITABLE), id="stream-agentic"),
    ],
)
async def test_an_answer_saved_through_each_endpoint_holds_the_chunks_used_its_response_or_first_event_carried(
    endpoint: str, judgements: tuple[dict[str, Any], ...], client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers_on_attention(database)
    ollama.writes_next(*judgements)

    response = await client.post(endpoint, json={"query": "attention", **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    carried = first_event_or_response(response)
    [saved] = await opened_answers(client, carried["conversation_id"])
    # Both Papers' Chunks, fewer than the 3 the question asked for, so that the Answer holds how many it used, not top_k.
    assert (carried["chunks_used"], saved["chunks_used"], saved["top_k"]) == (2, 2, 3)


@pytest.mark.parametrize("endpoint", [pytest.param(ASK, id="ask"), pytest.param(STREAM, id="stream")])
async def test_an_answer_from_the_cache_holds_the_chunks_used_its_cached_answer_holds(
    endpoint: str, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers_on_attention(database)
    # By words and meaning, as an Answer whose Search fell back to words alone is not cached.
    written = await client.post(ASK, json={"query": "attention"})
    # Not found by the hit, which reads the cache without a Search.
    await hold_and_index(database, paper("2411.00003", title="Attention in vision"))

    response = await client.post(endpoint, json={"query": "attention"})

    hit = first_event_or_response(response)
    [saved] = await opened_answers(client, hit["conversation_id"])
    assert (written.json()["chunks_used"], hit["chunks_used"], saved["chunks_used"]) == (2, 2, 2)
    # The first question's generation was the only one, as the second question's Answer came from the cache.
    assert len(ollama.chat_requests) == 1


def save_as_before_chunks_used_was_saved(database: BaseDatabase, conversation_id: str, question: str) -> None:
    """
    Save an Answer, starting its Conversation, as the API saved one before migration 0006, which leaves its chunks_used
    NULL, as the API can no longer save one so.
    """
    with database.get_session() as session:
        session.execute(text("INSERT INTO conversations (id) VALUES (:id)"), {"id": conversation_id})
        session.execute(
            text(
                """
                INSERT INTO answers (conversation_id, question, search_query, text, sources, model, top_k, use_hybrid,
                                     search_mode)
                VALUES (:conversation_id, :question, :question, 'An Answer.', '[]', 'llama3.2:1b', 3, true, 'hybrid')
                """
            ),
            {"conversation_id": conversation_id, "question": question},
        )
        session.commit()


async def test_an_answer_saved_before_chunks_used_was_saved_returns_none_with_its_search_mode(
    client: AsyncClient, database: BaseDatabase
) -> None:
    conversation_id = str(uuid.uuid4())
    save_as_before_chunks_used_was_saved(database, conversation_id, "What is attention?")

    [saved] = await opened_answers(client, conversation_id)

    assert (saved["question"], saved["search_mode"], saved["chunks_used"]) == ("What is attention?", "hybrid", None)
