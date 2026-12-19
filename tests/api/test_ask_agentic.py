"""
Questions answered by the agent through /ask-agentic, a Conversation's first and its follow-ups, against a real
PostgreSQL, OpenSearch and Redis, all disposable, with Jina AI and Ollama faked at their HTTP edges. The fake Ollama writes
each follow-up's Standalone question, each judgement and each Rephrased question as the test sets it, as the structured
output the agent asks for, then the Answer. The Papers whose Chunks an Answer is written from are stored as the Ingestion
stores them, then indexed with the indexing module, as the DAG indexes them.
"""

import re
import uuid
from typing import Any

import pytest
from httpx import AsyncClient
from redis import Redis
from src.db.interfaces.base import BaseDatabase

from tests.api.test_ask import SYSTEM_PROMPT
from tests.fake_jina import Failure as JinaFailure
from tests.fake_jina import FakeJina
from tests.fake_ollama import Failure as OllamaFailure
from tests.fake_ollama import FakeOllama
from tests.papers import hold_and_index, paper

ASK_AGENTIC = "/api/v1/ask-agentic"
ASK = "/api/v1/ask"
CONVERSATIONS = "/api/v1/conversations"
# A question asked by words alone, so that the Chunks it matches come back in the order of their BM25 scores.
BY_WORDS_ALONE = {"use_hybrid": False}
SEARCH_UNAVAILABLE = {"detail": "Search service is currently unavailable"}
LLM_UNAVAILABLE = {"detail": "LLM service is currently unavailable"}
CONVERSATION_NOT_FOUND = {"detail": "Conversation not found"}

# The judgements and the Rephrased question as the model writes them, in the course's structured outputs.
IN_SCOPE = {"score": 82, "reason": "It asks about a research topic in machine learning."}
OUT_OF_SCOPE = {"score": 5, "reason": "It asks about cooking."}
SUITABLE = {"binary_score": "yes", "reasoning": "The Chunks explain it."}
UNSUITABLE = {"binary_score": "no", "reasoning": "The Chunks are about something else."}


def rephrased(question: str) -> dict[str, str]:
    """A Rephrased question as the model writes it, with its reasoning."""
    return {"rewritten_query": question, "reasoning": "With more specific terms."}


def out_of_scope_answer(question: str) -> str:
    """The course's refusal of an Out-of-scope question, word for word, which quotes it."""
    return (
        "I apologize, but I can only help with questions about academic research papers in Computer Science, Artificial "
        "Intelligence, and Machine Learning from arXiv.\n\n"
        f"Your question: '{question}'\n\n"
        "This appears to be outside my domain of expertise. For questions like this, you might want to try:\n"
        "- General-purpose AI assistants for broad knowledge questions\n"
        "- Domain-specific resources for topics outside CS/AI/ML\n"
        "- Technical documentation if asking about specific software/tools\n\n"
        "If you have a question about AI/ML research papers, I'd be happy to help!"
    )


# The course's reply when no Search found Chunks that suit the question, word for word.
NO_RELEVANT_PAPERS_ANSWER = (
    "I apologize, but I couldn't find relevant research papers after 2 attempts.\n"
    "This may be because:\n"
    "1. No papers in the database contain relevant information\n"
    "2. The query terms don't match the indexed content\n\n"
    "Please try rephrasing your question with more specific technical terms."
)

ATTENTION = {"arxiv_id": "2411.00001", "title": "Attention in transformers", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"}
SPEECH = {"arxiv_id": "2411.00002", "title": "Speech recognition for children", "pdf_url": "https://arxiv.org/pdf/2411.00002v1"}


async def hold_two_papers(database: BaseDatabase) -> None:
    """Two Papers without Content, so each has one Chunk, its title and abstract, whose words no other shares."""
    await hold_and_index(
        database,
        paper("2411.00001", title="Attention in transformers", abstract="Attention weighs words."),
        paper("2411.00002", title="Speech recognition for children"),
    )


async def ask_the_agent_first(client: AsyncClient, ollama: FakeOllama, question: str) -> dict[str, Any]:
    """The agent's Answer to a Conversation's first question, judged in scope, whose first Chunks suit it."""
    ollama.writes_next(IN_SCOPE, SUITABLE)
    response = await client.post(ASK_AGENTIC, json={"query": question, **BY_WORDS_ALONE})
    assert response.status_code == 200, response.text
    answer: dict[str, Any] = response.json()
    return answer


def continuing(answer: dict[str, Any]) -> dict[str, str]:
    """What a follow-up adds to its request to continue the Conversation the Answer was saved in."""
    return {"conversation_id": answer["conversation_id"]}


async def conversations_held(client: AsyncClient) -> int:
    """How many Conversations PostgreSQL holds, which a failed first question leaves as they were."""
    listed: dict[str, Any] = (await client.get(CONVERSATIONS)).json()
    total: int = listed["total"]
    return total


async def opened_answers(client: AsyncClient, conversation_id: str) -> list[dict[str, Any]]:
    """The Answers the Conversation holds, as opening it returns them, without when each was saved."""
    response = await client.get(f"{CONVERSATIONS}/{conversation_id}")
    assert response.status_code == 200, response.text
    return [{**answer, "saved_at": None} for answer in response.json()["answers"]]


def query_embeddings(jina: FakeJina) -> list[list[str]]:
    """The texts each Search asked Jina to embed, as a question, rather than as Chunks to index."""
    return [request["input"] for request in jina.requests if request["task"] == "retrieval.query"]


def judged_chunks(judgement: dict[str, Any]) -> list[str]:
    """The arXiv IDs of the Chunks a judgement of the Chunks read, in order."""
    return re.findall(r"\[\d+\. arXiv:(\S+)\]", judgement["messages"][0]["content"])


async def test_an_in_scope_question_whose_first_chunks_suit_it_is_answered_from_one_search_with_its_sources(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.writes("Attention weighs words [arXiv:2411.00001].")

    response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    answer = response.json()
    # A new Conversation's, as the question gave none.
    assert uuid.UUID(answer.pop("conversation_id"))
    assert answer == {
        "query": "attention",
        "answer": "Attention weighs words [arXiv:2411.00001].",
        "sources": [ATTENTION],
        # What the Search found and how it ran, where the course's echoes top_k and use_hybrid.
        "chunks_used": 1,
        "search_mode": "bm25",
        "search_query": "attention",
        "reasoning_steps": [
            {"step": "scope", "score": 82, "in_scope": True},
            {"step": "search", "attempt": 1, "query": "attention", "chunks": 1},
            {"step": "grade", "relevant": True, "reasoning": "The Chunks explain it."},
        ],
        "retrieval_attempts": 1,
        # As tracing is off.
        "trace_id": None,
    }
    # The scope judgement, the judgement of the Chunks, then the Answer.
    assert len(ollama.chat_requests) == 3


async def test_the_answer_is_written_with_the_messages_and_options_ask_writes_it_with(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})
    ollama.writes_next(IN_SCOPE, SUITABLE)

    await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    # /ask's Week 6 prompt, which cites by arXiv ID in at most 200 words, without an introduction, where the course's
    # agent writes its Answer with a prompt of its own that allows citing Papers by title.
    asked, _, _, answered = ollama.chat_requests
    assert (answered, answered["messages"][0]["content"]) == (asked, SYSTEM_PROMPT)


async def test_the_judgements_and_the_rephrased_question_are_asked_with_the_course_prompts_schemas_and_temperatures(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)

    await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    scope, grade, rephrase, _, _ = ollama.chat_requests
    # Each as the chat's one message, held to its structured output's schema, at the course's temperature, in at most 512
    # tokens, so that a model that never closes its JSON is stopped within seconds.
    assert [
        (
            len(request["messages"]),
            sorted(request["format"]["properties"]),
            request["options"]["temperature"],
            request["options"].get("num_predict"),
        )
        for request in (scope, grade, rephrase)
    ] == [
        (1, ["reason", "score"], 0, 512),
        (1, ["binary_score", "reasoning"], 0, 512),
        (1, ["reasoning", "rewritten_query"], 0.3, 512),
    ]
    assert [request["messages"][0]["content"].splitlines()[0] for request in (scope, rephrase)] == [
        "You are a guardrail evaluator assessing whether a user query is within the scope of academic research papers from "
        "arXiv in Computer Science, AI, and Machine Learning.",
        "You are a question re-writer that converts an input question to a better version that is optimized for retrieving "
        "relevant documents.",
    ]
    assert "User Query: attention\n" in scope["messages"][0]["content"]
    assert "Here is the initial question:\nattention\n" in rephrase["messages"][0]["content"]
    # The Chunks the Search found, each after its Paper's arXiv ID, then the question.
    assert grade["messages"][0]["content"] == (
        "You are a grader assessing relevance of retrieved documents to a user question.\n\n"
        "Retrieved Documents:\n"
        "[1. arXiv:2411.00001]\nAttention in transformers\n\nAbstract: Attention weighs words.\n\n"
        "User Question: attention\n\n"
        "If the documents contain keywords or semantic meaning related to the question, grade them as relevant.\n"
        "Give a binary score 'yes' or 'no' to indicate whether the documents are relevant to the question.\n"
        "Also provide brief reasoning for your decision.\n\n"
        "Respond in JSON format with 'binary_score' (yes/no) and 'reasoning' fields."
    )


async def test_an_out_of_scope_question_is_refused_without_a_search_and_saved_without_sources_in_a_new_conversation(
    client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(OUT_OF_SCOPE)

    response = await client.post(ASK_AGENTIC, json={"query": "How do I bake bread?", "model": "llama3.2:3b"})

    assert response.status_code == 200, response.text
    answer = response.json()
    conversation_id = answer.pop("conversation_id")
    steps = [{"step": "scope", "score": 5, "in_scope": False}]
    assert answer == {
        "query": "How do I bake bread?",
        "answer": out_of_scope_answer("How do I bake bread?"),
        "sources": [],
        "chunks_used": 0,
        # No Search ran.
        "search_mode": None,
        "search_query": "How do I bake bread?",
        "reasoning_steps": steps,
        "retrieval_attempts": 0,
        "trace_id": None,
    }
    # The scope judgement alone, and no embedding of the question, which a Search by words and meaning begins with.
    assert (len(ollama.chat_requests), query_embeddings(jina)) == (1, [])
    assert await opened_answers(client, conversation_id) == [
        {
            "question": "How do I bake bread?",
            "search_query": "How do I bake bread?",
            "text": out_of_scope_answer("How do I bake bread?"),
            "sources": [],
            "model": "llama3.2:3b",
            "top_k": 3,
            "use_hybrid": True,
            "categories": None,
            "search_mode": None,
            # Written from no Chunk, as no Search ran.
            "chunks_used": 0,
            "saved_at": None,
            "agentic": True,
            "reasoning_steps": steps,
        }
    ]


@pytest.mark.parametrize(("score", "searched"), [(59, False), (60, True)])
async def test_a_question_scored_60_or_more_is_in_scope_and_searched_and_one_scored_below_is_refused(
    score: int, searched: bool, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next({"score": score, "reason": "Potentially research-related."}, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    answer = response.json()
    assert (answer["reasoning_steps"][0], answer["retrieval_attempts"] == 1) == (
        {"step": "scope", "score": score, "in_scope": searched},
        searched,
    )


async def test_unsuitable_chunks_are_searched_again_with_a_rephrased_question_whose_chunks_the_answer_is_written_from(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)
    ollama.writes("Children's speech is recognised [arXiv:2411.00002].")

    response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    answer = response.json()
    assert (answer["answer"], answer["sources"], answer["chunks_used"], answer["search_mode"], answer["search_query"]) == (
        "Children's speech is recognised [arXiv:2411.00002].",
        # The second Search's, which found the Paper the Rephrased question names.
        [SPEECH],
        1,
        "bm25",
        # The question as written: the Rephrased question appears only in the steps.
        "attention",
    )
    assert (answer["reasoning_steps"], answer["retrieval_attempts"]) == (
        [
            {"step": "scope", "score": 82, "in_scope": True},
            {"step": "search", "attempt": 1, "query": "attention", "chunks": 1},
            {"step": "grade", "relevant": False, "reasoning": "The Chunks are about something else."},
            {"step": "rephrase", "question": "speech recognition"},
            {"step": "search", "attempt": 2, "query": "speech recognition", "chunks": 1},
            {"step": "grade", "relevant": True, "reasoning": "The Chunks explain it."},
        ],
        2,
    )
    # Each Search's Chunks judged against the question as written, where the course's judges the second against the
    # Rephrased question, and the Answer written for it too.
    _, first, _, second, written = ollama.chat_requests
    assert (judged_chunks(first), judged_chunks(second)) == (["2411.00001"], ["2411.00002"])
    assert ["User Question: attention\n" in judgement["messages"][0]["content"] for judgement in (first, second)] == [True] * 2
    assert "### Question:\nattention\n\n" in written["messages"][-1]["content"]


async def test_chunks_unsuitable_twice_get_the_course_reply_without_a_second_rephrased_question_saved_without_sources(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), UNSUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    answer = response.json()
    assert (answer["answer"], answer["sources"], answer["chunks_used"], answer["search_mode"]) == (
        NO_RELEVANT_PAPERS_ANSWER,
        [],
        0,
        # The last Search's.
        "bm25",
    )
    assert ([step["step"] for step in answer["reasoning_steps"]], answer["retrieval_attempts"]) == (
        ["scope", "search", "grade", "rephrase", "search", "grade"],
        2,
    )
    # Two judgements of the Chunks and one Rephrased question after the scope judgement: no second Rephrased question,
    # which the course's writes and never searches, and no Answer from a model.
    assert len(ollama.chat_requests) == 4
    [saved] = await opened_answers(client, answer["conversation_id"])
    assert (saved["text"], saved["sources"], saved["agentic"]) == (NO_RELEVANT_PAPERS_ANSWER, [], True)


async def test_a_search_that_finds_no_chunk_is_judged_unsuitable_without_asking_the_model(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, rephrased("photosynthesis in plants"))

    response = await client.post(ASK_AGENTIC, json={"query": "photosynthesis", **BY_WORDS_ALONE})

    answer = response.json()
    no_chunk = {"step": "grade", "relevant": False, "reasoning": "The Search found no Chunks."}
    assert (answer["answer"], answer["reasoning_steps"][1:]) == (
        NO_RELEVANT_PAPERS_ANSWER,
        [
            {"step": "search", "attempt": 1, "query": "photosynthesis", "chunks": 0},
            no_chunk,
            {"step": "rephrase", "question": "photosynthesis in plants"},
            {"step": "search", "attempt": 2, "query": "photosynthesis in plants", "chunks": 0},
            no_chunk,
        ],
    )
    # The scope judgement and the Rephrased question alone.
    assert len(ollama.chat_requests) == 2


async def test_every_step_runs_with_the_questions_model(client: AsyncClient, database: BaseDatabase, ollama: FakeOllama) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)

    await client.post(ASK_AGENTIC, json={"query": "attention", "model": "llama3.2:3b", **BY_WORDS_ALONE})

    # The scope judgement, two judgements of the Chunks, the Rephrased question and the Answer, where the course's runs
    # every step on llama3.2:1b.
    assert [chat["model"] for chat in ollama.chat_requests] == ["llama3.2:3b"] * 5


async def test_every_search_runs_with_the_questions_top_k_and_categories(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        paper("2411.00001", title="Attention attention attention", categories=["cs.AI"]),
        *(paper(f"2411.0000{number}", title=f"Attention {number}", categories=["cs.CL"]) for number in range(2, 6)),
    )
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("attention"), SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention", "top_k": 2, "categories": ["cs.CL"], **BY_WORDS_ALONE})

    # Each Search found 2 Chunks, of Papers in cs.CL alone, without the one that matches best, in cs.AI.
    _, first, _, second, _ = ollama.chat_requests
    judged = judged_chunks(first) + judged_chunks(second)
    assert (len(judged_chunks(first)), len(judged_chunks(second)), "2411.00001" in judged) == (2, 2, False)
    answer = response.json()
    assert (answer["chunks_used"], [step["chunks"] for step in answer["reasoning_steps"] if step["step"] == "search"]) == (
        2,
        [2, 2],
    )


async def test_every_search_by_words_and_meaning_embeds_what_it_searches_for(
    client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention"})

    assert (response.json()["search_mode"], query_embeddings(jina)) == ("hybrid", [["attention"], ["speech recognition"]])


@pytest.mark.parametrize("failure", list(JinaFailure), ids=lambda failure: failure.value)
async def test_when_jina_fails_the_agent_searches_by_words_alone(
    failure: JinaFailure, client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    jina.keeps_failing(failure)
    ollama.writes_next(IN_SCOPE, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "speech recognition"})

    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["search_mode"], answer["answer"], answer["sources"]) == ("bm25", ollama.answer, [SPEECH])


# The judgements each step needs Ollama to answer before it, and how many requests Ollama answers before the step's.
STEPS = {
    "scope judgement": ((), 0),
    "judgement of the chunks": ((IN_SCOPE,), 1),
    "rephrased question": ((IN_SCOPE, UNSUITABLE), 2),
    "answer": ((IN_SCOPE, SUITABLE), 2),
}


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
@pytest.mark.parametrize("step", list(STEPS))
async def test_a_question_answers_503_and_saves_nothing_when_ollama_fails_at_any_step(
    step: str, failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    judgements, answered = STEPS[step]
    ollama.writes_next(*judgements)
    ollama.fails_next(*[None] * answered, failure)

    response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    # The step's request was the last, where the course's falls back without a word. Ollama down refuses it before it
    # arrives.
    arrived = answered + (failure is not OllamaFailure.DOWN)
    assert (response.status_code, response.json(), len(ollama.chat_requests)) == (503, LLM_UNAVAILABLE, arrived)
    assert await conversations_held(client) == 0


@pytest.mark.parametrize(
    ("judgements", "unusable"),
    [
        ((), {"score": 150, "reason": "Beyond the scale."}),
        ((), {"score": "high", "reason": "Not a number."}),
        ((IN_SCOPE,), {"binary_score": "maybe", "reasoning": "Neither yes nor no."}),
        ((IN_SCOPE, UNSUITABLE), {"reasoning": "Without the question."}),
        ((IN_SCOPE, UNSUITABLE), rephrased(" \n")),
    ],
    ids=["score beyond 100", "score not a number", "neither yes nor no", "no rephrased question", "blank rephrased question"],
)
async def test_a_question_answers_503_and_saves_nothing_when_a_judgement_or_rephrased_question_is_unusable(
    judgements: tuple[dict[str, Any], ...],
    unusable: dict[str, Any],
    client: AsyncClient,
    database: BaseDatabase,
    ollama: FakeOllama,
) -> None:
    await hold_two_papers(database)
    # Then judgements the agent could use, so that only the unusable output fails the question.
    ollama.writes_next(*judgements, unusable, SUITABLE, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})

    assert (response.status_code, response.json(), await conversations_held(client)) == (503, LLM_UNAVAILABLE, 0)


async def test_a_question_answers_503_when_its_scope_judgement_is_cut_off_before_its_json_closes(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    # As when Ollama stops the model, where the course's scores 50, which refuses the question.
    ollama.writes_next('{"score": 8', as_structured_output=False)

    response = await client.post(ASK_AGENTIC, json={"query": "attention"})

    assert (response.status_code, response.json(), await conversations_held(client)) == (503, LLM_UNAVAILABLE, 0)


async def test_a_question_answers_422_naming_a_model_ollama_does_not_have_and_saves_nothing(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    ollama.lacks("llama3.2:3b")

    response = await client.post(ASK_AGENTIC, json={"query": "attention", "model": "llama3.2:3b"})

    # The scope judgement, the first step, was the last.
    assert (response.status_code, response.json(), len(ollama.chat_requests)) == (
        422,
        {"detail": "Ollama does not have the model 'llama3.2:3b'"},
        1,
    )
    assert await conversations_held(client) == 0


async def test_a_question_answers_503_and_saves_nothing_when_opensearch_does_not_answer(
    opensearch_down: None, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    ollama.writes_next(IN_SCOPE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention"})

    assert (response.status_code, response.json(), await conversations_held(client)) == (503, SEARCH_UNAVAILABLE, 0)


async def test_a_question_answers_500_without_the_exceptions_text_and_saves_nothing_when_postgresql_fails_to_save(
    postgresql_refusing_answers: None, client: AsyncClient, ollama: FakeOllama
) -> None:
    # Refused, so that its Answer reaches the saving without a Search.
    ollama.writes_next(OUT_OF_SCOPE)

    response = await client.post(ASK_AGENTIC, json={"query": "How do I bake bread?"})

    assert (response.status_code, response.json(), await conversations_held(client)) == (
        500,
        {"detail": "Failed to process question"},
        0,
    )


async def test_the_agent_neither_reads_the_cache_nor_writes_it(
    client: AsyncClient, database: BaseDatabase, redis: Redis, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes("Cached [arXiv:2411.00001].")
    await client.post(ASK, json={"query": "attention"})
    cached = redis.keys()
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.writes("Written by the agent [arXiv:2411.00001].")

    response = await client.post(ASK_AGENTIC, json={"query": "attention"})

    # Its Answer was written anew, though /ask cached one for the same question and settings, and nothing was cached.
    assert (response.json()["answer"], redis.keys()) == ("Written by the agent [arXiv:2411.00001].", cached)


async def test_deleting_a_conversation_the_agent_started_leaves_the_answer_ask_cached_for_the_same_question(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes("Cached [arXiv:2411.00001].")
    await client.post(ASK, json={"query": "attention"})
    ollama.writes_next(IN_SCOPE, SUITABLE)
    ollama.writes("Written by the agent [arXiv:2411.00001].")
    agents = (await client.post(ASK_AGENTIC, json={"query": "attention"})).json()
    await client.delete(f"{CONVERSATIONS}/{agents['conversation_id']}")

    response = await client.post(ASK, json={"query": "attention"})

    # From the cache, as the agent's Answer, which was never cached, was the one deleted.
    assert response.json()["answer"] == "Cached [arXiv:2411.00001].", response.json()


async def test_opening_a_conversation_tells_which_answers_the_agent_wrote_with_its_steps(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(IN_SCOPE, SUITABLE)
    first = (await client.post(ASK_AGENTIC, json={"query": "attention", **BY_WORDS_ALONE})).json()
    # A follow-up through /ask, rewritten into its standalone question.
    ollama.writes_next("What does attention cost?")
    follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"], **BY_WORDS_ALONE}
    await client.post(ASK, json=follow_up)

    agents, asks = await opened_answers(client, first["conversation_id"])

    assert (agents["agentic"], agents["reasoning_steps"], agents["search_mode"], agents["sources"]) == (
        True,
        first["reasoning_steps"],
        "bm25",
        [ATTENTION],
    )
    assert (asks["agentic"], asks["reasoning_steps"]) == (False, None)


async def test_a_follow_up_continues_its_conversation_and_one_in_a_conversation_that_does_not_exist_answers_404(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    ollama.writes_next("What does attention cost?", IN_SCOPE, SUITABLE)

    follow_up = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})
    asked = len(ollama.chat_requests)
    unknown = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", "conversation_id": str(uuid.uuid4())})

    assert follow_up.status_code == 200, follow_up.text
    assert follow_up.json()["conversation_id"] == first["conversation_id"]
    answers = await opened_answers(client, first["conversation_id"])
    assert [answer["question"] for answer in answers] == ["attention", "What does it cost?"]
    # Before any model was asked, and with nothing saved.
    assert (unknown.status_code, unknown.json(), len(ollama.chat_requests), await conversations_held(client)) == (
        404,
        CONVERSATION_NOT_FOUND,
        asked,
        1,
    )


async def test_a_follow_up_is_judged_searched_and_rephrased_from_its_standalone_question_rather_than_as_written(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    standalone = "What are the limitations of attention?"
    ollama.writes_next(standalone, IN_SCOPE, UNSUITABLE, rephrased("speech recognition"), SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "And its limitations?", **continuing(first), **BY_WORDS_ALONE})

    # As written, its pronoun would make it look out of scope, and its words match none of the Papers'.
    _, scope, first_grade, rephrase, second_grade, _ = ollama.chat_requests[3:]
    assert f"User Query: {standalone}\n" in scope["messages"][0]["content"]
    assert [f"User Question: {standalone}\n" in grade["messages"][0]["content"] for grade in (first_grade, second_grade)] == [
        True
    ] * 2
    assert f"Here is the initial question:\n{standalone}\n" in rephrase["messages"][0]["content"]
    searches = [step for step in response.json()["reasoning_steps"] if step["step"] == "search"]
    assert [(search["query"], search["chunks"]) for search in searches] == [(standalone, 1), ("speech recognition", 1)]


async def test_a_follow_up_is_rewritten_and_answered_with_the_conversations_last_10_questions_and_answers(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes("Answer 1")
    first = (await client.post(ASK, json={"query": "Attention 1?"})).json()
    for number in range(2, 12):
        ollama.writes(f"Answer {number}")
        await client.post(ASK, json={"query": f"Attention {number}?", **continuing(first)})
    ollama.writes_next("What is attention?", IN_SCOPE, SUITABLE)

    await client.post(ASK_AGENTIC, json={"query": "Attention 12?", **continuing(first), **BY_WORDS_ALONE})

    rewrite, _, _, written = ollama.chat_requests[-4:]
    # From the second Answer to the eleventh, without the first, each after its question as written, as /ask's.
    history = [
        message
        for number in range(2, 12)
        for message in ({"role": "user", "content": f"Attention {number}?"}, {"role": "assistant", "content": f"Answer {number}"})
    ]
    _, *rewritten_with, _ = rewrite["messages"]
    system, *written_with, last = written["messages"]
    assert (rewritten_with, written_with) == (history, history)
    # /ask's prompt, whose last message holds the Chunks, then the question as written, as /ask's.
    assert (system["content"], last["role"]) == (SYSTEM_PROMPT, "user")
    assert "### Question:\nAttention 12?\n\n" in last["content"]


async def test_a_follow_ups_standalone_question_is_its_first_step_and_its_search_query_returned_and_saved(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    ollama.writes_next("What does attention cost?", IN_SCOPE, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})

    steps = [
        # For a follow-up alone: the first question's steps begin with its scope judgement.
        {"step": "standalone", "question": "What does attention cost?"},
        {"step": "scope", "score": 82, "in_scope": True},
        {"step": "search", "attempt": 1, "query": "What does attention cost?", "chunks": 1},
        {"step": "grade", "relevant": True, "reasoning": "The Chunks explain it."},
    ]
    answer = response.json()
    assert (answer["query"], answer["search_query"], answer["reasoning_steps"]) == (
        "What does it cost?",
        "What does attention cost?",
        steps,
    )
    _, saved = await opened_answers(client, first["conversation_id"])
    assert (saved["question"], saved["search_query"], saved["reasoning_steps"]) == (
        "What does it cost?",
        "What does attention cost?",
        steps,
    )


async def test_an_out_of_scope_follow_ups_refusal_quotes_its_standalone_question(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    ollama.writes_next("How is attention used to bake bread?", OUT_OF_SCOPE)

    response = await client.post(ASK_AGENTIC, json={"query": "And to bake bread?", **continuing(first)})

    answer = response.json()
    assert (answer["answer"], answer["search_query"], answer["retrieval_attempts"]) == (
        out_of_scope_answer("How is attention used to bake bread?"),
        "How is attention used to bake bread?",
        0,
    )


@pytest.mark.parametrize(
    ("rewrite", "as_structured_output"),
    [("", True), (" \n", True), ('{"question": "What does attention', False)],
    ids=["empty", "blank", "cut off before its json closes"],
)
async def test_a_follow_up_whose_rewrite_holds_no_question_is_judged_and_searched_as_written_as_ask_searches_it(
    rewrite: str, as_structured_output: bool, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    ollama.writes_next(rewrite, as_structured_output=as_structured_output)
    ollama.writes_next(IN_SCOPE, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "attention cost", **continuing(first), **BY_WORDS_ALONE})

    answer = response.json()
    assert (answer["search_query"], answer["reasoning_steps"][0], answer["reasoning_steps"][2]["query"]) == (
        "attention cost",
        {"step": "standalone", "question": "attention cost"},
        "attention cost",
    )
    scope = ollama.chat_requests[4]
    assert "User Query: attention cost\n" in scope["messages"][0]["content"]


async def test_a_conversation_started_through_ask_continues_through_the_agent_each_answer_saying_whether_the_agent_wrote_it(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    ollama.writes("Attention weighs words [arXiv:2411.00001].")
    first = (await client.post(ASK, json={"query": "What is attention?", **BY_WORDS_ALONE})).json()
    ollama.writes_next("What does attention cost?", IN_SCOPE, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})

    # Rewritten and answered with /ask's question and Answer.
    asks_answer = [
        {"role": "user", "content": "What is attention?"},
        {"role": "assistant", "content": "Attention weighs words [arXiv:2411.00001]."},
    ]
    rewrite, _, _, written = ollama.chat_requests[1:]
    assert (rewrite["messages"][1:-1], written["messages"][1:-1]) == (asks_answer, asks_answer)
    agents = response.json()
    asks, saved = await opened_answers(client, first["conversation_id"])
    assert (agents["conversation_id"], asks["agentic"], asks["reasoning_steps"]) == (first["conversation_id"], False, None)
    assert (saved["agentic"], saved["reasoning_steps"]) == (True, agents["reasoning_steps"])


@pytest.mark.parametrize(
    ("judgements", "refusal"),
    [
        ((OUT_OF_SCOPE,), out_of_scope_answer("photosynthesis")),
        ((IN_SCOPE, rephrased("photosynthesis in plants")), NO_RELEVANT_PAPERS_ANSWER),
    ],
    ids=["out of scope", "no relevant papers"],
)
async def test_a_refusal_enters_the_history_a_later_follow_up_is_rewritten_and_answered_with(
    judgements: tuple[dict[str, Any], ...],
    refusal: str,
    client: AsyncClient,
    database: BaseDatabase,
    ollama: FakeOllama,
) -> None:
    await hold_two_papers(database)
    ollama.writes_next(*judgements)
    first = (await client.post(ASK_AGENTIC, json={"query": "photosynthesis", **BY_WORDS_ALONE})).json()
    asked = len(ollama.chat_requests)
    ollama.writes_next("What is attention?", IN_SCOPE, SUITABLE)

    await client.post(ASK_AGENTIC, json={"query": "And attention?", **continuing(first), **BY_WORDS_ALONE})

    rewrite, *_, written = ollama.chat_requests[asked:]
    refused = [{"role": "user", "content": "photosynthesis"}, {"role": "assistant", "content": refusal}]
    assert (rewrite["messages"][1:-1], written["messages"][1:-1]) == (refused, refused)


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_follow_up_answers_503_and_saves_nothing_when_ollama_fails_its_rewrite(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    # Ollama fails the rewrite alone, and would then judge the follow-up in scope and its Chunks suitable.
    ollama.fails_next(failure)
    ollama.writes_next(IN_SCOPE, SUITABLE)

    response = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", **continuing(first), **BY_WORDS_ALONE})

    # The rewrite was the last request, after the first question's three. Ollama down refuses it before it arrives.
    arrived = 3 + (failure is not OllamaFailure.DOWN)
    assert (response.status_code, response.json(), len(ollama.chat_requests)) == (503, LLM_UNAVAILABLE, arrived)
    assert len(await opened_answers(client, first["conversation_id"])) == 1


async def test_a_follow_up_answers_422_naming_a_model_ollama_does_not_have_from_its_rewrite_and_saves_nothing(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_two_papers(database)
    first = await ask_the_agent_first(client, ollama, "attention")
    ollama.lacks("llama3.2:3b")

    response = await client.post(ASK_AGENTIC, json={"query": "What does it cost?", "model": "llama3.2:3b", **continuing(first)})

    # The rewrite, the first request for the model, was the last.
    [rewrite] = ollama.chat_requests[3:]
    assert (response.status_code, response.json(), rewrite["model"]) == (
        422,
        {"detail": "Ollama does not have the model 'llama3.2:3b'"},
        "llama3.2:3b",
    )
    assert len(await opened_answers(client, first["conversation_id"])) == 1
