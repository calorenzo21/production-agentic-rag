"""
A question answered through /ask, against a real PostgreSQL and OpenSearch, both disposable, with Jina AI and Ollama faked
at their HTTP edges. The Papers whose Chunks an Answer is written from are stored as the Ingestion stores them, then
indexed with the indexing module, as the DAG indexes them.
"""

import asyncio
import uuid

import pytest
from httpx import AsyncClient
from src.db.interfaces.base import BaseDatabase

from tests.api.hanging_server import HangingServer
from tests.fake_jina import Failure as JinaFailure
from tests.fake_jina import FakeJina
from tests.fake_ollama import Failure as OllamaFailure
from tests.fake_ollama import FakeOllama
from tests.papers import content, hold_and_index, paper, words

ASK = "/api/v1/ask"
STREAM = "/api/v1/stream"
CONVERSATIONS = "/api/v1/conversations"
# A request that reaches neither OpenSearch nor Ollama.
PAPERS = "/api/v1/papers/"
# A question asked by words alone, so that the Chunks it matches come back in the order of their BM25 scores.
BY_WORDS_ALONE = {"use_hybrid": False}
# What the API answers when OpenSearch fails the Search, whatever the failure, so that its text never reaches the caller.
SEARCH_UNAVAILABLE = {"detail": "Search service is currently unavailable"}
# What the API answers when Ollama does not answer or fails, whatever the failure, so that its text never reaches the caller.
LLM_UNAVAILABLE = {"detail": "LLM service is currently unavailable"}
# What the API answers any other failure, so that its text never reaches the caller either.
FAILED_TO_PROCESS = {"detail": "Failed to process question"}
# What the API answers a question in a Conversation that PostgreSQL does not hold.
CONVERSATION_NOT_FOUND = {"detail": "Conversation not found"}
# The Answer when no Chunk matches, which no model writes, the course's /ask's, which /stream gives too.
NO_CHUNK_ANSWER = "I couldn't find any relevant information in the papers to answer your question."
# The course's system prompt, as its Week 6 holds it in src/services/ollama/prompts/rag_system.txt, with its errors fixed
# (README.md).
SYSTEM_PROMPT = (
    "You are an AI assistant specialized in answering questions about academic papers from arXiv. Your task is to provide "
    "accurate, helpful answers based ONLY on the provided paper excerpts.\n"
    "\n"
    'CRITICAL: Do NOT add any introductory text, explanations, or formatting comments like "Here\'s the answer" or '
    '"Here\'s the JSON".\n'
    "\n"
    "Instructions:\n"
    "1. Base your answer STRICTLY on the provided paper excerpts\n"
    "2. If the excerpts don't contain enough information to answer the question, say so clearly\n"
    "3. Cite the specific papers (by arXiv ID) when providing information\n"
    "4. Be concise but comprehensive in your response - LIMIT YOUR RESPONSE TO 200 WORDS MAXIMUM\n"
    "5. Maintain academic accuracy and precision\n"
    "6. If multiple papers discuss the topic, synthesize the information coherently\n"
    "7. Use direct quotes from the chunks when particularly relevant\n"
    "8. Structure your answer logically with clear paragraphs when appropriate\n"
    "\n"
    "Remember:\n"
    "- Do NOT make up information not present in the excerpts\n"
    "- Do NOT use knowledge beyond what's provided in the paper excerpts\n"
    "- Always acknowledge uncertainty when the excerpts are ambiguous or incomplete\n"
    "- Prioritize relevance and clarity in your response\n"
    "- NEVER add introductory phrases or explanations before your response"
)


async def test_the_answer_comes_with_its_sources_one_per_paper_in_the_order_of_each_papers_best_chunk(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    ollama.writes("Attention weighs each word by its relevance [arXiv:2411.00002].")
    await hold_and_index(
        database,
        # Two Chunks that match, one per section, neither as well as the second Paper's.
        paper(
            "2411.00001",
            **content(
                ("Method", words(300, about="method") + " attention"),
                ("Results", words(300, about="result") + " attention attention"),
            ),
        ),
        # Its one Chunk matches best of all. The curator holds it at its second Version.
        paper(
            "2411.00002", version=2, **content(("Evaluation", words(300, about="evaluation") + " attention attention attention"))
        ),
    )

    response = await client.post(ASK, json={"query": "attention", "top_k": 10, **BY_WORDS_ALONE})

    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["answer"], answer["chunks_used"], answer["sources"]) == (
        "Attention weighs each word by its relevance [arXiv:2411.00002].",
        3,
        [
            # The PDF of the Version held, where the course's link, built from the arXiv ID, leads to arXiv's latest.
            {"arxiv_id": "2411.00002", "title": "The title of 2411.00002", "pdf_url": "https://arxiv.org/pdf/2411.00002v2"},
            {"arxiv_id": "2411.00001", "title": "The title of 2411.00001", "pdf_url": "https://arxiv.org/pdf/2411.00001v1"},
        ],
    )


async def test_ollama_receives_the_system_prompt_then_the_chunks_and_the_question_in_a_context_of_16384_tokens(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        # Each has one Chunk, its title and abstract, as it has no Content. The first matches the question best.
        paper("2411.00001", title="Attention in transformers", abstract="Attention weighs words."),
        paper("2411.00002", title="Recurrent networks", abstract="Some attention."),
    )

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})

    [chat] = ollama.chat_requests
    assert (chat["messages"], chat.get("options")) == (
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "### Context from Papers:\n\n"
                    "[1. arXiv:2411.00001]\nAttention in transformers\n\nAbstract: Attention weighs words.\n\n"
                    "[2. arXiv:2411.00002]\nRecurrent networks\n\nAbstract: Some attention.\n\n"
                    "### Question:\nattention\n\n"
                    "### Answer:\nProvide a natural, conversational response (not JSON) and cite sources using [arXiv:id] "
                    "format.\n\n"
                ),
            },
        ],
        # The course's temperature and top_p, which Ollama applies only among the options, and the context, fixed, which
        # Ollama would otherwise choose from the memory available.
        {"temperature": 0.7, "top_p": 0.9, "num_ctx": 16384},
    )


async def test_the_system_message_forbids_an_introduction_and_ends_by_forbidding_one_without_mentioning_json(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})

    [chat] = ollama.chat_requests
    system = chat["messages"][0]["content"].splitlines()
    # The course's line, after the system prompt's first, and its closing line, where the course's forbids them "before
    # your JSON response", though the last user message asks for an Answer that is not JSON.
    assert (system[2], system[-1]) == (
        'CRITICAL: Do NOT add any introductory text, explanations, or formatting comments like "Here\'s the answer" or '
        '"Here\'s the JSON".',
        "- NEVER add introductory phrases or explanations before your response",
    )


async def test_the_system_message_limits_the_answer_to_200_words_once(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})

    [chat] = ollama.chat_requests
    system = chat["messages"][0]["content"].splitlines()
    # In the instruction where the course's sets 300 words, without its later one that asks for fewer than 200.
    assert [line for line in system if "words" in line.lower()] == [
        "4. Be concise but comprehensive in your response - LIMIT YOUR RESPONSE TO 200 WORDS MAXIMUM"
    ]


async def test_the_system_message_asks_to_cite_the_papers_by_arxiv_id(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})

    [chat] = ollama.chat_requests
    system = chat["messages"][0]["content"].splitlines()
    # Not by title, which the course's allows, though the Chunks come with their arXiv IDs alone, which the interface
    # links.
    assert [line for line in system if "cite" in line.lower()] == [
        "3. Cite the specific papers (by arXiv ID) when providing information"
    ]


async def test_the_last_user_message_ends_after_the_question_with_the_course_closing_instruction(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    await client.post(ASK, json={"query": "attention", **BY_WORDS_ALONE})

    [chat] = ollama.chat_requests
    *_, last = chat["messages"]
    # All that follows the question.
    assert (last["role"], last["content"].rpartition("### Question:\nattention\n\n")[2]) == (
        "user",
        "### Answer:\nProvide a natural, conversational response (not JSON) and cite sources using [arXiv:id] format.\n\n",
    )


async def test_the_answer_is_the_free_text_its_model_wrote_from_the_request_stream_sends_but_not_streamed(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention", " weighs words", " [arXiv:2411.00001].")

    answer = (await client.post(ASK, json={"query": "attention"})).json()
    # With another top_k, which changes nothing with one Chunk indexed, as the same settings would be answered from the
    # cache, without a model.
    await client.post(STREAM, json={"query": "attention", "top_k": 4})

    # Without the course's structured output, whose JSON a model such as llama3.2:1b at times never closes, so that it
    # keeps writing until OLLAMA_TIMEOUT, where in free text it stops on its own.
    asked, streamed = ollama.chat_requests
    assert (answer["answer"], "format" in asked, asked) == (
        "Attention weighs words [arXiv:2411.00001].",
        False,
        {**streamed, "stream": False},
    )


async def test_the_default_model_is_ollama_model_and_a_question_can_ask_for_another(
    ollama_model_named_otherwise: str, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    await client.post(ASK, json={"query": "attention"})
    await client.post(ASK, json={"query": "attention", "model": "llama3.2:3b"})

    assert [chat["model"] for chat in ollama.chat_requests] == [ollama_model_named_otherwise, "llama3.2:3b"]


@pytest.mark.parametrize("failure", list(JinaFailure), ids=lambda failure: failure.value)
async def test_when_jina_fails_the_answer_is_written_from_a_search_by_words_alone(
    failure: JinaFailure, client: AsyncClient, database: BaseDatabase, jina: FakeJina, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Speech recognition for children"), paper("2411.00002"))
    jina.keeps_failing(failure)

    response = await client.post(ASK, json={"query": "speech recognition"})

    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["search_mode"], answer["answer"], [source["arxiv_id"] for source in answer["sources"]]) == (
        "bm25",
        ollama.answer,
        ["2411.00001"],
    )


async def test_when_no_chunk_matches_the_course_message_comes_back_without_sources(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Speech recognition for children"))

    response = await client.post(ASK, json={"query": "photosynthesis", **BY_WORDS_ALONE})

    answer = response.json()
    # A new Conversation's, as the question gave none.
    answer.pop("conversation_id")
    assert answer == {
        "query": "photosynthesis",
        "answer": NO_CHUNK_ANSWER,
        "sources": [],
        "chunks_used": 0,
        "search_mode": "bm25",
        "search_query": "photosynthesis",
    }
    # Without asking any model to write it.
    assert ollama.chat_requests == []


async def test_a_question_answers_503_without_the_exceptions_text_when_opensearch_does_not_answer(
    opensearch_down: None, client: AsyncClient, ollama: FakeOllama
) -> None:
    response = await client.post(ASK, json={"query": "attention"})

    assert (response.status_code, response.json(), ollama.chat_requests) == (503, SEARCH_UNAVAILABLE, [])


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_question_answers_503_without_the_exceptions_text_when_ollama_does_not_answer_or_fails(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.keeps_failing(failure)

    response = await client.post(ASK, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_question_answers_503_when_its_model_writes_an_empty_answer(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("")

    response = await client.post(ASK, json={"query": "attention"})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_question_answers_422_naming_a_model_ollama_does_not_have(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.lacks("llama3.2:3b")

    response = await client.post(ASK, json={"query": "attention", "model": "llama3.2:3b"})

    assert (response.status_code, response.json()) == (422, {"detail": "Ollama does not have the model 'llama3.2:3b'"})


async def test_a_question_answers_500_without_the_exceptions_text_and_leaves_no_conversation_when_postgresql_fails_to_save(
    postgresql_refusing_answers: None, client: AsyncClient
) -> None:
    # No Chunk matches, so its Answer, which no model writes, reaches the saving at once.
    response = await client.post(ASK, json={"query": "attention"})

    listed = (await client.get(CONVERSATIONS)).json()
    assert (response.status_code, response.json(), listed["total"]) == (500, FAILED_TO_PROCESS, 0)


async def test_a_question_without_a_conversation_starts_one_whose_id_comes_back_and_a_question_with_it_continues_it(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    first = (await client.post(ASK, json={"query": "attention"})).json()
    follow_up = (await client.post(ASK, json={"query": "attention", "conversation_id": first["conversation_id"]})).json()
    # Another question, as the same would be answered from the cache, without a model.
    another = (await client.post(ASK, json={"query": "transformers"})).json()

    assert follow_up["conversation_id"] == first["conversation_id"] != another["conversation_id"]
    # The follow-up is rewritten, then its Answer written, with the first question and its Answer, and the other
    # Conversation's Answer without them.
    assert [len(chat["messages"]) for chat in ollama.chat_requests] == [2, 4, 4, 2]


async def test_a_follow_ups_answer_is_written_with_the_earlier_questions_and_answers_in_order_before_the_last_user_message(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Attention weighs words.")
    first = (await client.post(ASK, json={"query": "What is attention?"})).json()
    conversation = {"conversation_id": first["conversation_id"]}
    ollama.writes("It scales quadratically.")
    await client.post(ASK, json={"query": "What does attention cost?", **conversation})

    await client.post(ASK, json={"query": "And how is it made cheaper?", **conversation})

    system, *history, last = ollama.chat_requests[-1]["messages"]
    assert (system["role"], history, last["role"]) == (
        "system",
        [
            {"role": "user", "content": "What is attention?"},
            {"role": "assistant", "content": "Attention weighs words."},
            {"role": "user", "content": "What does attention cost?"},
            {"role": "assistant", "content": "It scales quadratically."},
        ],
        "user",
    )
    # Which holds the Chunks, then the question as written.
    assert "### Question:\nAnd how is it made cheaper?\n\n" in last["content"]


async def test_only_the_last_10_answers_enter_the_history(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Answer 1")
    first = (await client.post(ASK, json={"query": "Attention 1?"})).json()
    conversation = {"conversation_id": first["conversation_id"]}
    for number in range(2, 12):
        ollama.writes(f"Answer {number}")
        await client.post(ASK, json={"query": f"Attention {number}?", **conversation})

    await client.post(ASK, json={"query": "Attention 12?", **conversation})

    _, *history, _ = ollama.chat_requests[-1]["messages"]
    # From the second Answer to the eleventh, without the first.
    assert [message["content"] for message in history] == [
        text for number in range(2, 12) for text in (f"Attention {number}?", f"Answer {number}")
    ]


async def test_a_failed_follow_up_leaves_its_conversations_history_as_it_was(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What is attention?"})).json()
    conversation = {"conversation_id": first["conversation_id"]}
    ollama.keeps_failing(OllamaFailure.SERVER_ERROR)
    failed = await client.post(ASK, json={"query": "What does attention cost?", **conversation})
    ollama.recovers()

    await client.post(ASK, json={"query": "What does attention cost?", **conversation})

    _, *history, _ = ollama.chat_requests[-1]["messages"]
    assert (failed.status_code, history) == (
        503,
        [{"role": "user", "content": "What is attention?"}, {"role": "assistant", "content": ollama.answer}],
    )


async def test_a_failed_first_question_leaves_no_conversation(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.keeps_failing(OllamaFailure.SERVER_ERROR)

    failed = await client.post(ASK, json={"query": "What is attention?"})

    # Its response holds no conversation_id to continue, so the list is asked for them.
    listed = (await client.get(CONVERSATIONS)).json()
    assert (failed.status_code, listed["total"]) == (503, 0)


async def test_the_no_chunk_answer_enters_the_history_of_the_next_question(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "photosynthesis", **BY_WORDS_ALONE})).json()
    # Rewritten as it is written, so that its Search finds the Chunk.
    ollama.writes_next("attention")

    await client.post(ASK, json={"query": "attention", "conversation_id": first["conversation_id"], **BY_WORDS_ALONE})

    # The first question's Answer was written by no model, so the follow-up's rewrite came first, then its Answer.
    [_, chat] = ollama.chat_requests
    _, *history, _ = chat["messages"]
    assert history == [
        {"role": "user", "content": "photosynthesis"},
        {"role": "assistant", "content": NO_CHUNK_ANSWER},
    ]


async def test_a_conversations_first_question_is_searched_as_written_without_a_rewrite(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    response = await client.post(ASK, json={"query": "What is attention?"})

    # Ollama was asked for the Answer alone.
    assert (response.json()["search_query"], len(ollama.chat_requests)) == ("What is attention?", 1)


async def test_a_follow_ups_answer_is_written_with_the_questions_as_written_rather_than_their_standalone_questions(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What is attention?"})).json()
    conversation = {"conversation_id": first["conversation_id"]}
    ollama.writes_next("What does attention cost?")
    await client.post(ASK, json={"query": "What does it cost?", **conversation})
    ollama.writes_next("How is the cost of attention made cheaper?")

    await client.post(ASK, json={"query": "And how is it made cheaper?", **conversation})

    _, *history, last = ollama.chat_requests[-1]["messages"]
    assert [message["content"] for message in history if message["role"] == "user"] == [
        "What is attention?",
        "What does it cost?",
    ]
    # The standalone question served the Search alone.
    assert "### Question:\nAnd how is it made cheaper?\n\n" in last["content"]


async def test_a_follow_up_is_searched_by_the_standalone_question_its_model_rewrites_it_into_which_comes_back_as_search_query(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(
        database,
        paper("2210.03629", title="ReAct: reasoning and acting in language models", abstract="Interleaved traces and actions."),
        paper("2302.04761", title="Toolformer: language models teach themselves to use tools", abstract="Self-supervised calls."),
    )
    ollama.writes("ReAct [arXiv:2210.03629] and Toolformer [arXiv:2302.04761].")
    first = (await client.post(ASK, json={"query": "Which language models use tools?", **BY_WORDS_ALONE})).json()
    # The model rewrites the follow-up into a standalone question, before the Search and the Answer.
    ollama.writes_next("What are the limitations of Toolformer?")

    follow_up = {"query": "And what are the second one's limitations?", "conversation_id": first["conversation_id"]}
    response = await client.post(ASK, json={**follow_up, **BY_WORDS_ALONE})

    # The Paper it names, which the follow-up as written matches none of the words of.
    answer = response.json()
    assert (answer["search_query"], [source["arxiv_id"] for source in answer["sources"]]) == (
        "What are the limitations of Toolformer?",
        ["2302.04761"],
    )


async def test_a_follow_up_is_rewritten_with_the_last_10_questions_and_answers_in_the_context_of_its_answer(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    ollama.writes("Answer 1")
    first = (await client.post(ASK, json={"query": "Attention 1?"})).json()
    conversation = {"conversation_id": first["conversation_id"]}
    for number in range(2, 12):
        ollama.writes(f"Answer {number}")
        await client.post(ASK, json={"query": f"Attention {number}?", **conversation})

    await client.post(ASK, json={"query": "Attention 12?", **conversation})

    # The rewrite comes before the Search, so before the Answer.
    rewrite, _ = ollama.chat_requests[-2:]
    _, *history, last = rewrite["messages"]
    assert (history, rewrite.get("options")) == (
        # From the second Answer to the eleventh, without the first, each after its question as written.
        [
            message
            for number in range(2, 12)
            for message in (
                {"role": "user", "content": f"Attention {number}?"},
                {"role": "assistant", "content": f"Answer {number}"},
            )
        ],
        # At temperature 0, so that a follow-up gets the same standalone question each time, in the Answer's context, and
        # bounded at 128 tokens, so that a model that never closes its JSON is stopped within seconds.
        {"temperature": 0, "num_ctx": 16384, "num_predict": 128},
    )
    # Which holds the follow-up as written.
    assert "Attention 12?" in last["content"]


@pytest.mark.parametrize("rewrite", ["", " \n"], ids=["empty", "blank"])
async def test_a_follow_up_whose_rewrite_comes_back_empty_is_searched_as_written(
    rewrite: str, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What is attention?", **BY_WORDS_ALONE})).json()
    ollama.writes_next(rewrite)

    follow_up = {"query": "What does attention cost?", "conversation_id": first["conversation_id"]}
    response = await client.post(ASK, json={**follow_up, **BY_WORDS_ALONE})

    answer = response.json()
    assert (answer["search_query"], answer["chunks_used"]) == ("What does attention cost?", 1)


async def test_a_follow_up_whose_rewrite_holds_no_question_is_searched_as_written(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What is attention?", **BY_WORDS_ALONE})).json()
    # Cut off before its JSON closes, as when Ollama stops the model.
    ollama.writes_next('{"question": "What does attention', as_structured_output=False)

    follow_up = {"query": "What does attention cost?", "conversation_id": first["conversation_id"]}
    response = await client.post(ASK, json={**follow_up, **BY_WORDS_ALONE})

    assert (response.status_code, response.json()["search_query"]) == (200, "What does attention cost?")


@pytest.mark.parametrize("failure", list(OllamaFailure), ids=lambda failure: failure.value)
async def test_a_follow_up_answers_503_without_the_exceptions_text_when_its_rewrite_fails_in_ollama(
    failure: OllamaFailure, client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What is attention?"})).json()
    # Ollama fails the rewrite alone, and would write the Answer.
    ollama.fails_next(failure)

    response = await client.post(ASK, json={"query": "What does it cost?", "conversation_id": first["conversation_id"]})

    assert (response.status_code, response.json()) == (503, LLM_UNAVAILABLE)


async def test_a_follow_up_answers_422_naming_a_model_ollama_does_not_have_from_its_rewrite(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))
    first = (await client.post(ASK, json={"query": "What is attention?"})).json()
    ollama.lacks("llama3.2:3b")

    follow_up = {"query": "What does it cost?", "conversation_id": first["conversation_id"], "model": "llama3.2:3b"}
    response = await client.post(ASK, json=follow_up)

    # The rewrite, the first request for the model, was the last: the model was not asked for an Answer.
    [_, rewrite] = ollama.chat_requests
    assert (response.status_code, response.json(), rewrite["model"]) == (
        422,
        {"detail": "Ollama does not have the model 'llama3.2:3b'"},
        "llama3.2:3b",
    )


async def test_a_question_in_a_conversation_that_does_not_exist_answers_404_without_an_answer(
    client: AsyncClient, database: BaseDatabase, ollama: FakeOllama
) -> None:
    await hold_and_index(database, paper("2411.00001", title="Attention in transformers"))

    response = await client.post(ASK, json={"query": "attention", "conversation_id": str(uuid.uuid4())})

    assert (response.status_code, response.json(), ollama.chat_requests) == (404, CONVERSATION_NOT_FOUND, [])


async def test_the_api_answers_another_request_while_a_question_waits_for_an_opensearch_that_does_not_answer(
    hanging_opensearch: HangingServer, client: AsyncClient
) -> None:
    async with hanging_opensearch.hanging() as asked:
        question = asyncio.create_task(client.post(ASK, json={"query": "attention"}))
        # Well before opensearch-py's timeout, 10 seconds, which a question that stalls the API would wait out first.
        async with asyncio.timeout(5):
            await asked.wait()
            papers = await client.get(PAPERS)

        assert (papers.status_code, question.done()) == (200, False)
    # OpenSearch then drops the Search's connection, so that the question is answered, and ends with the test.
    await question
