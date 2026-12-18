"""
The agent: the course's graph, from its code at week7.0 rather than its README, with each of its errors fixed (README.md).

It judges whether the question is in scope, and refuses an Out-of-scope question without a Search. Otherwise it searches,
judges whether the Chunks found suit the question, searches once more with a Rephrased question when they do not, and
writes the Answer from the Chunks that suit it, or says that no Search found any. Every step runs with the question's
settings, and any failure fails the question, where the course's falls back without a word. Unlike the course's, which
answers each question on its own, a follow-up is first rewritten into its Standalone question, which the agent works
from, and its Answer is written with the Conversation's earlier questions and Answers, as /ask's (README.md).
"""

import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel
from src.exceptions import OllamaOutputUnusable
from src.schemas.api.ask import (
    AskRequest,
    GradeStep,
    ReasoningStep,
    RephraseStep,
    ScopeStep,
    SearchStep,
    Source,
    StandaloneStep,
)
from src.services.agents.config import GUARDRAIL_THRESHOLD, MAX_RETRIEVAL_ATTEMPTS
from src.services.agents.models import GradeDocuments, GuardrailScoring, QueryRewriteOutput
from src.services.agents.prompts import (
    GRADE_DOCUMENTS_PROMPT,
    GUARDRAIL_PROMPT,
    NO_RELEVANT_PAPERS_ANSWER,
    OUT_OF_SCOPE_ANSWER,
    REWRITE_PROMPT,
)
from src.services.answering import ChunksFound, embed_for_search, find_chunks
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.client import LangfuseTracer, RequestTrace
from src.services.langfuse.tracer import RAGTracer
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

# The reasoning of the judgement of a Search that found no Chunk, which no model is asked for, as in the course.
NO_CHUNK_FOUND = "The Search found no Chunks."


@dataclass(frozen=True)
class Context:
    """
    What a question's run of the graph reaches: the clients, the question with its settings, which every step runs with,
    where the course's fixes its model, top_k and Search mode in its configuration, and its trace, which every step is a
    span or a generation of, where the course's steps call methods its tracing client does not have (README.md).
    """

    opensearch_client: OpenSearchClient
    embeddings_client: JinaEmbeddingsClient
    ollama_client: OllamaClient
    request: AskRequest
    # The Conversation's earlier questions and Answers, as user and assistant messages, none for its first question.
    history: list[dict[str, str]]
    # The tracer that traces /ask and /stream, and the question's trace, None when tracing is off.
    tracer: RAGTracer
    trace: RequestTrace | None


@dataclass(frozen=True)
class Search:
    """A Search the agent ran: the Chunks it found and its search_mode, bm25 when it fell back to words alone."""

    found: ChunksFound
    search_mode: str


@dataclass(frozen=True)
class WrittenAnswer:
    """
    The Answer the agent gives, a refusal included: its text, its Sources, how many Chunks it was written from, and the
    search_mode of the Search they came from, or of the last that ran, none for an Out-of-scope question.
    """

    text: str
    sources: list[Source]
    chunks_used: int
    search_mode: str | None


@dataclass(frozen=True)
class AgentRun:
    """
    A question's run of the agent: the Answer it gave, the steps it took, how many Searches it ran, and the question it
    judged and searched for, a follow-up's Standalone question, or a Conversation's first question as written.
    """

    answer: WrittenAnswer
    reasoning_steps: list[ReasoningStep]
    retrieval_attempts: int
    search_query: str


class AgentState(TypedDict):
    """
    The state of a question's run of the graph. Unlike the course's, the steps are structured, as they are returned and
    saved, and the Chunks found reach the Answer, with their Sources, which the course's never writes (README.md).
    """

    # The question the agent judges, searches for and rephrases: as written, for a Conversation's first question, and a
    # follow-up's Standalone question once it is rewritten.
    question: str
    # What the next Search searches for: the question, then its Rephrased question.
    query: str
    # The Searches' tool calls and their results, each with its Search.
    messages: Annotated[list[AnyMessage], add_messages]
    retrieval_attempts: int
    in_scope: bool
    relevant: bool
    steps: Annotated[list[ReasoningStep], operator.add]
    # The Answer, once the graph's last step gives it.
    answer: WrittenAnswer | None


async def _structured_output[Output: BaseModel](
    runtime: Runtime[Context], name: str, prompt: str, output_type: type[Output], *, temperature: float
) -> Output:
    """
    The structured output the question's model writes for the prompt, sent as the chat's one message, as the course's
    sends it, through this repository's Ollama client, where the course's asks it for a method no revision of its client
    defines, so that every judgement falls back (README.md). It is a generation of the question's trace, under the name
    the course's agent gives its step's span.

    Raises:
        OllamaModelNotFound: Ollama does not have the question's model
        OllamaOutputUnusable: The model's output does not match its schema
        OllamaException: Ollama does not answer, or fails
    """
    context = runtime.context
    messages = [{"role": "user", "content": prompt}]
    with context.tracer.trace_generation(context.trace, context.request.model, messages, name=name) as generation:
        reply = await context.ollama_client.write_structured_output(
            messages, context.request.model, output_type, temperature=temperature
        )
        context.tracer.end_structured_generation(generation, reply)
    return reply.output


def _context_of(chunks: list[dict[str, Any]]) -> str:
    """The Chunks as the judgement of the Chunks reads them: each after its Paper's arXiv ID, as the Answer's prompt has them."""
    return "\n\n".join(f"[{number}. arXiv:{chunk['arxiv_id']}]\n{chunk['chunk_text']}" for number, chunk in enumerate(chunks, 1))


def _latest_search(state: AgentState) -> Search:
    """The Search that ran last, which its tool call's result holds."""
    result = state["messages"][-1]
    if not isinstance(result, ToolMessage) or not isinstance(result.artifact, Search):
        raise TypeError("The graph's last message is not a Search's result")
    return result.artifact


def first_step(state: AgentState, runtime: Runtime[Context]) -> str:
    """A follow-up is first rewritten into its Standalone question. A Conversation's first question is judged as written."""
    return "standalone_question" if runtime.context.history else "guardrail"


async def standalone_question(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """
    A follow-up's Standalone question, which the question's model rewrites it into with the Conversation's earlier
    questions and Answers, as /ask's, or the follow-up as written when the rewrite holds none. The agent judges, searches
    for and rephrases it, as a follow-up's pronouns make it look out of scope as written, and its words match nothing
    useful in the Index. Not in the course, which answers each question on its own (README.md). A generation of the
    question's trace, as /ask's rewrite is.
    """
    context = runtime.context
    messages = context.ollama_client.prompt_builder.create_standalone_question_messages(context.request.query, context.history)
    with context.tracer.trace_rewrite(context.trace, context.request.model, messages) as generation:
        rewrite = await context.ollama_client.rewrite_as_standalone_question(messages, context.request.model)
        context.tracer.end_generation(generation, rewrite)
    standalone = rewrite.text or context.request.query
    logger.info(f"Standalone question: {standalone!r}")
    return {"question": standalone, "query": standalone, "steps": [StandaloneStep(question=standalone)]}


async def guardrail(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """
    The scope judgement: the question's score from 0 to 100, with a reason, at temperature 0, as the course's. A failure
    fails the question, where the course's scores 50, which refuses it (README.md).
    """
    scoring = await _structured_output(
        runtime, "guardrail_validation", GUARDRAIL_PROMPT.format(question=state["question"]), GuardrailScoring, temperature=0
    )
    in_scope = scoring.score >= GUARDRAIL_THRESHOLD
    logger.info(f"Scope judgement: {scoring.score}, {'in scope' if in_scope else 'out of scope'}: {scoring.reason}")
    return {"in_scope": in_scope, "steps": [ScopeStep(score=scoring.score, in_scope=in_scope)]}


def after_guardrail(state: AgentState) -> str:
    """At the threshold or above, the question is searched for. Below, it is refused."""
    return "retrieve" if state["in_scope"] else "out_of_scope"


async def out_of_scope(state: AgentState) -> dict[str, Any]:
    """
    The refusal of an Out-of-scope question, the course's, which quotes the question judged, a follow-up's Standalone
    question, as an Answer without Sources or a Search.
    """
    refusal = WrittenAnswer(OUT_OF_SCOPE_ANSWER.format(question=state["question"]), sources=[], chunks_used=0, search_mode=None)
    return {"answer": refusal}


async def retrieve(state: AgentState) -> dict[str, Any]:
    """
    The tool call of the next Search, which the graph builds itself rather than a model choosing it, as in the course's
    code. Unlike the course's, it never gives up: the judgement of the Chunks decides when no Search is left (README.md).
    """
    attempt = state["retrieval_attempts"] + 1
    call = {"id": f"retrieve_{attempt}", "name": "retrieve_papers", "args": {"query": state["query"]}}
    return {"retrieval_attempts": attempt, "messages": [AIMessage(content="", tool_calls=[call])]}


@tool
async def retrieve_papers(query: str, runtime: ToolRuntime[Context, AgentState]) -> Command[None]:
    """
    Search the Chunks of the Papers the curator holds, as /ask searches, with the question's top_k, Search mode and
    Categories, falling back to words alone when Jina fails, where the course's searches with a fixed top_k and Search
    mode, and fails when Jina fails (README.md). The embedding and the Search are spans of the question's trace, as /ask's
    are, and the search_mode it runs with its root span's metadata.
    """
    context, request = runtime.context, runtime.context.request
    if runtime.tool_call_id is None:
        raise RuntimeError("The Search runs as a tool call only")

    async def embed(text: str) -> list[float]:
        with context.tracer.trace_embedding(context.trace, text):
            return await context.embeddings_client.embed_query(text)

    query_embedding, search_mode = await embed_for_search(embed, query, request.use_hybrid)
    with context.tracer.trace_search(context.trace, query, request.top_k, search_mode) as span:
        found = await find_chunks(
            context.opensearch_client, query, query_embedding, top_k=request.top_k, categories=request.categories
        )
        context.tracer.end_search(span, found.chunks, found.arxiv_ids, found.total)
    logger.info(f"Search {runtime.state['retrieval_attempts']} for {query!r} found {len(found.chunks)} Chunks ({search_mode})")

    result = ToolMessage(
        content=_context_of(found.chunks), artifact=Search(found, search_mode), tool_call_id=runtime.tool_call_id
    )
    step = SearchStep(attempt=runtime.state["retrieval_attempts"], query=query, chunks=len(found.chunks))
    return Command(update={"messages": [result], "steps": [step]})


async def grade_documents(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """
    The judgement of the Chunks the Search found, all together, as the course's: yes or no, with its reasoning, at
    temperature 0, against the question rather than the latest Rephrased question, which the course's judges (README.md).
    A Search that found no Chunk is judged unsuitable without asking the model, as in the course. A failure fails the
    question, where the course's judges the Chunks by whether their text is longer than 50 characters (README.md).
    """
    search = _latest_search(state)
    if not search.found.chunks:
        step = GradeStep(relevant=False, reasoning=NO_CHUNK_FOUND)
    else:
        prompt = GRADE_DOCUMENTS_PROMPT.format(context=_context_of(search.found.chunks), question=state["question"])
        grade = await _structured_output(runtime, "document_grading", prompt, GradeDocuments, temperature=0)
        step = GradeStep(relevant=grade.binary_score == "yes", reasoning=grade.reasoning)
    logger.info(f"Judgement of the Chunks: {'suitable' if step.relevant else 'unsuitable'}: {step.reasoning}")
    return {"relevant": step.relevant, "steps": [step]}


def after_grading(state: AgentState) -> str:
    """
    Suitable Chunks go to the Answer. Unsuitable ones go to a Rephrased question, unless no Search is left, which gives
    the reply that none found suitable Chunks at once, where the course's writes a second Rephrased question it never
    searches (README.md).
    """
    if state["relevant"]:
        return "generate_answer"
    return "rewrite_query" if state["retrieval_attempts"] < MAX_RETRIEVAL_ATTEMPTS else "no_relevant_papers"


async def rewrite_query(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """
    The Rephrased question, with its reasoning, from the question, at temperature 0.3, as the course's. A failure, or a
    blank Rephrased question, fails the question, where the course's appends " research paper arxiv machine learning" to
    the question (README.md).
    """
    rewrite = await _structured_output(
        runtime, "query_rewriting", REWRITE_PROMPT.format(question=state["question"]), QueryRewriteOutput, temperature=0.3
    )
    rephrased = rewrite.rewritten_query.strip()
    if not rephrased:
        raise OllamaOutputUnusable("The model wrote a blank Rephrased question")
    logger.info(f"Rephrased question: {rephrased!r}: {rewrite.reasoning}")
    return {"query": rephrased, "steps": [RephraseStep(question=rephrased)]}


async def generate_answer(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """
    The Answer, written from the suitable Chunks with /ask's prompt and the question as written, after the Conversation's
    earlier questions and Answers, as /ask's, with their Sources. The course's writes it with its own prompt, which allows
    citing Papers by title, for the latest Rephrased question, without Sources or a Conversation, and returns the
    exception's text as the Answer when it fails (README.md). The building of its prompt is a span of the question's
    trace, and the Answer a generation, as /ask's are.
    """
    context, search = runtime.context, _latest_search(state)
    with context.tracer.trace_prompt_construction(context.trace, search.found.chunks) as span:
        messages = context.ollama_client.prompt_builder.create_rag_messages(
            context.request.query, search.found.chunks, context.history
        )
        context.tracer.end_prompt(span, messages)
    with context.tracer.trace_generation(context.trace, context.request.model, messages) as generation:
        reply = await context.ollama_client.generate_rag_answer(messages, model=context.request.model)
        context.tracer.end_generation(generation, reply)
    return {"answer": WrittenAnswer(reply.text, search.found.sources, len(search.found.chunks), search.search_mode)}


async def no_relevant_papers(state: AgentState) -> dict[str, Any]:
    """The course's reply when no Search found Chunks that suit the question, as an Answer without Sources."""
    reply = WrittenAnswer(NO_RELEVANT_PAPERS_ANSWER, sources=[], chunks_used=0, search_mode=_latest_search(state).search_mode)
    return {"answer": reply}


def _build_graph() -> CompiledStateGraph[AgentState, Context, AgentState, AgentState]:
    """
    The course's graph, compiled, with a follow-up rewritten into its Standalone question before its scope judgement, and
    the Search left only once two have run, rather than after a third tool call.
    """
    workflow = StateGraph(AgentState, context_schema=Context, input_schema=AgentState, output_schema=AgentState)

    workflow.add_node("standalone_question", standalone_question)
    workflow.add_node("guardrail", guardrail)
    workflow.add_node("out_of_scope", out_of_scope)
    workflow.add_node("retrieve", retrieve)
    # Failures are raised, rather than given to a model as the tool's result.
    workflow.add_node("tool_retrieve", ToolNode([retrieve_papers], handle_tool_errors=False))
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("no_relevant_papers", no_relevant_papers)

    workflow.add_conditional_edges(START, first_step, ["standalone_question", "guardrail"])
    workflow.add_edge("standalone_question", "guardrail")
    workflow.add_conditional_edges("guardrail", after_guardrail, ["retrieve", "out_of_scope"])
    workflow.add_edge("out_of_scope", END)
    workflow.add_edge("retrieve", "tool_retrieve")
    workflow.add_edge("tool_retrieve", "grade_documents")
    workflow.add_conditional_edges("grade_documents", after_grading, ["generate_answer", "rewrite_query", "no_relevant_papers"])
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("no_relevant_papers", END)

    return workflow.compile()


class AgenticRAGService:
    """
    The agent, built once, at startup, with its graph compiled, where the course's builds it and compiles its graph on
    every request (README.md). It traces its steps with the tracer that traces /ask and /stream, where the course's
    rewrites the tracing client, so that /ask's and /stream's tracer breaks (README.md).
    """

    def __init__(
        self,
        opensearch_client: OpenSearchClient,
        embeddings_client: JinaEmbeddingsClient,
        ollama_client: OllamaClient,
        langfuse_tracer: LangfuseTracer,
    ) -> None:
        self.opensearch_client = opensearch_client
        self.embeddings_client = embeddings_client
        self.ollama_client = ollama_client
        self.tracer = RAGTracer(langfuse_tracer)
        self.graph = _build_graph()

    async def ask(self, request: AskRequest, history: list[dict[str, str]], trace: RequestTrace | None) -> AgentRun:
        """
        The agent's run for the question, with the question's model, top_k, Search mode and Categories: its Answer, with
        the steps it took and how many Searches it ran.

        Args:
            request: The question, as written, with its settings
            history: The Conversation's earlier questions and Answers, as user and assistant messages, none for its first
                question
            trace: The question's trace, which each step is a span or a generation of, None when tracing is off

        Raises:
            OpenSearchException: OpenSearch fails a Search
            OllamaModelNotFound: Ollama does not have the question's model
            OllamaOutputUnusable: A judgement or the Rephrased question does not match its schema
            OllamaException: Ollama does not answer, or fails, at any step
        """
        context = Context(
            self.opensearch_client, self.embeddings_client, self.ollama_client, request, history, self.tracer, trace
        )
        initial: AgentState = {
            "question": request.query,
            "query": request.query,
            "messages": [],
            "retrieval_attempts": 0,
            "in_scope": False,
            "relevant": False,
            "steps": [],
            "answer": None,
        }
        state = await self.graph.ainvoke(initial, context=context)
        answer: WrittenAnswer = state["answer"]
        return AgentRun(
            answer,
            reasoning_steps=state["steps"],
            retrieval_attempts=state["retrieval_attempts"],
            search_query=state["question"],
        )
