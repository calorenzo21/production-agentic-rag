import { vi } from "vitest";
import type {
  ModelList,
  ReasoningStep,
  SavedAnswer,
  SearchMode,
  Source,
} from "@/lib/api";

/** What the API returns when it fails, with its fixed message. */
export interface Failure {
  status: number;
  detail: string;
}

/** The id the API gives the Conversation that a question without a conversation_id starts. */
export const startedConversationId = "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90";

/** Where a question goes without the agent, and with it. */
const streamPath = "/api/v1/stream";
const streamAgenticPath = "/api/v1/stream-agentic";

/** The id of the question's trace in Langfuse, which the first event of /stream-agentic carries. */
const traceId = "4bf92f3577b34da6a3ce929d0e0e4736";

/**
 * An Answer as /stream or /stream-agentic delivers it, event by event, when the test writes them. The events are those
 * of the API: with the agent, each of its steps first, then the Sources, then each piece of text, then the whole
 * Answer, or an error.
 */
export class FakeStream {
  /** The questions sent to /stream or /stream-agentic, as the API received them. */
  readonly questions: Record<string, unknown>[] = [];
  /** The path each question was sent to. */
  readonly paths: string[] = [];
  /** Whether the researcher cancelled the request. */
  cancelled = false;

  private readonly encoder = new TextEncoder();
  private readonly body: ReadableStream<Uint8Array>;
  private controller!: ReadableStreamDefaultController<Uint8Array>;
  private text = "";
  /** The events held back to be delivered in a single read, when they are. */
  private together?: string[];

  constructor() {
    this.body = new ReadableStream({
      start: (controller) => {
        this.controller = controller;
      },
    });
  }

  /** A step the agent took, sent by /stream-agentic as it ends, before the first event. */
  step(step: ReasoningStep) {
    this.send(step);
  }

  /**
   * The first event, with the Sources, how many Chunks the Answer is written from, one for each Source unless the test
   * gives another number, and the Search mode, the one the question asked for unless the test gives another, as when the
   * Search fell back to words alone. Then the question the Search used, the question as written unless the test gives
   * the standalone question it was rewritten into, and the Conversation's id, and with the agent the trace's id.
   */
  start(sources: Source[] = [], search: Search = {}) {
    const question = this.questions.at(-1);
    this.send({
      sources,
      chunks_used: search.chunksUsed ?? sources.length,
      search_mode:
        search.searchMode === undefined
          ? question?.use_hybrid
            ? "hybrid"
            : "bm25"
          : search.searchMode,
      ...this.conversation(search.searchQuery),
      ...(this.paths.at(-1) === streamAgenticPath && { trace_id: traceId }),
    });
  }

  /** A piece of the Answer's text. */
  write(piece: string) {
    this.text += piece;
    this.send({ chunk: piece });
  }

  /** The final event, with the whole Answer, which ends the stream. */
  finish() {
    this.send({ answer: this.text, done: true });
    if (this.together) {
      this.controller.enqueue(this.encoder.encode(this.together.join("")));
      this.together = undefined;
    }
    this.controller.close();
  }

  /** A whole Answer, from its Sources to its final event, in a single read, as a short one may arrive. */
  answer(text: string, sources: Source[] = [], search: Search = {}) {
    this.together = [];
    this.start(sources, search);
    this.write(text);
    this.finish();
  }

  /**
   * The agent's refusal of an Out-of-scope question, once its scope judgement is sent: a first event without Sources,
   * Chunks or Search mode, as no Search ran, then its text in one piece, then the final event.
   */
  refuse(text: string) {
    this.answer(text, [], { searchMode: null, chunksUsed: 0 });
  }

  /**
   * The single event of an Answer for which no Chunk matched, which is final and starts or continues its Conversation
   * too. Only /stream sends it.
   */
  nothingFound() {
    this.send({
      answer:
        "I couldn't find any relevant information in the papers to answer your question.",
      sources: [],
      done: true,
      ...this.conversation(),
    });
    this.controller.close();
  }

  /** The end of the stream, before the Answer is complete. */
  breakOff() {
    this.controller.close();
  }

  /** An error event, with the API's fixed message, which ends the stream. */
  fail(error: string) {
    this.send({ error });
    this.controller.close();
  }

  /** The HTTP response to a question sent to the path, whose body the test writes. */
  respond(
    path: string,
    question: Record<string, unknown>,
    signal?: AbortSignal | null,
  ) {
    this.paths.push(path);
    this.questions.push(question);
    signal?.addEventListener("abort", () => {
      this.cancelled = true;
      // As fetch does, the body's reader fails with the reason.
      this.controller.error(signal.reason);
    });
    return new Response(this.body, {
      headers: { "Content-Type": "text/event-stream; charset=utf-8" },
    });
  }

  /** The question the Search used and the Conversation the question starts or continues, as the API reports them. */
  private conversation(searchQuery?: string) {
    const question = this.questions.at(-1);
    return {
      search_query: searchQuery ?? question?.query,
      conversation_id: question?.conversation_id ?? startedConversationId,
    };
  }

  /** A server-sent event, in two reads split within it, as the network may deliver it. */
  private send(data: Record<string, unknown>) {
    const event = `data: ${JSON.stringify(data)}\n\n`;
    if (this.together) {
      this.together.push(event);
      return;
    }
    const middle = Math.floor(event.length / 2);
    this.controller.enqueue(this.encoder.encode(event.slice(0, middle)));
    this.controller.enqueue(this.encoder.encode(event.slice(middle)));
  }
}

/** How the Search of an Answer the test writes ran, where it differs from what the question asked for. */
interface Search {
  /** The question the Search used, as the standalone question a follow-up was rewritten into. */
  searchQuery?: string;
  /** How it matched, or null when no Search ran. */
  searchMode?: SearchMode | null;
  /** How many Chunks the Answer is written from. */
  chunksUsed?: number;
}

const someModels: ModelList = {
  default: "llama3.2:1b",
  models: ["llama3.2:1b", "qwen2.5:7b"],
};

/**
 * An Answer a Conversation holds, with the steps the agent took when the agent wrote it. Unless the test gives them, it
 * asked for a Search by words and meaning, which matched so, and was written from a Chunk for each of its Sources.
 */
export type FakeAnswer = Omit<
  SavedAnswer,
  "reasoning_steps" | "use_hybrid" | "search_mode" | "chunks_used"
> &
  Partial<Pick<SavedAnswer, "use_hybrid" | "search_mode" | "chunks_used">> & {
    reasoning_steps?: ReasoningStep[];
  };

/** A Conversation the API holds, with its Answers in order, from which its listing comes. */
export interface FakeConversation {
  id: string;
  answers: FakeAnswer[];
}

const notFound = { status: 404, detail: "Conversation not found" };

/**
 * The API at the browser's HTTP edge: fetch answers what the API would, from what the test chooses, so the page runs
 * without the stack. Each question sent to /stream or /stream-agentic gets the next of the streams, in order.
 *
 * @returns the Conversations the API holds, the most recently active first, which the test can change as the API would
 */
export function fakeApi({
  models = someModels,
  stream = [],
  conversations = [],
}: {
  models?: ModelList | Failure;
  stream?: FakeStream | Failure | (FakeStream | Failure)[];
  conversations?: FakeConversation[] | Failure;
}) {
  const streams = Array.isArray(stream) ? [...stream] : [stream];
  const held = Array.isArray(conversations) ? [...conversations] : [];
  vi.stubGlobal(
    "fetch",
    async (input: RequestInfo | URL, init?: RequestInit) => {
      const request = new Request(
        new URL(
          input instanceof Request ? input.url : input,
          "http://127.0.0.1:3000",
        ),
        init,
      );
      const path = new URL(request.url).pathname;
      const id = path.match(/^\/api\/v1\/conversations\/([^/]+)$/)?.[1];
      const conversation = held.find((c) => c.id === id);
      if (request.method === "GET" && path === "/api/v1/models") {
        return reply(models);
      }
      if (request.method === "GET" && path === "/api/v1/conversations") {
        return Array.isArray(conversations)
          ? Response.json({
              conversations: held.map(listed),
              total: held.length,
            })
          : reply(conversations);
      }
      if (request.method === "GET" && id) {
        return reply(conversation ? opened(conversation) : notFound);
      }
      if (request.method === "DELETE" && id) {
        if (!conversation) return reply(notFound);
        held.splice(held.indexOf(conversation), 1);
        return new Response(null, { status: 204 });
      }
      const next = streams.shift();
      if (
        request.method === "POST" &&
        (path === streamPath || path === streamAgenticPath) &&
        next
      ) {
        return next instanceof FakeStream
          ? next.respond(path, await request.json(), init?.signal)
          : reply(next);
      }
      return Response.json({ detail: "Not Found" }, { status: 404 });
    },
  );
  return held;
}

const startedAt = "2026-12-11T10:00:00Z";
const savedAt = "2026-12-11T10:05:00Z";

/** The Conversation as GET /api/v1/conversations lists it, named by its first question. */
function listed({ id, answers }: FakeConversation) {
  return {
    id,
    name: answers[0].question,
    started_at: startedAt,
    last_answer_saved_at: savedAt,
  };
}

/**
 * The Conversation as GET /api/v1/conversations/{id} returns it, each Answer with what it was written with, and whether
 * the agent wrote it, with its steps.
 */
function opened({ id, answers }: FakeConversation) {
  return {
    id,
    started_at: startedAt,
    answers: answers.map((answer) => ({
      use_hybrid: true,
      search_mode: "hybrid",
      chunks_used: answer.sources.length,
      ...answer,
      agentic: answer.reasoning_steps !== undefined,
      reasoning_steps: answer.reasoning_steps ?? null,
      model: "llama3.2:1b",
      top_k: 3,
      categories: null,
      saved_at: savedAt,
    })),
  };
}

/** The API's JSON, or its failure with its fixed message. */
function reply(body: object | Failure) {
  return "status" in body
    ? Response.json({ detail: body.detail }, { status: body.status })
    : Response.json(body);
}
