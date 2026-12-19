/** The API, reached through the interface's own server, which forwards /api/v1/* to it. */

/** A failure the API told of, with its fixed message, which the researcher is shown. */
export class ApiError extends Error {
  /** The HTTP status the API answered with. */
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

/** Whether the failure is the API's 404 for a Conversation it does not hold, as one deleted elsewhere. */
export function isConversationGone(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}

export interface ModelList {
  /** OLLAMA_MODEL, which Ollama may not have. */
  default: string;
  /** The models Ollama has that can write an Answer. */
  models: string[];
}

export async function getModels(signal?: AbortSignal): Promise<ModelList> {
  const response = await fetch("/api/v1/models", { signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

/** A Paper from whose Chunks an Answer was written, with the title and the PDF link its Chunks hold. */
export interface Source {
  arxiv_id: string;
  title: string;
  pdf_url: string;
}

/** How a Search matched: by words and meaning, `hybrid`, or by words alone, `bm25`. */
export type SearchMode = "hybrid" | "bm25";

/** A question, as /stream and /stream-agentic take it. */
export interface Question {
  query: string;
  /** Without one, the API answers with OLLAMA_MODEL. */
  model?: string;
  /** How many Chunks the Answer is written from, 1 to 10. */
  top_k: number;
  /** Whether the Search is by words and meaning, rather than by words alone. */
  use_hybrid: boolean;
  /** The Categories whose Chunks the Answer may be written from. Without them, those of every Category. */
  categories?: string[];
  /** The Conversation the question continues. Without one, it starts a new Conversation. */
  conversation_id?: string;
}

/**
 * A step the agent took, as /stream-agentic sends it once it ends, and as the agent's Answer keeps it, named by its
 * `step`.
 */
export type ReasoningStep =
  /** A follow-up's Standalone question, which the agent judges, searches for and rephrases. */
  | { step: "standalone"; question: string }
  /** The scope judgement: the question's score, from 0 to 100, and whether it is in scope, at 60 or more. */
  | { step: "scope"; score: number; in_scope: boolean }
  /** A Search: which of the agent's Searches it was, from 1, what it searched for, and how many Chunks it found. */
  | { step: "search"; attempt: number; query: string; chunks: number }
  /** The judgement of the Chunks a Search found, all together: whether they suit the question, and why. */
  | { step: "grade"; relevant: boolean; reasoning: string }
  /** The Rephrased question the agent searches next, as the Chunks it found did not suit the question. */
  | { step: "rephrase"; question: string };

/**
 * Where the question stands in its Conversation, as the first event of /stream reports it: the Conversation it belongs
 * to, and the question the Search used, rewritten with that Conversation's history when it is a follow-up.
 */
interface InConversation {
  /** The question the Search used: for a follow-up, the standalone question it was rewritten into. */
  search_query: string;
  /**
   * The Conversation the question continues, or the one it starts, which exists only once the Answer is saved, so that a
   * stopped or failed first question leaves no Conversation.
   */
  conversation_id: string;
}

/**
 * An event of /stream or /stream-agentic: with the agent, each of its steps first, then the Sources, with how the Search
 * matched and how many Chunks the Answer is written from, then each piece of the Answer's text, then the whole Answer
 * once it is saved, or an error with the API's fixed message. When no Chunk matches, /stream sends a single final event
 * that carries the Conversation's id and the question the Search used, as the first does, but not how it matched.
 */
export type AnswerEvent =
  | ReasoningStep
  | ({
      sources: Source[];
      /** How many Chunks the Answer is written from. */
      chunks_used: number;
      /** Null when no Search ran, as for the agent's refusal of an Out-of-scope question. */
      search_mode: SearchMode | null;
    } & InConversation)
  | { chunk: string }
  | ({ answer: string; done: true } & Partial<InConversation>)
  | { error: string };

/**
 * The question's Answer, event by event, as /stream delivers it, or /stream-agentic when the agent answers it.
 *
 * @throws ApiError when the API fails before the Answer starts, as with a 503 or a 422, or a 404 for a Conversation it
 *   does not hold
 */
export async function* streamAnswer(
  question: Question,
  withAgent: boolean,
  signal: AbortSignal,
): AsyncGenerator<AnswerEvent> {
  const response = await fetch(
    withAgent ? "/api/v1/stream-agentic" : "/api/v1/stream",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(question),
      signal,
    },
  );
  if (!response.ok) throw await failure(response);
  // EventSource cannot send a POST, so the server-sent events are read here, as the network delivers them: an event can
  // arrive in pieces, and several in one.
  const reader = response
    .body!.pipeThrough(new TextDecoderStream())
    .getReader();
  let received = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    received += value;
    let end;
    while ((end = received.indexOf("\n\n")) !== -1) {
      const event = received.slice(0, end);
      received = received.slice(end + 2);
      yield JSON.parse(event.replace(/^data: /, ""));
    }
  }
}

/** A Conversation as the list shows it, without its Answers. */
export interface ConversationSummary {
  /** The conversation_id a question gives to continue it. */
  id: string;
  /** Its first question, as written, as Conversations have no titles of their own. */
  name: string;
  /** When its last Answer was saved, in ISO 8601. */
  last_answer_saved_at: string;
}

/** The Conversations the API holds, the one whose last Answer is newest first, as many as it lists at once. */
export async function listConversations(
  signal?: AbortSignal,
): Promise<ConversationSummary[]> {
  const response = await fetch("/api/v1/conversations?limit=100", { signal });
  if (!response.ok) throw await failure(response);
  return (await response.json()).conversations;
}

/** An Answer as its Conversation holds it, with the question it replies to. */
export interface SavedAnswer {
  /** The question, as the researcher wrote it. */
  question: string;
  /** The question the Search used: for a follow-up, the standalone question it was rewritten into. */
  search_query: string;
  text: string;
  /** Its Sources as they were shown. */
  sources: Source[];
  /** Whether it asked for a Search by words and meaning, rather than by words alone. */
  use_hybrid: boolean;
  /** How its Search matched, or null when no Search ran, as for the agent's refusal of an Out-of-scope question. */
  search_mode: SearchMode | null;
  /** How many Chunks it was written from, or null when it was saved before the API saved that. */
  chunks_used: number | null;
  /** The steps the agent took, or null when the agent did not write it. */
  reasoning_steps: ReasoningStep[] | null;
}

/**
 * The Conversation's Answers, in order.
 *
 * @throws ApiError when the API cannot return them, as with a 404 for a Conversation that does not exist
 */
export async function getConversation(
  id: string,
  signal?: AbortSignal,
): Promise<SavedAnswer[]> {
  const response = await fetch(
    `/api/v1/conversations/${encodeURIComponent(id)}`,
    { signal },
  );
  if (!response.ok) throw await failure(response);
  return (await response.json()).answers;
}

/**
 * Delete the Conversation with its Answers. One the API no longer holds, as one deleted elsewhere, is gone all the same.
 *
 * @throws ApiError when the API cannot delete it
 */
export async function deleteConversation(id: string): Promise<void> {
  const response = await fetch(
    `/api/v1/conversations/${encodeURIComponent(id)}`,
    { method: "DELETE" },
  );
  if (!response.ok && response.status !== 404) {
    throw await failure(response);
  }
}

/** The API's fixed message for the failure, when the API told why, or the message given otherwise. */
export function messageOf(error: unknown, otherwise: string) {
  return error instanceof ApiError ? error.message : otherwise;
}

/** The API's failure, with its fixed message. */
async function failure(response: Response) {
  return new ApiError(await detail(response), response.status);
}

/** The API's fixed message for a failure, which FastAPI sends as the detail. */
async function detail(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  // A request the API refused as invalid has a list of errors as its detail.
  return typeof body?.detail === "string"
    ? body.detail
    : `The API answered ${response.status}`;
}
