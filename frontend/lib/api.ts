/** The API, reached through the interface's own server, which forwards /api/v1/* to it. */

/** A failure the API told of, with its fixed message, which the researcher is shown. */
export class ApiError extends Error {}

export interface ModelList {
  /** OLLAMA_MODEL, which Ollama may not have. */
  default: string;
  /** The models Ollama has that can write an Answer. */
  models: string[];
}

export async function getModels(signal?: AbortSignal): Promise<ModelList> {
  const response = await fetch("/api/v1/models", { signal });
  if (!response.ok) throw new ApiError(await detail(response));
  return response.json();
}

/** A Paper from whose Chunks an Answer was written, with the title and the PDF link its Chunks hold. */
export interface Source {
  arxiv_id: string;
  title: string;
  pdf_url: string;
}

/** A question, as /stream takes it. */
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
}

/**
 * An event of /stream: the Sources first, then each piece of the Answer's text, then the whole Answer once it is saved,
 * or an error with the API's fixed message.
 */
export type AnswerEvent =
  | { sources: Source[] }
  | { chunk: string }
  | { answer: string; done: true }
  | { error: string };

/**
 * The question's Answer, as /stream delivers it, event by event.
 *
 * @throws ApiError when the API fails before the Answer starts, as with a 503 or a 422
 */
export async function* streamAnswer(
  question: Question,
  signal: AbortSignal,
): AsyncGenerator<AnswerEvent> {
  const response = await fetch("/api/v1/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(question),
    signal,
  });
  if (!response.ok) throw new ApiError(await detail(response));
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

/** The API's fixed message for a failure, which FastAPI sends as the detail. */
async function detail(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  // A request the API refused as invalid has a list of errors as its detail.
  return typeof body?.detail === "string"
    ? body.detail
    : `The API answered ${response.status}`;
}
