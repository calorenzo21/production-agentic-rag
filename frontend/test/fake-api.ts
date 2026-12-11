import { vi } from "vitest";
import type { ModelList, Source } from "@/lib/api";

/** What the API returns when it fails, with its fixed message. */
export interface Failure {
  status: number;
  detail: string;
}

/**
 * An Answer as /stream delivers it, event by event, when the test writes them. The events are those of the API: the
 * Sources first, then each piece of text, then the whole Answer, or an error.
 */
export class FakeStream {
  /** The questions sent to /stream, as the API received them. */
  readonly questions: Record<string, unknown>[] = [];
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

  /** The first event, with the Sources. */
  start(sources: Source[] = []) {
    this.send({
      sources,
      chunks_used: sources.length,
      search_mode: "hybrid",
      search_query: this.questions.at(-1)?.query,
      conversation_id: "0c7f3e2a-5b1d-4f8e-9a6c-2d4b8e1f7a90",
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
  answer(text: string, sources: Source[] = []) {
    this.together = [];
    this.start(sources);
    this.write(text);
    this.finish();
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

  /** The HTTP response to a question, whose body the test writes. */
  respond(question: Record<string, unknown>, signal?: AbortSignal | null) {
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

const someModels: ModelList = {
  default: "llama3.2:1b",
  models: ["llama3.2:1b", "qwen2.5:7b"],
};

/**
 * The API at the browser's HTTP edge: fetch answers what the API would, from what the test chooses, so the page runs
 * without the stack.
 */
export function fakeApi({
  models = someModels,
  stream,
}: {
  models?: ModelList | Failure;
  stream?: FakeStream | Failure;
}) {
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
      if (request.method === "GET" && path === "/api/v1/models") {
        return reply(models);
      }
      if (request.method === "POST" && path === "/api/v1/stream" && stream) {
        return stream instanceof FakeStream
          ? stream.respond(await request.json(), init?.signal)
          : reply(stream);
      }
      return Response.json({ detail: "Not Found" }, { status: 404 });
    },
  );
}

/** The API's JSON, or its failure with its fixed message. */
function reply(body: object | Failure) {
  return "status" in body
    ? Response.json({ detail: body.detail }, { status: body.status })
    : Response.json(body);
}
