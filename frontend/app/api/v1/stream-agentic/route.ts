import { passThrough } from "@/lib/pass-through";

/** /stream-agentic, with the agent's steps, passed through to the browser as the API writes it, as /stream is. */
export function POST(request: Request) {
  return passThrough(request, "/api/v1/stream-agentic");
}
