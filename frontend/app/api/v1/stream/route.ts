import { passThrough } from "@/lib/pass-through";

/** /stream, passed through to the browser as the API writes it. */
export function POST(request: Request) {
  return passThrough(request, "/api/v1/stream");
}
