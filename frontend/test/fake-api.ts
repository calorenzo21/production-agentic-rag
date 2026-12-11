import { vi } from "vitest";
import type { ModelList } from "@/lib/api";

/** What the API returns when it fails, with its fixed message. */
interface Failure {
  status: number;
  detail: string;
}

/**
 * The API at the browser's HTTP edge: fetch answers what the API would, from what the test chooses, so the page runs
 * without the stack.
 */
export function fakeApi({ models }: { models: ModelList | Failure }) {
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
        return "status" in models
          ? Response.json({ detail: models.detail }, { status: models.status })
          : Response.json(models);
      }
      return Response.json({ detail: "Not Found" }, { status: 404 });
    },
  );
}
