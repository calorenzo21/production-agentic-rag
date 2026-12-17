import { apiBaseUrl } from "./api-base-url";

/**
 * The API's stream at the path, passed through to the browser as the API writes it. The rewrite that forwards the rest
 * of /api/v1/* would compress it for a browser, which accepts gzip, and deliver it only once the Answer is complete. A
 * route handler's response is flushed as it is written, compressed or not.
 */
export async function passThrough(request: Request, path: string) {
  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
      // When the researcher stops the Answer or leaves, the API sees its request end, and Ollama stops writing it.
      signal: request.signal,
    });
  } catch (error) {
    if (request.signal.aborted) throw error;
    console.error("The API cannot be reached", error);
    return Response.json(
      { detail: "The API cannot be reached" },
      { status: 502 },
    );
  }
  return new Response(response.body, {
    status: response.status,
    headers: {
      "Content-Type": response.headers.get("Content-Type") ?? "",
      "Cache-Control": "no-cache",
    },
  });
}
