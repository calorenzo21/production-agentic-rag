/** Where the interface's server reaches the API. The browser reaches it only through that server, so the API needs no CORS. */
export const apiBaseUrl = process.env.API_BASE_URL ?? "http://127.0.0.1:8000";
