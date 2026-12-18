# A Next.js interface in place of Gradio

Week 5 of the course adds a Gradio app, `src/gradio_app.py`, a thin client of `POST /api/v1/stream`, and Gradio leaves little control over how the interface looks. So this repository replaces it with a Next.js app styled with Tailwind, in `frontend/`. Like the course's Gradio app, it runs outside Compose, through `make ui`, and listens on `127.0.0.1:3000` only, like every port this repository publishes. The browser talks only to the Next.js server, which forwards `/api/v1/*` to the API, so the API needs no CORS. ADR 0002 makes the course's code the default, so the README records this as a Deviation.

## Considered Options

- **Gradio, as the course does**: rejected because its styling is limited to themes and CSS overrides on components it lays out itself.
- **The interface in a repository of its own**: rejected because it would need its own README, CI and pull requests, and a change to the API's contract would span two repositories.
- **The browser calling the API directly**: rejected because the API would then need CORS, a Deviation in the API made only for the interface.

## Consequences

The repository gains a Node toolchain beside Python's: Node 26 in `.nvmrc` and pnpm 11 in `packageManager`. No later Week touches the Gradio app, so its replacement needs no translation of later code. Week 7's agent has a place in it too: an Agent switch, on by default, sends questions to `/stream-agentic` (ADR 0008), and the interface shows the agent's steps as they arrive.
