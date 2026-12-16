# The agent answers in Conversations, streamed

Week 7 of the course adds `/ask-agentic`, where a graph judges whether a question is in scope, searches, judges whether the Chunks found suit the question, searches again with a Rephrased question when they do not, and writes the Answer. It answers each question on its own and does not stream. This repository holds Conversations (ADR 0006), so `/ask-agentic` takes an optional `conversation_id` as `/ask` does, and a new `/stream-agentic` streams it, as `/stream` streams `/ask`. A Conversation can hold Answers from any of the four endpoints, and each Answer records whether the agent wrote it. A follow-up is first rewritten into its Standalone question, as in `/ask`, and the agent judges, searches and rephrases from that, then writes the Answer with the Conversation's earlier questions and Answers. The refusal of an Out-of-scope question, and the reply when no Search finds Chunks that suit the question, are Answers without Sources, saved like any other. Neither endpoint reads or writes the cache.

`/stream-agentic` opens once the Conversation and the model are checked, and sends an event as each step of the graph ends, then `/stream`'s events. A failure once it is open ends it with an `error` event and saves nothing. The course is a reference rather than a default (ADR 0010), so the README records all of this as a Deviation.

## Considered Options

- **Each question on its own, as in the course**: rejected because a follow-up such as "and its limitations?" is judged out of scope, or searched for as written, and its Answer is lost to the interface.
- **The agent as a mode of `/ask` and `/stream`**: rejected because it changes two endpoints the course leaves alone and spreads the graph through both.
- **A Conversation answered one way only**: rejected because it needs the way stored on the Conversation and an error of its own, for no gain to the researcher.
- **The guardrail judging a follow-up as written**: rejected because a follow-up's pronouns make it look out of scope.
- **Streaming as `/stream` does, every step before the stream opens**: rejected because the steps before the Answer take most of the time, during which the researcher would see nothing.
- **`/ask-agentic` itself streaming**: rejected because it changes the course's contract.

## Consequences

Through the agent, a first question costs at least three generations, a judgement of scope, one of the Chunks and the Answer, and a follow-up a fourth, its Standalone question. Refusals enter the history that later follow-ups are rewritten with. Unlike `/stream`'s, `/stream-agentic`'s failures of OpenSearch and Ollama are events rather than HTTP statuses.
