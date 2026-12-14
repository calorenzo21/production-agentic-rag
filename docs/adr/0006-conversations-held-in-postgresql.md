# Conversations held in PostgreSQL

The course answers each question on its own, in every Week, so a follow-up such as "and what are the second one's limitations?" finds nothing useful in the Index and gets an Answer that ignores what came before. So this repository holds Conversations: `/ask` and `/stream` take an optional `conversation_id`. A question without one starts a new Conversation, whose id the response returns, and a question with one continues it. The API keeps each Conversation in PostgreSQL, as the Answers it is made of. Each Answer holds its question, the standalone question it was found with, its text, its Sources as they were shown and the settings it was answered with, and is saved only once complete, so a Conversation exists from its first saved Answer.

Before a follow-up is searched, the question's model rewrites it, with the earlier questions and Answers, into a standalone question, and the Search uses that instead. The Answer is then generated through Ollama's `/api/chat` rather than `/api/generate`, with the earlier questions and Answers as messages of their roles. Their Chunks are not part of the history: each question finds its own, so an Answer's Sources are the Papers of its own Chunks. Only the last 10 Answers enter the history, and `num_ctx` is fixed at 16,384 tokens, so the prompt fits whatever context Ollama would choose on its own. ADR 0002 makes the course's code the default, so the README records all of this as a Deviation.

## Considered Options

- **Questions answered on their own, as in the course**: rejected because the interface is a conversation, and follow-ups are what a conversation is made of.
- **The interface sending the whole history with each question, the API holding nothing**: rejected so that Conversations outlive the browser, and the API can list, open and delete them.
- **Searching with the follow-up as written, or joined to the earlier questions**: rejected because a follow-up's pronouns match nothing in the Index, and joining the questions searches for all their subjects at once. The rewrite costs one more generation per follow-up, and none for a Conversation's first question.
- **The history written into `/api/generate`'s prompt**: rejected because the model would read its own earlier Answers as text in the user's message, which a chat template marks as its own.

## Consequences

PostgreSQL holds the researcher's questions as well as Papers, with no users or retention: a Conversation stays until it is deleted. The tables are the repository's own, as no later Week of the course adds one. Week 6's cache matches requests exactly, which cannot hold for a follow-up, whose Answer depends on its Conversation, and Week 7's `/ask-agentic` answers each question on its own unless a later decision gives it Conversations.

From Week 6, the course's cache serves only a Conversation's first question, keyed as the course keys it, by the question as written with its model, `top_k`, `use_hybrid` and Categories. A follow-up neither reads nor writes it. A hit starts a new Conversation and is saved in it like any other Answer, so it can be followed up. Deleting a Conversation removes its first Answer from the cache, so that asking the same question again writes a new Answer rather than returning the one deleted.
