import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";
import { expect, test } from "vitest";
import {
  type FakeConversation,
  FakeStream,
  fakeApi,
  startedConversationId,
} from "@/test/fake-api";
import Page from "./page";

async function ask(user: UserEvent, question: string) {
  await user.type(screen.getByRole("textbox", { name: "Question" }), question);
  await user.click(screen.getByRole("button", { name: "Send" }));
}

const attention = {
  arxiv_id: "1706.03762",
  title: "Attention Is All You Need",
  pdf_url: "https://arxiv.org/pdf/1706.03762v7",
};
const bert = {
  arxiv_id: "1810.04805",
  title:
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
  pdf_url: "https://arxiv.org/pdf/1810.04805v2",
};

/** Whether the researcher can send the question they wrote. */
function canSend() {
  return screen.queryByRole("button", { name: "Send" })?.matches(":enabled");
}

const t5 = {
  arxiv_id: "1910.10683",
  title:
    "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
  pdf_url: "https://arxiv.org/pdf/1910.10683v4",
};
const gpt3 = {
  arxiv_id: "2005.14165",
  title: "Language Models are Few-Shot Learners",
  pdf_url: "https://arxiv.org/pdf/2005.14165v4",
};

function theAnswer() {
  return screen.findByRole("article", { name: "Answer" });
}

/** Two Answers, the second to a follow-up searched by the standalone question it was rewritten into. */
const aboutTransformers: FakeConversation = {
  id: "5b7e2c1a-8d3f-4a6b-9c0e-1f2a3b4c5d6e",
  answers: [
    {
      question: "What are transformers?",
      search_query: "What are transformers?",
      text: "Transformers replace recurrence with **attention** [arXiv:1706.03762].",
      sources: [attention],
    },
    {
      question: "And what came after them?",
      search_query: "What models came after the Transformer?",
      text: "BERT pre-trains their encoder [arXiv:1810.04805], and T5 casts every task as text [arXiv:1910.10683].",
      sources: [bert, t5],
    },
  ],
};
const aboutFewShot: FakeConversation = {
  id: "9d4f6a2b-3c1e-4b7a-8e5d-0a1b2c3d4e5f",
  answers: [
    {
      question: "Can a language model learn from a few examples?",
      search_query: "Can a language model learn from a few examples?",
      text: "GPT-3 does, from examples in its prompt [arXiv:2005.14165].",
      sources: [gpt3],
    },
  ],
};

/** Three Answers, the first and the last written by the agent, the last to a follow-up. */
const aboutAttention: FakeConversation = {
  id: "3e8a1f5c-7b2d-4c9e-a1f0-6d5b4c3a2e1f",
  answers: [
    {
      question: "What is attention?",
      search_query: "What is attention?",
      text: "Attention weighs every token against every other [arXiv:1706.03762].",
      sources: [attention],
      reasoning_steps: [
        { step: "scope", score: 88, in_scope: true },
        { step: "search", attempt: 1, query: "What is attention?", chunks: 3 },
        {
          step: "grade",
          relevant: true,
          reasoning: "The Chunks define attention.",
        },
      ],
    },
    {
      question: "And BERT?",
      search_query: "How does BERT use attention?",
      text: "BERT attends in both directions [arXiv:1810.04805].",
      sources: [bert],
    },
    {
      question: "And its limitations?",
      search_query: "What are the limitations of BERT?",
      text: "Its input is capped at 512 tokens [arXiv:1810.04805].",
      sources: [bert],
      reasoning_steps: [
        { step: "standalone", question: "What are the limitations of BERT?" },
        { step: "scope", score: 79, in_scope: true },
        {
          step: "search",
          attempt: 1,
          query: "What are the limitations of BERT?",
          chunks: 0,
        },
        {
          step: "grade",
          relevant: false,
          reasoning: "The Search found no Chunks.",
        },
        { step: "rephrase", question: "BERT maximum sequence length" },
        {
          step: "search",
          attempt: 2,
          query: "BERT maximum sequence length",
          chunks: 2,
        },
        {
          step: "grade",
          relevant: true,
          reasoning: "The Chunks give BERT's input length.",
        },
      ],
    },
  ],
};

/**
 * Four Answers, each searched otherwise: by words and meaning, by words alone after asking for words and meaning,
 * by words and meaning before the API saved how many Chunks an Answer used, and not at all, by the agent's refusal.
 */
const searchedFourWays: FakeConversation = {
  id: "7c2d9e4f-1a3b-4c5d-8e6f-0a9b8c7d6e5f",
  answers: [
    {
      question: "What are transformers?",
      search_query: "What are transformers?",
      text: "Transformers replace recurrence with attention [arXiv:1706.03762].",
      sources: [attention],
      search_mode: "hybrid",
      chunks_used: 3,
    },
    {
      question: "And BERT?",
      search_query: "How does BERT use attention?",
      text: "BERT attends in both directions [arXiv:1810.04805].",
      sources: [bert],
      use_hybrid: true,
      search_mode: "bm25",
      chunks_used: 2,
    },
    {
      question: "And T5?",
      search_query: "How does T5 use attention?",
      text: "T5 casts every task as text [arXiv:1910.10683].",
      sources: [t5],
      search_mode: "hybrid",
      chunks_used: null,
    },
    {
      question: "How do I bake sourdough bread?",
      search_query: "How do I bake sourdough bread?",
      text: "I apologize, but I can only help with questions about academic research papers.",
      sources: [],
      search_mode: null,
      chunks_used: 0,
      reasoning_steps: [{ step: "scope", score: 4, in_scope: false }],
    },
  ],
};

function conversationList() {
  return screen.getByRole("complementary", { name: "Conversations" });
}

/** The names of the Conversations listed, in order. */
function listedConversations() {
  const list = within(conversationList()).queryByRole("list");
  return list
    ? within(list)
        .getAllByRole("button", { name: (name) => !name.startsWith("Delete") })
        .map((conversation) => conversation.textContent)
    : [];
}

/** Open the Conversation the list names so. */
async function openConversation(user: UserEvent, name: string) {
  await user.click(
    await within(conversationList()).findByRole("button", { name }),
  );
}

function theAnswers() {
  return within(screen.getByRole("region", { name: "Answers" }));
}

/** Wait until the Conversation shows so many Answers, as once it is opened. */
function untilShown(count: number) {
  return waitFor(() =>
    expect(
      theAnswers().getAllByRole("article", { name: "Answer" }),
    ).toHaveLength(count),
  );
}

/** The Answer's Sources, each as its title and the link to its PDF. */
function sourcesOf(answer: HTMLElement) {
  const sources = within(answer).getByRole("list", { name: "Sources" });
  return within(sources)
    .getAllByRole("link")
    .map((link) => [link.textContent, link.getAttribute("href")]);
}

/** The agent's steps the Answer shows, each as its text, or null when it shows none, as when they are collapsed. */
function stepsShown(answer: HTMLElement) {
  const steps = within(answer).queryByRole("list", { name: "Steps" });
  return steps
    ? within(steps)
        .getAllByRole("listitem")
        .map((step) => step.textContent)
    : null;
}

/** How the Answer says its Search matched and how many Chunks it used, or null when it says nothing of it. */
function searchShown(answer: HTMLElement) {
  return (
    within(answer).queryByRole("note", { name: "Search" })?.textContent ?? null
  );
}

/** Wait until the Answer being written is complete, when Send takes Stop's place again. */
function untilWritten() {
  return screen.findByRole("button", { name: "Send" });
}

async function modelSelector() {
  const selector = await screen.findByRole("combobox", { name: "Model" });
  await waitFor(() => expect(selector).toBeEnabled());
  return selector;
}

/** Show the controls for how the question is searched, which Gradio's app holds in its closed "Advanced Options". */
function openSettings(user: UserEvent) {
  return user.click(screen.getByRole("button", { name: "Settings" }));
}

/** Slide the number of Chunks to the value, which user-event cannot, as it does not step a slider with the keyboard. */
function setChunks(value: number) {
  fireEvent.change(screen.getByRole("slider", { name: "Chunks" }), {
    target: { value: String(value) },
  });
}

/** The switch that has the agent answer the question, through /stream-agentic, or not, through /stream. */
function agentSwitch() {
  return screen.getByRole("switch", { name: "Agent" });
}

function offered(selector: HTMLElement) {
  return within(selector)
    .getAllByRole("option")
    .map((option) => option.textContent);
}

test("the model selector lists the models the API returns, with the default chosen", async () => {
  fakeApi({
    models: { default: "llama3.2:1b", models: ["qwen2.5:7b", "llama3.2:1b"] },
  });

  render(<Page />);

  const selector = await modelSelector();
  expect(offered(selector)).toEqual(["qwen2.5:7b", "llama3.2:1b"]);
  expect(selector).toHaveValue("llama3.2:1b");
});

test("when the API does not list the default, another model is chosen", async () => {
  fakeApi({
    models: { default: "llama3.2:1b", models: ["qwen2.5:7b", "qwen2.5vl:7b"] },
  });

  render(<Page />);

  const selector = await modelSelector();
  expect(selector).toHaveValue("qwen2.5:7b");
});

test("when the API cannot list the models, the selector offers none", async () => {
  fakeApi({
    models: { status: 503, detail: "LLM service is currently unavailable" },
  });

  render(<Page />);

  const selector = await screen.findByRole("combobox", { name: "Model" });
  await waitFor(() =>
    expect(offered(selector)).toEqual(["No model available"]),
  );
  expect(selector).toBeDisabled();
});

test("sending a question shows the Answer piece by piece as the stream delivers it", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.start();
  stream.write("Transformers are");
  const answer = await theAnswer();
  await waitFor(() => expect(answer).toHaveTextContent("Transformers are"));

  stream.write(" a neural network architecture.");
  await waitFor(() =>
    expect(answer).toHaveTextContent(
      "Transformers are a neural network architecture.",
    ),
  );
  stream.finish();
});

test("a question is sent with the values the controls hold", async () => {
  const stream = new FakeStream();
  fakeApi({
    models: { default: "llama3.2:1b", models: ["llama3.2:1b", "qwen2.5:7b"] },
    stream,
  });
  const user = userEvent.setup();
  render(<Page />);

  await user.selectOptions(await modelSelector(), "qwen2.5:7b");
  await openSettings(user);
  setChunks(5);
  await user.click(
    screen.getByRole("switch", { name: "Search by words and meaning" }),
  );
  await user.type(screen.getByRole("textbox", { name: "Categories" }), "cs.LG");
  await ask(user, "What are transformers?");

  await waitFor(() =>
    expect(stream.questions).toEqual([
      {
        query: "What are transformers?",
        model: "qwen2.5:7b",
        top_k: 5,
        use_hybrid: false,
        categories: ["cs.LG"],
      },
    ]),
  );
});

test("a question is sent with 3 Chunks, by words and meaning and without Categories, by default", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await modelSelector();
  await ask(user, "What are transformers?");

  await waitFor(() =>
    expect(stream.questions).toEqual([
      {
        query: "What are transformers?",
        model: "llama3.2:1b",
        top_k: 3,
        use_hybrid: true,
      },
    ]),
  );
});

test.each([
  [0, 1],
  [15, 10],
])(
  "the Chunks slid to %i send %i, as a question takes 1 to 10",
  async (slid, sent) => {
    const stream = new FakeStream();
    fakeApi({ stream });
    const user = userEvent.setup();
    render(<Page />);

    await openSettings(user);
    setChunks(slid);
    await ask(user, "What are transformers?");

    await waitFor(() =>
      expect(stream.questions).toEqual([
        expect.objectContaining({ top_k: sent }),
      ]),
    );
  },
);

test("the Categories are sent as written between the commas, trimmed", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await openSettings(user);
  await user.type(
    screen.getByRole("textbox", { name: "Categories" }),
    " cs.AI ,cs.LG,, cs.CL ,",
  );
  await ask(user, "What are transformers?");

  await waitFor(() =>
    expect(stream.questions).toEqual([
      expect.objectContaining({ categories: ["cs.AI", "cs.LG", "cs.CL"] }),
    ]),
  );
});

test("blank Categories send none", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await openSettings(user);
  await user.type(screen.getByRole("textbox", { name: "Categories" }), " , ");
  await ask(user, "What are transformers?");

  await waitFor(() => expect(stream.questions).toHaveLength(1));
  expect(stream.questions[0]).not.toHaveProperty("categories");
});

test("an example question can be asked", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  const examples = screen.getByRole("list", { name: "Example questions" });
  await user.click(
    within(examples).getByRole("button", {
      name: "How do convolutional neural networks work?",
    }),
  );
  await user.click(screen.getByRole("button", { name: "Send" }));

  await waitFor(() =>
    expect(stream.questions).toEqual([
      expect.objectContaining({
        query: "How do convolutional neural networks work?",
      }),
    ]),
  );
});

test("the example questions are offered only before the first question", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  expect(
    screen.getByRole("list", { name: "Example questions" }),
  ).toBeInTheDocument();
  await ask(user, "What are transformers?");

  await theAnswer();
  expect(
    screen.queryByRole("list", { name: "Example questions" }),
  ).not.toBeInTheDocument();
});

test("the Answer is rendered as Markdown, and its raw HTML is not", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.answer(
    'Transformers **attend** to:\n\n- words\n- images\n\n<img src="x" onerror="alert(1)">',
  );

  const answer = await theAnswer();
  await waitFor(() => expect(answer).toContainHTML("<strong>attend</strong>"));
  expect(
    within(answer)
      .getAllByRole("listitem")
      .map((item) => item.textContent),
  ).toEqual(["words", "images"]);
  expect(answer.querySelector("img")).toBeNull();
  expect(answer).toHaveTextContent('<img src="x" onerror="alert(1)">');
});

test("every Source shows its title, linked to its PDF", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  // Four, as the course's Gradio app shows only the first three.
  stream.answer("Transformers are a neural network architecture.", [
    attention,
    bert,
    t5,
    gpt3,
  ]);

  const sources = await within(await theAnswer()).findByRole("list", {
    name: "Sources",
  });
  const links = within(sources).getAllByRole("link");
  expect(
    links.map((link) => [link.textContent, link.getAttribute("href")]),
  ).toEqual([
    ["Attention Is All You Need", "https://arxiv.org/pdf/1706.03762v7"],
    [
      "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
      "https://arxiv.org/pdf/1810.04805v2",
    ],
    [
      "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
      "https://arxiv.org/pdf/1910.10683v4",
    ],
    [
      "Language Models are Few-Shot Learners",
      "https://arxiv.org/pdf/2005.14165v4",
    ],
  ]);
});

test("an [arXiv:id] among the Sources links to its PDF, and one that is not stays plain text", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.answer(
    "Attention replaces recurrence [arXiv:1706.03762], as later work agrees [arXiv:2401.00001].",
    [attention],
  );

  const answer = await theAnswer();
  expect(
    await within(answer).findByRole("link", { name: "[arXiv:1706.03762]" }),
  ).toHaveAttribute("href", "https://arxiv.org/pdf/1706.03762v7");
  expect(
    within(answer).queryByRole("link", { name: "[arXiv:2401.00001]" }),
  ).toBeNull();
  expect(answer).toHaveTextContent("as later work agrees [arXiv:2401.00001].");
});

test("an [arXiv:id] numbered as the prompt numbers the Chunks links to its PDF too", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.answer(
    "Attention replaces recurrence [1. arXiv:1706.03762], as later work agrees [2. arXiv:2401.00001].",
    [attention],
  );

  const answer = await theAnswer();
  expect(
    await within(answer).findByRole("link", {
      name: "[1. arXiv:1706.03762]",
    }),
  ).toHaveAttribute("href", "https://arxiv.org/pdf/1706.03762v7");
  expect(
    within(answer).queryByRole("link", { name: "[2. arXiv:2401.00001]" }),
  ).toBeNull();
  expect(answer).toHaveTextContent(
    "as later work agrees [2. arXiv:2401.00001].",
  );
});

test("an [arXiv:id] within a link the Answer holds is left in that link", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.answer(
    "See [the **[arXiv:1706.03762]** paper](https://example.org/attention).",
    [attention],
  );

  const answer = await theAnswer();
  expect(
    await within(answer).findByRole("link", {
      name: "the [arXiv:1706.03762] paper",
    }),
  ).toHaveAttribute("href", "https://example.org/attention");
  expect(
    within(answer).queryByRole("link", { name: "[arXiv:1706.03762]" }),
  ).toBeNull();
});

test("sending is disabled while an Answer is being written", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.start();
  stream.write("Transformers are");
  await user.type(
    screen.getByRole("textbox", { name: "Question" }),
    "And BERT?",
  );
  await within(await theAnswer()).findByText("Transformers are");
  expect(canSend()).toBeFalsy();

  stream.write(" a neural network architecture.");
  stream.finish();
  await waitFor(() => expect(canSend()).toBe(true));
});

test("Enter in the Categories sends no other question while an Answer is being written", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.start();
  stream.write("Transformers are");
  await within(await theAnswer()).findByText("Transformers are");
  await user.type(
    screen.getByRole("textbox", { name: "Question" }),
    "And BERT?",
  );
  await openSettings(user);
  await user.type(
    screen.getByRole("textbox", { name: "Categories" }),
    "cs.CL{Enter}",
  );

  expect(screen.getAllByRole("article", { name: "Answer" })).toHaveLength(1);
  expect(stream.questions).toHaveLength(1);
});

test("Stop cancels the request, and another question can be sent", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.start();
  stream.write("Transformers are");
  await within(await theAnswer()).findByText("Transformers are");
  await user.click(screen.getByRole("button", { name: "Stop" }));

  expect(stream.cancelled).toBe(true);
  await user.type(
    screen.getByRole("textbox", { name: "Question" }),
    "What is BERT?",
  );
  expect(canSend()).toBe(true);
});

test.each([
  [503, "LLM service is currently unavailable"],
  [422, "Ollama does not have the model 'llama3.2:1b'"],
])("a %i shows the API's message", async (status, detail) => {
  fakeApi({ stream: { status, detail } });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");

  expect(await within(await theAnswer()).findByRole("alert")).toHaveTextContent(
    detail,
  );
});

test("an error event shows the API's message", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.start();
  stream.write("Transformers are");
  stream.fail("Failed to complete the answer");

  expect(await within(await theAnswer()).findByRole("alert")).toHaveTextContent(
    "Failed to complete the answer",
  );
});

test("Copy puts the Answer's text on the clipboard", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.answer("Transformers **attend** [arXiv:1706.03762].", [attention]);
  await user.click(
    await within(await theAnswer()).findByRole("button", { name: "Copy" }),
  );

  expect(await navigator.clipboard.readText()).toBe(
    "Transformers **attend** [arXiv:1706.03762].",
  );
});

test("an Answer whose stream ends before it is complete shows that it failed", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.start();
  stream.write("Transformers are");
  stream.breakOff();

  expect(await within(await theAnswer()).findByRole("alert")).toHaveTextContent(
    "The Answer could not be completed.",
  );
  await user.type(
    screen.getByRole("textbox", { name: "Question" }),
    "What is BERT?",
  );
  expect(canSend()).toBe(true);
});

test("a follow-up is sent with the Conversation's conversation_id", async () => {
  const first = new FakeStream();
  const followUp = new FakeStream();
  fakeApi({ stream: [first, followUp] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  first.answer("Transformers are a neural network architecture.", [attention]);
  await untilWritten();
  await ask(user, "And what are their limitations?");

  await waitFor(() =>
    expect(followUp.questions).toEqual([
      expect.objectContaining({
        query: "And what are their limitations?",
        conversation_id: startedConversationId,
      }),
    ]),
  );
});

test("starting a new Conversation sends the next question without a conversation_id", async () => {
  const first = new FakeStream();
  const next = new FakeStream();
  fakeApi({ stream: [first, next] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  first.answer("Transformers are a neural network architecture.", [attention]);
  await untilWritten();
  await user.click(screen.getByRole("button", { name: "New Conversation" }));

  expect(
    screen.queryByRole("article", { name: "Answer" }),
  ).not.toBeInTheDocument();
  await ask(user, "How do convolutional neural networks work?");
  await waitFor(() => expect(next.questions).toHaveLength(1));
  expect(next.questions[0]).not.toHaveProperty("conversation_id");
});

test("the list shows the Conversations the API returns, named by their first question", async () => {
  fakeApi({ conversations: [aboutFewShot, aboutTransformers] });

  render(<Page />);

  await waitFor(() =>
    expect(listedConversations()).toEqual([
      "Can a language model learn from a few examples?",
      "What are transformers?",
    ]),
  );
});

test("the list updates when an Answer completes", async () => {
  const stream = new FakeStream();
  const held = fakeApi({ stream, conversations: [aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await waitFor(() =>
    expect(listedConversations()).toEqual(["What are transformers?"]),
  );
  await ask(user, "Can a language model learn from a few examples?");
  stream.start([gpt3]);
  stream.write("GPT-3 does, from examples in its prompt.");
  await within(await theAnswer()).findByText(
    "GPT-3 does, from examples in its prompt.",
  );
  // The API saves the Answer, in the Conversation the question starts, before its final event.
  held.unshift(aboutFewShot);
  stream.finish();

  await waitFor(() =>
    expect(listedConversations()).toEqual([
      "Can a language model learn from a few examples?",
      "What are transformers?",
    ]),
  );
});

test("opening a Conversation shows its Answers with their questions and Sources, each [arXiv:id] linked", async () => {
  fakeApi({ conversations: [aboutFewShot, aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");

  await untilShown(2);
  const [first, second] = theAnswers().getAllByRole("article", {
    name: "Answer",
  });
  expect(theAnswers().getByText("What are transformers?")).toBeInTheDocument();
  expect(
    theAnswers().getByText("And what came after them?"),
  ).toBeInTheDocument();
  expect(first).toContainHTML("<strong>attention</strong>");
  expect(
    within(first).getByRole("link", { name: "[arXiv:1706.03762]" }),
  ).toHaveAttribute("href", "https://arxiv.org/pdf/1706.03762v7");
  expect(sourcesOf(first)).toEqual([
    ["Attention Is All You Need", "https://arxiv.org/pdf/1706.03762v7"],
  ]);
  expect(sourcesOf(second)).toEqual([
    [
      "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
      "https://arxiv.org/pdf/1810.04805v2",
    ],
    [
      "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
      "https://arxiv.org/pdf/1910.10683v4",
    ],
  ]);
});

test("asking in an opened Conversation continues it", async () => {
  const stream = new FakeStream();
  fakeApi({ stream, conversations: [aboutFewShot, aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");
  await untilShown(2);
  await ask(user, "Which of them is the largest?");

  await waitFor(() =>
    expect(stream.questions).toEqual([
      expect.objectContaining({
        query: "Which of them is the largest?",
        conversation_id: aboutTransformers.id,
      }),
    ]),
  );
});

test("deleting a Conversation deletes it in the API and removes it from the list", async () => {
  const held = fakeApi({ conversations: [aboutFewShot, aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await user.click(
    await within(conversationList()).findByRole("button", {
      name: "Delete “What are transformers?”",
    }),
  );

  await waitFor(() =>
    expect(listedConversations()).toEqual([
      "Can a language model learn from a few examples?",
    ]),
  );
  expect(held).toEqual([aboutFewShot]);
});

test("deleting the open Conversation leaves it, and the next question starts a new one", async () => {
  const stream = new FakeStream();
  fakeApi({ stream, conversations: [aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");
  await untilShown(2);
  await user.click(
    within(conversationList()).getByRole("button", {
      name: "Delete “What are transformers?”",
    }),
  );

  await waitFor(() =>
    expect(
      theAnswers().queryByRole("article", { name: "Answer" }),
    ).not.toBeInTheDocument(),
  );
  await ask(user, "What is BERT?");
  await waitFor(() => expect(stream.questions).toHaveLength(1));
  expect(stream.questions[0]).not.toHaveProperty("conversation_id");
});

test("opening a Conversation deleted elsewhere shows the API's message, removes it from the list and leaves a new one", async () => {
  const stream = new FakeStream();
  const held = fakeApi({ stream, conversations: [aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await waitFor(() =>
    expect(listedConversations()).toEqual(["What are transformers?"]),
  );
  held.splice(0);
  await openConversation(user, "What are transformers?");

  expect(await theAnswers().findByRole("alert")).toHaveTextContent(
    "Conversation not found",
  );
  await waitFor(() => expect(listedConversations()).toEqual([]));
  await ask(user, "What is BERT?");
  await waitFor(() => expect(stream.questions).toHaveLength(1));
  expect(stream.questions[0]).not.toHaveProperty("conversation_id");
});

test("a follow-up in a Conversation deleted elsewhere shows the API's message, removes it from the list and leaves a new one", async () => {
  const next = new FakeStream();
  const held = fakeApi({
    stream: [{ status: 404, detail: "Conversation not found" }, next],
    conversations: [aboutFewShot, aboutTransformers],
  });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");
  await untilShown(2);
  held.splice(1);
  await ask(user, "Which of them is the largest?");

  expect(await theAnswers().findByRole("alert")).toHaveTextContent(
    "Conversation not found",
  );
  expect(
    theAnswers().queryByRole("article", { name: "Answer" }),
  ).not.toBeInTheDocument();
  await waitFor(() =>
    expect(listedConversations()).toEqual([
      "Can a language model learn from a few examples?",
    ]),
  );
  await ask(user, "What is BERT?");
  await waitFor(() => expect(next.questions).toHaveLength(1));
  expect(next.questions[0]).not.toHaveProperty("conversation_id");
});

test("a stopped first question leaves no Conversation, so the next question starts one", async () => {
  const first = new FakeStream();
  const next = new FakeStream();
  fakeApi({ stream: [first, next] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  first.start([attention]);
  first.write("Transformers are");
  await within(await theAnswer()).findByText("Transformers are");
  await user.click(screen.getByRole("button", { name: "Stop" }));
  await ask(user, "What are transformers?");

  await waitFor(() => expect(next.questions).toHaveLength(1));
  expect(next.questions[0]).not.toHaveProperty("conversation_id");
});

test("a follow-up to an Answer for which nothing was found continues its Conversation", async () => {
  const first = new FakeStream();
  const followUp = new FakeStream();
  fakeApi({ stream: [first, followUp] });
  const user = userEvent.setup();
  render(<Page />);
  // Through /stream, as the agent answers no question with that single event.
  await openSettings(user);
  await user.click(agentSwitch());

  await ask(user, "What are quantum transformers?");
  first.nothingFound();
  await untilWritten();
  await ask(user, "And classical ones?");

  await waitFor(() =>
    expect(followUp.questions).toEqual([
      expect.objectContaining({ conversation_id: startedConversationId }),
    ]),
  );
});

test("an opened Conversation shows the standalone question a follow-up was searched with", async () => {
  fakeApi({ conversations: [aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");

  expect(
    await theAnswers().findByText(
      "Searched as: What models came after the Transformer?",
    ),
  ).toBeInTheDocument();
  // The first question, searched as written.
  expect(theAnswers().getAllByText(/^Searched as/)).toHaveLength(1);
});

test("a follow-up shows the standalone question it was searched with", async () => {
  const first = new FakeStream();
  const followUp = new FakeStream();
  fakeApi({ stream: [first, followUp] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  first.answer("Transformers are a neural network architecture.", [attention]);
  await untilWritten();
  await ask(user, "And their limitations?");
  followUp.answer(
    "Attention costs grow with the square of the length.",
    [attention],
    { searchQuery: "What are the limitations of transformers?" },
  );

  expect(
    await theAnswers().findByText(
      "Searched as: What are the limitations of transformers?",
    ),
  ).toBeInTheDocument();
  expect(theAnswers().getAllByText(/^Searched as/)).toHaveLength(1);
});

test("opening another Conversation while an Answer is being written cancels it", async () => {
  const stream = new FakeStream();
  fakeApi({ stream, conversations: [aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What is BERT?");
  stream.start([bert]);
  stream.write("BERT is");
  await within(await theAnswer()).findByText("BERT is");
  await openConversation(user, "What are transformers?");

  expect(stream.cancelled).toBe(true);
  await untilShown(2);
  expect(theAnswers().queryByText("What is BERT?")).not.toBeInTheDocument();
});

test("when the API cannot list the Conversations, the list shows its message", async () => {
  fakeApi({
    conversations: { status: 500, detail: "Failed to list Conversations" },
  });

  render(<Page />);

  expect(
    await within(conversationList()).findByRole("alert"),
  ).toHaveTextContent("Failed to list Conversations");
});

test("the Agent switch is on by default", async () => {
  fakeApi({});
  const user = userEvent.setup();
  render(<Page />);

  await openSettings(user);

  expect(agentSwitch()).toBeChecked();
});

test.each([
  ["on", "/api/v1/stream-agentic"],
  ["off", "/api/v1/stream"],
])(
  "with the Agent switch %s, a question goes to %s with the values the controls hold and the Conversation's id",
  async (agent, path) => {
    const stream = new FakeStream();
    fakeApi({
      models: { default: "llama3.2:1b", models: ["llama3.2:1b", "qwen2.5:7b"] },
      stream,
      conversations: [aboutTransformers],
    });
    const user = userEvent.setup();
    render(<Page />);

    await openConversation(user, "What are transformers?");
    await untilShown(2);
    await user.selectOptions(await modelSelector(), "qwen2.5:7b");
    await openSettings(user);
    if (agent === "off") await user.click(agentSwitch());
    setChunks(5);
    await user.click(
      screen.getByRole("switch", { name: "Search by words and meaning" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Categories" }),
      "cs.LG",
    );
    await ask(user, "Which of them is the largest?");

    await waitFor(() => expect(stream.paths).toEqual([path]));
    expect(stream.questions).toEqual([
      {
        query: "Which of them is the largest?",
        model: "qwen2.5:7b",
        top_k: 5,
        use_hybrid: false,
        categories: ["cs.LG"],
        conversation_id: aboutTransformers.id,
      },
    ]);
  },
);

test("the Agent switch keeps its value when a Conversation is opened", async () => {
  const stream = new FakeStream();
  fakeApi({ stream, conversations: [aboutAttention] });
  const user = userEvent.setup();
  render(<Page />);

  await openSettings(user);
  await user.click(agentSwitch());
  // Its last Answer, which the agent wrote.
  await openConversation(user, "What is attention?");
  await untilShown(3);

  expect(agentSwitch()).not.toBeChecked();
  await ask(user, "And GPT-3?");
  await waitFor(() => expect(stream.paths).toEqual(["/api/v1/stream"]));
});

test("the agent's steps show as they arrive", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "How do transformers handle long inputs?");
  stream.step({ step: "scope", score: 82, in_scope: true });
  const answer = await theAnswer();
  await waitFor(() => expect(stepsShown(answer)).toEqual(["In scope (82)"]));
  stream.step({
    step: "search",
    attempt: 1,
    query: "How do transformers handle long inputs?",
    chunks: 3,
  });
  stream.step({
    step: "grade",
    relevant: false,
    reasoning: "The Chunks describe recurrent networks.",
  });
  stream.step({
    step: "rephrase",
    question: "transformer attention over long sequences",
  });
  stream.step({
    step: "search",
    attempt: 2,
    query: "transformer attention over long sequences",
    chunks: 1,
  });
  stream.step({
    step: "grade",
    relevant: true,
    reasoning: "The Chunk describes sparse attention.",
  });

  await waitFor(() =>
    expect(stepsShown(answer)).toEqual([
      "In scope (82)",
      "Searched: 3 Chunks",
      "Not suitable",
      "Rephrased: “transformer attention over long sequences”",
      "Searched again: 1 Chunk",
      "Suitable",
    ]),
  );
});

test("the agent's steps collapse once the Answer's text begins, and open with a click", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.step({ step: "scope", score: 91, in_scope: true });
  stream.step({
    step: "search",
    attempt: 1,
    query: "What are transformers?",
    chunks: 3,
  });
  stream.step({
    step: "grade",
    relevant: true,
    reasoning: "The Chunks define the transformer.",
  });
  stream.start([attention]);
  const answer = await theAnswer();
  await within(answer).findByRole("list", { name: "Sources" });
  // The Sources come before the text, while the steps are still open.
  expect(stepsShown(answer)).toHaveLength(3);
  stream.write("Transformers are");
  await within(answer).findByText("Transformers are");

  expect(stepsShown(answer)).toBeNull();
  await user.click(within(answer).getByRole("button", { name: "Steps" }));
  expect(stepsShown(answer)).toEqual([
    "In scope (91)",
    "Searched: 3 Chunks",
    "Suitable",
  ]);
});

test("the agent's steps collapse once the Answer's text begins, though the researcher reopened them while it worked", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.step({ step: "scope", score: 91, in_scope: true });
  const answer = await theAnswer();
  const steps = await within(answer).findByRole("button", { name: "Steps" });
  await user.click(steps);
  await user.click(steps);
  expect(stepsShown(answer)).toEqual(["In scope (91)"]);
  stream.start([attention]);
  stream.write("Transformers are");
  await within(answer).findByText("Transformers are");

  expect(stepsShown(answer)).toBeNull();
});

test("the agent's refusal of an Out-of-scope question shows without Sources", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "How do I bake sourdough bread?");
  // The refusal's text arrives in one piece, after a first event without Sources.
  stream.step({ step: "scope", score: 4, in_scope: false });
  stream.refuse(
    "I apologize, but I can only help with questions about academic research papers in Computer Science, Artificial " +
      "Intelligence, and Machine Learning from arXiv.\n\nYour question: 'How do I bake sourdough bread?'",
  );
  await untilWritten();

  const answer = await theAnswer();
  expect(answer).toHaveTextContent(
    "Your question: 'How do I bake sourdough bread?'",
  );
  expect(
    within(answer).queryByRole("list", { name: "Sources" }),
  ).not.toBeInTheDocument();
  await user.click(within(answer).getByRole("button", { name: "Steps" }));
  expect(stepsShown(answer)).toEqual(["Out of scope (4)"]);
});

test("the agent's error event shows the API's message, and the next question starts a Conversation", async () => {
  const first = new FakeStream();
  const next = new FakeStream();
  fakeApi({ stream: [first, next] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  first.step({ step: "scope", score: 91, in_scope: true });
  first.start([attention]);
  first.write("Transformers are");
  first.fail("Failed to complete the answer");

  expect(await within(await theAnswer()).findByRole("alert")).toHaveTextContent(
    "Failed to complete the answer",
  );
  // The API saved nothing, so the Conversation the first event named does not exist.
  await ask(user, "What are transformers?");
  await waitFor(() => expect(next.questions).toHaveLength(1));
  expect(next.questions[0]).not.toHaveProperty("conversation_id");
});

test("Stop, while the agent works, cancels the request", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  stream.step({ step: "scope", score: 91, in_scope: true });
  const answer = await theAnswer();
  await waitFor(() => expect(stepsShown(answer)).toEqual(["In scope (91)"]));
  await user.click(screen.getByRole("button", { name: "Stop" }));

  expect(stream.cancelled).toBe(true);
  expect(await within(answer).findByText("Stopped")).toBeInTheDocument();
});

test("a reopened Conversation shows the agent's steps for each of its Answers, collapsed, and none for an Answer written without it", async () => {
  fakeApi({ conversations: [aboutAttention] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What is attention?");

  await untilShown(3);
  const [first, second, third] = theAnswers().getAllByRole("article", {
    name: "Answer",
  });
  expect(stepsShown(first)).toBeNull();
  await user.click(within(first).getByRole("button", { name: "Steps" }));
  expect(stepsShown(first)).toEqual([
    "In scope (88)",
    "Searched: 3 Chunks",
    "Suitable",
  ]);
  expect(
    within(second).queryByRole("button", { name: "Steps" }),
  ).not.toBeInTheDocument();
  expect(stepsShown(third)).toBeNull();
  await user.click(within(third).getByRole("button", { name: "Steps" }));
  expect(stepsShown(third)).toEqual([
    "Standalone question: “What are the limitations of BERT?”",
    "In scope (79)",
    "Searched: no Chunks",
    "Not suitable",
    "Rephrased: “BERT maximum sequence length”",
    "Searched again: 2 Chunks",
    "Suitable",
  ]);
});

test("opening the Conversation the researcher is in leaves its Answer being written", async () => {
  const stream = new FakeStream();
  fakeApi({ stream, conversations: [aboutTransformers] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");
  await untilShown(2);
  await ask(user, "Which of them is the largest?");
  stream.start([t5]);
  stream.write("T5 is");
  await theAnswers().findByText("T5 is");
  await openConversation(user, "What are transformers?");

  expect(stream.cancelled).toBe(false);
  expect(theAnswers().getAllByRole("article", { name: "Answer" })).toHaveLength(
    3,
  );
});

test.each([
  ["on", "/api/v1/stream-agentic"],
  ["off", "/api/v1/stream"],
])(
  "with the Agent switch %s, an Answer streamed through %s shows its Search mode and how many Chunks it used",
  async (agent, path) => {
    const stream = new FakeStream();
    fakeApi({ stream });
    const user = userEvent.setup();
    render(<Page />);
    await openSettings(user);
    if (agent === "off") await user.click(agentSwitch());

    await ask(user, "What are transformers?");
    // Three Chunks, two of them from the same Paper.
    stream.answer(
      "Transformers replace recurrence with attention [arXiv:1706.03762].",
      [attention, bert],
      { chunksUsed: 3 },
    );
    await untilWritten();

    expect(stream.paths).toEqual([path]);
    expect(searchShown(await theAnswer())).toBe(
      "Searched by words and meaning · 3 Chunks used",
    );
  },
);

test("an Answer whose Search by words and meaning fell back to words alone says so, unlike one asked by words alone", async () => {
  const fellBack = new FakeStream();
  const byWordsAlone = new FakeStream();
  fakeApi({ stream: [fellBack, byWordsAlone] });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "What are transformers?");
  // By words alone, though the question asked for words and meaning, as when Jina fails.
  fellBack.answer(
    "Transformers replace recurrence [arXiv:1706.03762].",
    [attention],
    {
      searchMode: "bm25",
    },
  );
  await untilWritten();
  await openSettings(user);
  await user.click(
    screen.getByRole("switch", { name: "Search by words and meaning" }),
  );
  await ask(user, "And BERT?");
  byWordsAlone.answer("BERT attends both ways [arXiv:1810.04805].", [bert]);
  await untilWritten();

  const [first, second] = theAnswers().getAllByRole("article", {
    name: "Answer",
  });
  expect(searchShown(first)).toBe("Fell back to words alone · 1 Chunk used");
  expect(searchShown(second)).toBe("Searched by words alone · 1 Chunk used");
});

test("the agent's refusal of an Out-of-scope question shows neither a Search mode nor Chunks used, as no Search ran", async () => {
  const stream = new FakeStream();
  fakeApi({ stream });
  const user = userEvent.setup();
  render(<Page />);

  await ask(user, "How do I bake sourdough bread?");
  stream.step({ step: "scope", score: 4, in_scope: false });
  stream.refuse(
    "I apologize, but I can only help with questions about academic research papers in Computer Science, Artificial " +
      "Intelligence, and Machine Learning from arXiv.",
  );
  await untilWritten();

  const answer = await theAnswer();
  expect(answer).toHaveTextContent("I apologize");
  expect(searchShown(answer)).toBeNull();
});

test("a reopened Conversation shows each Answer's Search mode and Chunks used, and the Search mode alone for an Answer saved without them", async () => {
  fakeApi({ conversations: [searchedFourWays] });
  const user = userEvent.setup();
  render(<Page />);

  await openConversation(user, "What are transformers?");

  await untilShown(4);
  expect(
    theAnswers().getAllByRole("article", { name: "Answer" }).map(searchShown),
  ).toEqual([
    "Searched by words and meaning · 3 Chunks used",
    "Fell back to words alone · 2 Chunks used",
    "Searched by words and meaning",
    null,
  ]);
});
