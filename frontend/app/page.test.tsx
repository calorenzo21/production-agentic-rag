import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";
import { expect, test } from "vitest";
import { FakeStream, fakeApi } from "@/test/fake-api";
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
