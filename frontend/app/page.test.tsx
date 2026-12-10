import { render, screen, waitFor, within } from "@testing-library/react";
import { expect, test } from "vitest";
import { fakeApi } from "@/test/fake-api";
import Page from "./page";

async function modelSelector() {
  const selector = await screen.findByRole("combobox", { name: "Model" });
  await waitFor(() => expect(selector).toBeEnabled());
  return selector;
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
