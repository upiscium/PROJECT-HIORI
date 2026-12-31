import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryClient } from "./memory-client";

const fetchMock = vi.fn();
const EPISODE = { id: "e", user_input: "said", response: "replied", record_type: "episodic_log" };

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

async function search(answer: () => Promise<unknown>) {
  fetchMock.mockImplementation(answer);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryClient /></QueryClientProvider>);
  await userEvent.type(screen.getByLabelText("記憶を探す言葉"), " tools ");
  await userEvent.click(screen.getByRole("button", { name: "検索" }));
}

const found = (db1: unknown[], db2: unknown[]) => Promise.resolve({ ok: true, status: 200, json: async () => ({ db1_results: db1, db2_results: db2 }) });

describe("Memory page", () => {
  it("shows what was found, and which half found nothing", async () => {
    await search(() => found([EPISODE], []));
    expect(await screen.findByText("said")).toBeInTheDocument();
    expect(screen.getByText("replied")).toBeInTheDocument();
    expect(screen.getByText("会話")).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "意味の記憶" })).toHaveTextContent("なし");
    expect(String(fetchMock.mock.calls[0][0])).toBe("/admin-proxy/memory/search?query=tools");
  });

  it("takes the Markdown marks out of the stored reply, not out of what the user said", async () => {
    await search(() => found([{ ...EPISODE, user_input: "- **said**", response: "- **replied**" }], []));
    expect(await screen.findByText("・replied")).toBeInTheDocument();
    expect(screen.getByText("- **said**")).toBeInTheDocument();
  });

  it("tells apart waiting, nothing found and a failure", async () => {
    let answer: (value: unknown) => void = () => {};
    await search(() => new Promise((r) => { answer = r; }));
    expect(screen.getByRole("status", { name: "検索中" })).toBeInTheDocument();
    answer(await found([], []));
    expect(await screen.findByText("見つかりません")).toBeInTheDocument();
  });

  it("says when the search failed", async () => {
    await search(() => Promise.reject(new TypeError("Failed to fetch")));
    expect(await screen.findByRole("alert")).toHaveTextContent("「tools」を探せませんでした灯織につながりません。");
    fetchMock.mockImplementation(() => found([EPISODE], []));
    await userEvent.click(screen.getByRole("button", { name: "検索" })); // the same words again
    expect(await screen.findByText("said")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
