import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SleepClient } from "./sleep-client";

const fetchMock = vi.fn();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  render(<QueryClientProvider client={new QueryClient()}><SleepClient /></QueryClientProvider>);
});

describe("Sleep page", () => {
  it("runs only when asked, waits, and shows the counts", async () => {
    let answer: (value: unknown) => void = () => {};
    fetchMock.mockReturnValue(new Promise((r) => { answer = r; }));
    expect(screen.getByText("まだ睡眠を実行していません")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "睡眠を始める" }));
    expect(screen.getByRole("button", { name: "睡眠中" })).toBeDisabled();
    answer({ ok: true, status: 200, json: async () => ({ selected_episode_ids: ["a", "b"], semantic_memory_ids: ["c"], dream_dataset_path: null, adapter_id: null, adapter_status: null, dry_run: true }) });
    expect(await screen.findByRole("region", { name: "対象の出来事" })).toHaveTextContent("2件");
    expect(screen.getByRole("region", { name: "できた意味の記憶" })).toHaveTextContent("1件");
    expect(screen.getByText("候補はありません")).toBeInTheDocument();
  });

  it("says when it stopped", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 500, statusText: "x", text: async () => "disk" });
    await userEvent.click(screen.getByRole("button", { name: "睡眠を始める" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("睡眠が止まりました500 x: disk");
  });
});
