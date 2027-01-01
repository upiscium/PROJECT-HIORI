import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatClient, SESSION_STORAGE_KEY } from "./chat-client";

const JA = { name: "own", lang: "ja-JP", localService: true, default: false };
const NET = { name: "net", lang: "ja-JP", localService: false, default: true };
type Piece = { text: string; voice: unknown; lang: string; onend?: () => void; onerror?: () => void };

let voices: unknown[];
let spoken: Piece[];
let synth: EventTarget & { getVoices: () => unknown[]; speak: (piece: Piece) => void; cancel: ReturnType<typeof vi.fn> };
const chats: Record<string, { role: string; content: string }[]> = {
  a: [{ role: "user", content: "やあ" }, { role: "assistant", content: "**一つ目**です。続きます。" }, { role: "user", content: "次" }, { role: "assistant", content: "二つ目" }],
  b: [{ role: "user", content: "別" }, { role: "assistant", content: "別の返事" }],
};

beforeEach(() => {
  voices = [NET, JA];
  spoken = [];
  synth = Object.assign(new EventTarget(), {
    getVoices: () => voices,
    speak: (piece: Piece) => void spoken.push(piece),
    // As a browser does: what was waiting ends with an error.
    cancel: vi.fn(() => { for (const piece of spoken.splice(0)) piece.onerror?.(); }),
  });
  vi.stubGlobal("speechSynthesis", synth);
  vi.stubGlobal("SpeechSynthesisUtterance", class { constructor(public text: string) {} });
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const id = /sessions\/(\w+)$/.exec(String(url))?.[1];
    return { ok: true, json: async () => (id ? { session_id: id, title: id, turns: chats[id] } : { sessions: [{ session_id: "a", title: "a" }, { session_id: "b", title: "b" }] }) };
  }));
  window.localStorage.setItem(SESSION_STORAGE_KEY, "a");
});
afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

async function open() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(<StrictMode><QueryClientProvider client={client}><ChatClient /></QueryClientProvider></StrictMode>);
  await screen.findByText("二つ目");
  return view;
}
const buttons = () => screen.queryAllByRole("button", { name: /^(読み上げ|止める)$/ }).map((button) => button.textContent);
const press = (at: number) => userEvent.click(screen.getAllByRole("button", { name: /^(読み上げ|止める)$/ })[at]);

describe("reading a reply aloud", () => {
  it("is offered for the replies only, and reads nothing by itself", async () => {
    await open();
    expect(buttons()).toEqual(["読み上げ", "読み上げ"]);
    expect(within(screen.getByText("やあ").closest(".chat-bubble") as HTMLElement).queryByRole("button")).toBeNull();
    expect(spoken).toEqual([]);
  });

  it("reads the words on the screen with the device's own voice, and is over at the last piece", async () => {
    await open();
    await press(0);
    expect(spoken.map((piece) => piece.text)).toEqual(["一つ目です。", "続きます。"]);
    for (const piece of spoken) expect(piece.voice).toBe(JA);
    expect(buttons()).toEqual(["止める", "読み上げ"]);
    act(() => spoken[1].onend?.());
    expect(buttons()).toEqual(["読み上げ", "読み上げ"]);
    expect(screen.queryByText("読み上げられませんでした")).toBeNull();
  });

  it("stops at a second press, also from the keyboard", async () => {
    await open();
    await press(0);
    await userEvent.keyboard("{Enter}");
    expect(spoken).toEqual([]);
    expect(buttons()).toEqual(["読み上げ", "読み上げ"]);
    expect(screen.queryByText("読み上げられませんでした")).toBeNull(); // the error of a stopped piece is no failure
  });

  it("stops the first reply when another is pressed", async () => {
    await open();
    await press(0);
    const old = spoken[1];
    await press(1);
    expect(spoken.map((piece) => piece.text)).toEqual(["二つ目"]);
    expect(buttons()).toEqual(["読み上げ", "止める"]);
    act(() => { old.onend?.(); old.onerror?.(); }); // told late
    expect(buttons()).toEqual(["読み上げ", "止める"]);
  });

  it.each([["no voice", []], ["only a voice over the network", [NET]]])("is not offered with %s", async (_name, list) => {
    voices = list;
    await open();
    expect(buttons()).toEqual([]);
  });

  it("is not offered where the browser cannot speak", async () => {
    vi.stubGlobal("speechSynthesis", undefined);
    await open();
    expect(buttons()).toEqual([]);
  });

  it("appears when the list of voices comes late, and never speaks once the voice is gone", async () => {
    voices = [];
    await open();
    voices = [JA];
    act(() => void synth.dispatchEvent(new Event("voiceschanged")));
    expect(buttons()).toHaveLength(2);
    voices = [NET];
    await press(0);
    expect(spoken).toEqual([]);
    expect(buttons()).toEqual([]);
  });

  it("says so when the device could not read", async () => {
    await open();
    await press(1);
    act(() => spoken[0].onerror?.());
    expect(screen.getByText("読み上げられませんでした").closest(".chat-bubble")).toHaveTextContent("二つ目");
    expect(buttons()).toEqual(["読み上げ", "読み上げ"]);
  });

  it("stops when another chat is opened, a new one is started, or the page is left", async () => {
    const view = await open();
    await press(0);
    await userEvent.click(screen.getByText("a", { selector: "b" }));
    await userEvent.click(screen.getByRole("button", { name: "b" }));
    await screen.findByText("別の返事");
    await waitFor(() => expect(spoken).toEqual([]));
    expect(buttons()).toEqual(["読み上げ"]);

    await press(0);
    act(() => void window.dispatchEvent(new Event("pagehide")));
    expect(spoken).toEqual([]);

    await press(0);
    await userEvent.click(screen.getByRole("button", { name: "新しい会話" }));
    expect(spoken).toEqual([]);

    view.unmount();
  });
});
