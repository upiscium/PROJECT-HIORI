import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { requests, voiceLabel } from "@/lib/read-aloud";
import { ChatClient, SESSION_STORAGE_KEY } from "./chat-client";

const ZUNDA = { model: "vv", name: "normal", credit: "VOICEVOX:見本" };
const OTHER = { model: "sb", name: "neutral", credit: null };
const JA = { name: "own", lang: "ja-JP", localService: true, default: false };
type Asked = { text: string; voice: string; signal: AbortSignal; answer: (ok?: boolean) => Promise<void> };

let list: unknown;
let asked: Asked[];
let spoken: { text: string; onend?: () => void }[];
let device: unknown[];
let players: { src: string; heard: string[]; paused: boolean; onended: (() => void) | null }[];

beforeEach(() => {
  list = { enabled: true, voices: [ZUNDA, OTHER] };
  asked = [];
  spoken = [];
  players = [];
  device = [JA];
  vi.stubGlobal("speechSynthesis", Object.assign(new EventTarget(), { getVoices: () => device, speak: (piece: { text: string }) => void spoken.push(piece), cancel: () => void spoken.splice(0) }));
  vi.stubGlobal("SpeechSynthesisUtterance", class { constructor(public text: string) {} });
  vi.stubGlobal("Audio", class {
    src = ""; heard: string[] = []; paused = true; onended = null; onerror = null;
    constructor() { players.push(this); }
    play() { this.paused = false; this.heard.push(this.src); return Promise.resolve(); }
    pause() { this.paused = true; }
  });
  let made = 0;
  URL.createObjectURL = vi.fn(() => `blob:${++made}`);
  URL.revokeObjectURL = vi.fn();
  vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => {
    const json = (value: unknown) => Promise.resolve({ ok: true, status: 200, json: async () => value });
    if (String(url).endsWith("/api/speech/voices")) return list instanceof Error ? Promise.reject(list) : json(list);
    if (String(url).endsWith("/api/speech")) {
      const body = JSON.parse(String(init?.body));
      const signal = init?.signal as AbortSignal;
      return new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("stopped", "AbortError")));
        asked.push({ ...body, signal, answer: (ok = true) => act(async () => {
          resolve(ok ? { ok: true, status: 200, blob: async () => new Blob(["x"]) } : { ok: false, status: 503, statusText: "", text: async () => '{"detail":"SPEECH_DOWN"}' });
          await new Promise((done) => setTimeout(done, 5));
        }) });
      });
    }
    if (/sessions\/a$/.test(String(url))) return json({ session_id: "a", title: "a", turns: [{ role: "user", content: "やあ" }, { role: "assistant", content: "一つ目です。続きます。\n終わりです。" }, { role: "assistant", content: "別の返事" }] });
    return json({ sessions: [{ session_id: "a", title: "a" }] });
  }));
  window.localStorage.setItem(SESSION_STORAGE_KEY, "a");
});
afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

async function open() {
  const view = render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><ChatClient /></QueryClientProvider>);
  await screen.findByText("別の返事");
  await act(async () => { await new Promise((done) => setTimeout(done, 5)); });
  return view;
}
const choose = (label: string) => userEvent.selectOptions(screen.getByLabelText("声"), label);
const press = (name: string, at = 0) => userEvent.click(screen.getAllByRole("button", { name })[at]);
const ended = () => act(async () => { players[0].onended?.(); await new Promise((done) => setTimeout(done, 5)); });

describe("a voice of TSUMGI", () => {
  it.each([["off", { enabled: false, voices: [] }], ["unknown to an older server", new Error("404")]])("is not offered when it is %s, whatever was chosen before", async (_name, value) => {
    list = value;
    window.localStorage.setItem("hiori.voice", JSON.stringify(ZUNDA));
    await open();
    expect(screen.queryByLabelText("声")).toBeNull();
    await press("読み上げ");
    expect(asked).toEqual([]);
    expect(spoken.length).toBeGreaterThan(0);
  });

  it("is chosen from the list, where its credit stands, and remembered on this device", async () => {
    const { unmount } = await open();
    expect(screen.getByLabelText("声")).toHaveDisplayValue("端末の声");
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual(["端末の声", "VOICEVOX:見本", "neutral"]);
    await press("読み上げ");
    expect(asked).toEqual([]);
    await choose("VOICEVOX:見本");
    expect(spoken).toEqual([]); // the reading with the other voice stopped
    unmount();
    list = { enabled: true, voices: [] }; // TSUMGI does not answer now
    await open();
    expect(screen.getByLabelText("声")).toHaveDisplayValue("VOICEVOX:見本");
    await choose("端末の声");
    expect(window.localStorage.getItem("hiori.voice")).toBeNull();
  });

  it("reads from the first sentence on, and asks for the next one meanwhile", async () => {
    await open();
    await choose("VOICEVOX:見本");
    await press("読み上げ");
    expect(asked).toMatchObject([{ model: "vv", voice: "normal", text: "一つ目です。" }]);
    expect(players[0].heard).toHaveLength(1); // the silence, at the press
    expect(screen.getByText("声を用意しています")).toBeInTheDocument();
    await asked[0].answer();
    expect(screen.queryByText("声を用意しています")).toBeNull();
    expect(players[0].src).toBe("blob:1");
    expect(asked[1].text).toBe("続きます。\n終わりです。");
    await ended();
    expect(screen.getByText("声を用意しています")).toBeInTheDocument();
    await asked[1].answer();
    await ended();
    expect(screen.queryByRole("button", { name: "止める" })).toBeNull();
    expect([asked.length, players.length, spoken.length]).toEqual([2, 1, 0]);
    expect(URL.revokeObjectURL).toHaveBeenCalledTimes(2);
  });

  it("stops what is heard and what is still being made", async () => {
    await open();
    await choose("VOICEVOX:見本");
    await press("読み上げ");
    await asked[0].answer();
    await press("止める");
    expect(players[0].paused).toBe(true);
    expect(asked[1].signal.aborted).toBe(true);
    await press("読み上げ");
    await press("読み上げ"); // the other reply: its button still says so
    expect(asked[2].signal.aborted).toBe(true);
    expect(asked[3].text).toBe("別の返事");
    await waitFor(() => expect(screen.getAllByRole("button", { name: "止める" })).toHaveLength(1));
    expect(spoken).toEqual([]);
  });

  it("goes on with the device's voice where TSUMGI stopped, and says so", async () => {
    await open();
    await choose("VOICEVOX:見本");
    await press("読み上げ");
    await asked[0].answer();
    await asked[1].answer(false);
    expect(spoken).toEqual([]); // the sentence that is heard is heard to its end
    await ended();
    expect(spoken.map((piece) => piece.text)).toEqual(["続きます。\n終わりです。"]);
    expect(screen.getByText("TSUMGIが使えないため、端末の声です")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "止める" })).toBeInTheDocument();
  });

  it("says that it cannot read when the device has no voice either", async () => {
    device = [];
    await open();
    expect(screen.queryByRole("button", { name: "読み上げ" })).toBeNull();
    expect(screen.getByLabelText("声")).toHaveDisplayValue("端末の声（なし）");
    await choose("neutral");
    await press("読み上げ");
    await asked[0].answer(false);
    expect(screen.getByText("読み上げられませんでした")).toBeInTheDocument();
  });

  it("stops when the chat leaves the screen", async () => {
    const { unmount } = await open();
    await choose("neutral");
    await press("読み上げ");
    unmount();
    expect(asked[0].signal.aborted).toBe(true);
  });
});

it("puts short sentences together after the first, within the server's limit", () => {
  const made = requests("はい。" + "短い文です。".repeat(40) + "長い文".repeat(100));
  expect(made[0]).toBe("はい。");
  expect(made.length).toBeLessThan(12);
  for (const one of made) expect([...one].length).toBeLessThanOrEqual(160);
  expect(made.join("").replaceAll("\n", "")).toBe("はい。" + "短い文です。".repeat(40) + "長い文".repeat(100));
  expect(requests("…")).toEqual([]);
});

it("tells two voices with one credit apart", () => {
  const calm = { ...ZUNDA, name: "calm" };
  expect([voiceLabel(ZUNDA, [ZUNDA]), voiceLabel(ZUNDA, [ZUNDA, calm]), voiceLabel(OTHER, [OTHER])]).toEqual(["VOICEVOX:見本", "VOICEVOX:見本（normal）", "neutral"]);
});
