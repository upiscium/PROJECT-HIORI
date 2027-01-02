import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fileProblem, partRead } from "@/lib/given-file";
import { ChatClient } from "./chat-client";
import { PENDING_STORAGE_KEY, POLL } from "./durable-turn";

const fetchMock = vi.fn();
const TYPES = { types: { ".md": 1_000_000, ".txt": 1_000_000, ".pdf": 7_000_000 } };
const RESULT = { episode_id: "e", response: "読みました", valence: 0, arousal: 0, experience_id: null, model_id: "m", adapter_id: null };
const turn = (state: string, extra = {}) => ({ request_id: "r", attempt: 1, state, reason: state, cancel_requested: false, created_at: "t", updated_at: "t", result: null, result_unavailable: false, command_ticket: null, incarnation: null, ...extra });
const note = (text = "# メモ", name = "memo.md") => new File([text], name);

let types: unknown;
let answer: () => unknown;

function respond(value: unknown) {
  if (value instanceof Error) throw value;
  const refused = value as { status?: number; detail?: string };
  if (refused?.status) return { ok: false, status: refused.status, statusText: "x", text: async () => JSON.stringify({ detail: refused.detail }) };
  return { ok: true, status: 200, json: async () => value };
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_CHAT_TURNS", "1");
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.clear();
  POLL.every = POLL.first = POLL.cap = 0;
  types = TYPES;
  answer = () => turn("COMPLETED", { result: RESULT });
  fetchMock.mockReset();
  fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
    const path = url.replace(/^https?:\/\/[^/]+/, "");
    if (path === "/api/chat/file-types") return respond(types);
    if (path === "/api/chat/sessions") return respond(init?.method === "POST" ? { session_id: "s1", title: "" } : { sessions: [] });
    return respond(answer());
  });
});
afterEach(() => vi.unstubAllEnvs());

function open() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><ChatClient /></QueryClientProvider>);
}
const sent = () => fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/api/chat/turns")).map(([, init]) => JSON.parse(init.body));
const pick = async (file: File) => fireEvent.change(await screen.findByLabelText("渡すファイル"), { target: { files: [file] } });
const write = (text: string) => fireEvent.change(screen.getByLabelText("灯織への文"), { target: { value: text } });
const send = () => fireEvent.click(screen.getByRole("button", { name: "送信" }));

describe("a file with a message", () => {
  it.each([["off", { types: {} }], ["unknown to an older server", { status: 404, detail: "Not Found" }]])(
    "is not offered when it is %s", async (_name, value) => {
      types = value;
      open();
      await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/file-types"))).toBe(true));
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(screen.queryByRole("button", { name: "ファイル" })).toBeNull();
    },
  );

  it("is sent once with the message, shown as a mark, and not kept in the browser", async () => {
    answer = () => turn("COMPLETED", { result: RESULT, file_read: { shown: 4000, total: 12345, cut: true, unit: "chars", no_text: 0 } });
    open();
    await pick(note());
    expect(screen.getByText("memo.md")).toBeInTheDocument();
    write("要約して");
    send();
    expect(await screen.findByText("読みました")).toBeInTheDocument();
    expect(screen.getByText("ファイルの12,345字のうち、最初の4,000字を読みました")).toBeInTheDocument();
    expect(screen.getByText(/ファイル 1つ/)).toHaveTextContent("［ファイル 1つ］ 要約して");
    expect(screen.queryByText("memo.md")).toBeNull();
    write("それで?");
    send();
    await waitFor(() => expect(sent()).toHaveLength(2));
    const data = Buffer.from("# メモ").toString("base64");
    expect(sent()[0]).toMatchObject({ message: "要約して", attachments: [{ type: "file", name: "memo.md", data }] });
    expect(sent()[1].attachments).toEqual([]);
    expect(JSON.stringify(window.localStorage)).not.toContain(data);
  });

  it("needs words, can be taken away, and says why one is not taken", async () => {
    open();
    await pick(note());
    expect(screen.getByRole("button", { name: "送信" })).toBeDisabled();
    await pick(note("x", "photo.png")); // the one before stays
    expect(screen.getByRole("alert")).toHaveTextContent("選べるのは .md、.txt、.pdf です");
    fireEvent.click(screen.getByRole("button", { name: "「memo.md」を外す" }));
    write("やあ");
    send();
    await waitFor(() => expect(sent()).toHaveLength(1));
    expect(sent()[0].attachments).toEqual([]);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("comes back with the words when the server does not take it", async () => {
    answer = () => ({ status: 422, detail: "FILE_ENCODING" });
    open();
    await pick(note());
    write("要約して");
    send();
    expect(await screen.findByText("文字コードが分かりません。UTF-8で保存し直してください。")).toBeInTheDocument();
    expect(screen.getByLabelText("灯織への文")).toHaveValue("要約して");
    expect(screen.getByText("memo.md")).toBeInTheDocument();
  });

  it("keeps its request id after a lost connection, but not with another file", async () => {
    POLL.giveUpAfterErrors = 1;
    answer = () => new TypeError("lost");
    open();
    await pick(note());
    write("要約して");
    send();
    await screen.findByText("文を送れませんでした");
    send();
    await waitFor(() => expect(sent()).toHaveLength(2));
    await waitFor(() => expect(screen.getByText("memo.md")).toBeInTheDocument());
    await pick(note("べつ", "b.md"));
    send();
    await waitFor(() => expect(sent()).toHaveLength(3));
    const ids = sent().map((body) => body.request_id);
    expect(ids[0]).toBe(ids[1]);
    expect(ids[2]).not.toBe(ids[1]);
  });

  it("asks for the file again when a turn from before a reload failed", async () => {
    window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify({ request_id: "r", message: "要約して", session_id: null, file: true }));
    answer = () => turn("FAILED", { reason: "INTERRUPTED" });
    open();
    expect(await screen.findByText("ファイルを選び直してください")).toBeInTheDocument();
    expect(screen.getByLabelText("灯織への文")).toHaveValue("要約して");
  });
});

const read = (shown: number, total: number) => ({ shown, total, cut: shown < total, unit: "chars" as const, no_text: 0 });

it("says what is wrong with a file, and how much was read", () => {
  expect(fileProblem(note("", "a.md"), TYPES)).toBe("ファイルが空です");
  expect(fileProblem(note("x".repeat(1_000_001), "A.TXT"), TYPES)).toBe("ファイルが大きすぎます（1 MBまで）");
  expect(fileProblem(note("x", "A.TXT"), TYPES)).toBeNull();
  expect(fileProblem(note("x".repeat(1_000_001), "a.PDF"), TYPES)).toBeNull();
  expect(fileProblem(note("x".repeat(7_000_001), "a.pdf"), TYPES)).toBe("ファイルが大きすぎます（7 MBまで）");
  expect([partRead(null), partRead(read(5, 5))]).toEqual([null, null]);
  expect(partRead(read(0, 5))).toBe("ファイルを読めませんでした");
  expect(partRead({ ...read(3, 12), unit: "pages" })).toBe("PDFの12ページのうち、3ページ目の途中まで読みました");
  expect(partRead({ ...read(1, 1), unit: "pages", cut: true })).toBe("PDFの1ページのうち、1ページ目の途中まで読みました");
  expect(partRead({ ...read(4, 4), unit: "pages", no_text: 2 })).toBe("2ページは文字がなく、読めていません");
  expect(partRead({ ...read(4, 4), unit: "pages" })).toBeNull();
});
