import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatClient, FIRST_POLL_MS, POLL_LIMIT_MS, SESSION_STORAGE_KEY, reviewCommand } from "./chat-client";

const fetchMock = vi.fn();
const EXPERIENCE = "experience-00000000-0000-4000-8000-000000000001";

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.clear();
});

afterEach(() => {
  vi.useRealTimers();
});

function renderWithQuery() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={client}><ChatClient /></QueryClientProvider>);
}

function chatResponse(extra: Record<string, unknown> = {}) {
  return {
    ok: true,
    json: async () => ({
      episode_id: "episode-1",
      response: "Visible answer",
      emotion: { valence: 0.1, arousal: 0.2, optimal_loss: 0.9 },
      model: { model_id: "google/gemma-4-E4B", adapter_id: null },
      ...extra,
    }),
  };
}

function statusResponse(status: string, reason: string | null = null) {
  return { ok: true, json: async () => ({ status, reason }) };
}

async function send(text: string) {
  const user = vi.isFakeTimers()
    ? userEvent.setup({ advanceTimers: vi.advanceTimersByTime.bind(vi) })
    : userEvent.setup();
  await user.type(screen.getByLabelText("灯織への文"), text);
  await user.click(screen.getByRole("button", { name: "送信" }));
  return user;
}

function sentBodies(): string[] {
  return fetchMock.mock.calls
    .filter(([url]) => String(url).endsWith("/api/chat"))
    .map(([, init]) => JSON.parse((init as RequestInit).body as string).message as string);
}

describe("ChatClient", () => {
  it("renders normal chat response without hidden thought fields", async () => {
    fetchMock.mockResolvedValue(chatResponse());
    renderWithQuery();
    await send("hello");

    expect(await screen.findByText("Visible answer")).toBeInTheDocument();
    expect(screen.queryByText(/hidden_thought|内部の考え/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/raw prompt|入力の全文/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/retrieved memory|出来事の記憶/i)).not.toBeInTheDocument();
    // No driver: no review actions.
    expect(screen.queryByRole("button", { name: "見直しを頼む" })).not.toBeInTheDocument();
  });

  it("offers no review where the server says it could not get anywhere (no incarnation), though the turn has an experience", async () => {
    fetchMock.mockResolvedValue(chatResponse({ experience_id: EXPERIENCE, incarnation: null }));
    renderWithQuery();
    await send("hello");
    expect(await screen.findByText("Visible answer")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /見直/ })).toBeNull();
    expect(screen.queryByText("今は使えません")).toBeNull();
  });

  it("gives the draft back and marks the turn when a send fails", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 500, statusText: "Server Error", text: async () => "boom" });
    renderWithQuery();
    await send("long message");

    const alert = (await screen.findByText("文を送れませんでした")).closest("[role=alert]");
    expect(alert).toHaveTextContent("500 Server Error: boom"); // an unknown cause: the server's own text stays readable
    expect(alert?.closest(".chat-bubble")).toHaveTextContent("long message"); // on the turn that failed
    expect(screen.getByLabelText("灯織への文")).toHaveValue("long message");
  });

  it("keeps plain Enter as a newline and ignores Ctrl+Enter while an IME is composing", async () => {
    renderWithQuery();
    const box = screen.getByLabelText("灯織への文");
    await userEvent.type(box, "line one{Enter}line two");
    expect(box).toHaveValue("line one\nline two");
    fireEvent.keyDown(box, { key: "Enter", ctrlKey: true, isComposing: true });
    // A send would have cleared the composer and, a microtask later, called fetch.
    expect(box).toHaveValue("line one\nline two");
    await act(async () => {});
    expect(sentBodies()).toEqual([]);
  });

  it("does not clear a draft when a review button sends a command", async () => {
    fetchMock.mockResolvedValue(chatResponse({ experience_id: EXPERIENCE, incarnation: "inc-1" }));
    renderWithQuery();
    const user = await send("hello");
    const box = screen.getByLabelText("灯織への文");
    await user.type(box, "half-written");
    await user.click(await screen.findByRole("button", { name: "見直しを頼む" }));
    await waitFor(() => expect(sentBodies()).toContain(`REVIEW_EXPERIENCE:${EXPERIENCE}`));
    expect(box).toHaveValue("half-written");
  });

  it("shows the user's turn and a spinner while waiting, and sends with Ctrl+Enter", async () => {
    let resolve: (value: unknown) => void = () => {};
    fetchMock.mockReturnValue(new Promise((r) => { resolve = r; }));
    renderWithQuery();
    const box = screen.getByLabelText("灯織への文");
    await userEvent.type(box, "hi there{Control>}{Enter}{/Control}");

    expect(await screen.findByText("hi there")).toBeInTheDocument();
    expect(box).toHaveValue("");
    expect(screen.getByRole("status", { name: "返事を作成中" })).toBeInTheDocument();

    await act(async () => resolve(chatResponse({ response: "Reply" })));
    expect(await screen.findByText("Reply")).toBeInTheDocument();
    expect(screen.queryByRole("status", { name: "返事を作成中" })).not.toBeInTheDocument();
  });

  it("builds the exact command text from a turn's experience", async () => {
    expect(reviewCommand("REVIEW_EXPERIENCE", EXPERIENCE)).toBe(`REVIEW_EXPERIENCE:${EXPERIENCE}`);
    expect(reviewCommand("COMMIT_REVIEW_EXPERIENCE", EXPERIENCE)).toBe(
      `COMMIT_REVIEW_EXPERIENCE:1:${EXPERIENCE}`,
    );
    fetchMock.mockResolvedValue(chatResponse({ experience_id: EXPERIENCE, incarnation: "inc-1" }));
    renderWithQuery();
    const user = await send("hello");
    await user.click(await screen.findByRole("button", { name: "見直しを頼む" }));
    await waitFor(() => expect(sentBodies()).toContain(`REVIEW_EXPERIENCE:${EXPERIENCE}`));
    const commit = (await screen.findAllByRole("button", { name: "見直す約束にする" }))[0];
    await user.click(commit);
    await waitFor(() => expect(sentBodies()).toContain(`COMMIT_REVIEW_EXPERIENCE:1:${EXPERIENCE}`));
  });

  it("shows a ticket as a system notice and polls until it settles", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fetchMock.mockImplementation(async (url: string) => {
      if (String(url).endsWith("/api/chat")) {
        return chatResponse({
          experience_id: EXPERIENCE,
          incarnation: "inc-1",
          command_ticket: { ticket_id: "inc-1.tok", kind: "REVIEW_EXPERIENCE", status: "pending" },
        });
      }
      const polls = fetchMock.mock.calls.filter(([u]) => String(u).includes("/api/chat/commands/")).length;
      return polls < 3 ? statusResponse("pending") : statusResponse("hold", "goal_already_exists");
    });
    renderWithQuery();
    await send(`REVIEW_EXPERIENCE:${EXPERIENCE}`);
    const notice = await screen.findByRole("status", { name: "システムの知らせ" });
    expect(notice).toHaveTextContent("見直しの依頼: 受け付けました（進行中）");
    // A system notice is not a chat bubble of the subject.
    expect(notice.className).toContain("system-notice");
    expect(notice.className).not.toContain("chat-bubble");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(FIRST_POLL_MS + 2 * FIRST_POLL_MS + 4 * FIRST_POLL_MS);
    });
    await waitFor(() => expect(notice).toHaveTextContent("見直しの依頼: 保留（goal_already_exists）"));
    const pollUrls = fetchMock.mock.calls.map(([u]) => String(u)).filter((u) => u.includes("/commands/"));
    expect(pollUrls[0]).toContain(`/api/chat/commands/${encodeURIComponent("inc-1.tok")}`);
    const settled = pollUrls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_LIMIT_MS);
    });
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes("/commands/")).length).toBe(settled);
  });

  it("stops polling after 60 seconds", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fetchMock.mockImplementation(async (url: string) =>
      String(url).endsWith("/api/chat")
        ? chatResponse({
            incarnation: "inc-1",
            command_ticket: { ticket_id: "inc-1.slow", kind: "COMMIT_REVIEW_EXPERIENCE", status: "pending" },
          })
        : statusResponse("pending"),
    );
    renderWithQuery();
    await send(`COMMIT_REVIEW_EXPERIENCE:1:${EXPERIENCE}`);
    const notice = await screen.findByRole("status", { name: "システムの知らせ" });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_LIMIT_MS + 5_000);
    });
    await waitFor(() => expect(notice).toHaveTextContent("（まだ結果がありません）"));
    const polls = fetchMock.mock.calls.filter(([u]) => String(u).includes("/commands/")).length;
    // 1 + 2 + 4 + 8 + 16 + 29 s: six polls within the 60 s limit.
    expect(polls).toBe(6);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_LIMIT_MS);
    });
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes("/commands/")).length).toBe(polls);
  });

  it("disables review actions on turns from before a server restart", async () => {
    let incarnation = "inc-1";
    fetchMock.mockImplementation(async () =>
      chatResponse({ experience_id: EXPERIENCE, incarnation }),
    );
    renderWithQuery();
    await send("before restart");
    expect(await screen.findByRole("button", { name: "見直しを頼む" })).toBeEnabled();
    incarnation = "inc-2";
    await send("after restart");
    await waitFor(() => expect(screen.getAllByRole("button", { name: "見直しを頼む" })).toHaveLength(2));
    const [old, fresh] = screen.getAllByRole("button", { name: "見直しを頼む" });
    expect(old).toBeDisabled();
    expect(fresh).toBeEnabled();
    expect(screen.getByText("サーバーの再起動前の会話です")).toBeInTheDocument();
  });
});

describe("ChatClient ticket edge cases", () => {
  it("treats a 404 ticket as final instead of polling for 60 seconds", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fetchMock.mockImplementation(async (url: string) =>
      String(url).endsWith("/api/chat")
        ? chatResponse({
            incarnation: "inc-1",
            command_ticket: { ticket_id: "inc-1.gone", kind: "REVIEW_EXPERIENCE", status: "pending" },
          })
        : { ok: false, status: 404, statusText: "Not Found", text: async () => "" },
    );
    renderWithQuery();
    await send(`REVIEW_EXPERIENCE:${EXPERIENCE}`);
    const notice = await screen.findByRole("status", { name: "システムの知らせ" });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_LIMIT_MS);
    });
    await waitFor(() => expect(notice).toHaveTextContent("見つかりません"));
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes("/commands/")).length).toBe(1);
  });

  it("does not poll a ticket that is already settled", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fetchMock.mockImplementation(async () =>
      chatResponse({
        incarnation: "inc-1",
        command_ticket: { ticket_id: "inc-1.drop", kind: "REVIEW_EXPERIENCE", status: "dropped" },
      }),
    );
    renderWithQuery();
    await send(`REVIEW_EXPERIENCE:${EXPERIENCE}`);
    const notice = await screen.findByRole("status", { name: "システムの知らせ" });
    expect(notice).toHaveTextContent("見直しの依頼: 取りやめました");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_LIMIT_MS);
    });
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes("/commands/")).length).toBe(0);
  });

  it("explains disabled actions when the driver becomes inactive", async () => {
    let incarnation: string | null = "inc-1";
    fetchMock.mockImplementation(async () => chatResponse({ experience_id: EXPERIENCE, incarnation }));
    renderWithQuery();
    await send("while active");
    expect(await screen.findByRole("button", { name: "見直しを頼む" })).toBeEnabled();
    incarnation = null;
    await send("after deactivation");
    await waitFor(() => expect(screen.getByRole("button", { name: "見直しを頼む" })).toBeDisabled());
    expect(screen.getByText("今は使えません")).toBeInTheDocument();
    expect(screen.queryByText("サーバーの再起動前の会話です")).not.toBeInTheDocument();
  });

  it("stops polling when the notice unmounts", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fetchMock.mockImplementation(async (url: string) =>
      String(url).endsWith("/api/chat")
        ? chatResponse({
            incarnation: "inc-1",
            command_ticket: { ticket_id: "inc-1.unmount", kind: "REVIEW_EXPERIENCE", status: "pending" },
          })
        : statusResponse("pending"),
    );
    const view = renderWithQuery();
    await send(`REVIEW_EXPERIENCE:${EXPERIENCE}`);
    await screen.findByRole("status", { name: "システムの知らせ" });
    view.unmount();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_LIMIT_MS);
    });
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes("/commands/")).length).toBe(0);
  });
});

describe("ChatClient sessions", () => {
  const SESSION = { session_id: "s-1", title: "Earlier chat", created_at: "t0", updated_at: "t1" };

  function json(body: unknown, status = 200) {
    return { ok: status < 400, status, statusText: "", json: async () => body, text: async () => JSON.stringify(body) };
  }

  it("opens a session for the first message and sends its id with the turn", async () => {
    const chatBodies: Array<Record<string, unknown>> = [];
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const path = String(url);
      if (path.endsWith("/api/chat/sessions") && init?.method === "POST") return json(SESSION, 201);
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: [] });
      if (path.endsWith("/api/chat")) {
        chatBodies.push(JSON.parse(init?.body as string));
        return chatResponse({ transcript_saved: true });
      }
      throw new Error(`unexpected ${path}`);
    });
    renderWithQuery();
    await send("hello");

    expect(await screen.findByText("Visible answer")).toBeInTheDocument();
    expect(chatBodies[0].chat_session_id).toBe("s-1");
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).toBe("s-1");
  });

  it("reopens the stored session and shows its saved turns", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "s-1");
    fetchMock.mockImplementation(async (url: string) => {
      const path = String(url);
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: [SESSION] });
      if (path.endsWith("/api/chat/sessions/s-1")) {
        return json({
          session: SESSION,
          turns: [
            { role: "user", content: "old question", episode_id: null, created_at: "t0" },
            { role: "assistant", content: "old answer", episode_id: "ep", created_at: "t0" },
          ],
        });
      }
      throw new Error(`unexpected ${path}`);
    });
    renderWithQuery();

    expect(await screen.findByText("old question")).toBeInTheDocument();
    expect(screen.getByText("old answer")).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Earlier chat" })).toHaveAttribute("aria-current", "true");
  });

  it("starts an empty chat with New chat and forgets a stored session that is gone", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "gone");
    fetchMock.mockImplementation(async (url: string) => {
      const path = String(url);
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: [] });
      if (path.endsWith("/api/chat/sessions/gone")) return json({ detail: "Chat session not found" }, 404);
      throw new Error(`unexpected ${path}`);
    });
    renderWithQuery();

    expect(await screen.findByText("この会話はもうありません")).toBeInTheDocument();
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "新しい会話" }));
    expect(screen.getByRole("log")).toBeEmptyDOMElement();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("does not let a late reopen replace a chat the user already started", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "s-1");
    let finishLoad: (value: unknown) => void = () => {};
    const chatBodies: Array<Record<string, unknown>> = [];
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const path = String(url);
      if (path.endsWith("/api/chat/sessions/s-1")) return new Promise((r) => { finishLoad = r; });
      if (path.endsWith("/api/chat/sessions") && init?.method === "POST") return json({ ...SESSION, session_id: "s-2" }, 201);
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: [] });
      if (path.endsWith("/api/chat")) {
        chatBodies.push(JSON.parse(init?.body as string));
        return chatResponse();
      }
      throw new Error(`unexpected ${path}`);
    });
    renderWithQuery();
    await send("new topic");
    expect(await screen.findByText("Visible answer")).toBeInTheDocument();

    await act(async () =>
      finishLoad(json({ session: SESSION, turns: [{ role: "user", content: "old question", episode_id: null, created_at: "t0" }] })),
    );
    expect(screen.queryByText("old question")).not.toBeInTheDocument();
    expect(screen.getByText("new topic")).toBeInTheDocument();
    expect(chatBodies[0].chat_session_id).toBe("s-2");
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).toBe("s-2");
  });

  it("leaves a session deleted elsewhere so the next send starts a new chat", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "s-1");
    fetchMock.mockImplementation(async (url: string) => {
      const path = String(url);
      if (path.endsWith("/api/chat/sessions/s-1")) return json({ session: SESSION, turns: [] });
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: [SESSION] });
      if (path.endsWith("/api/chat")) return json({ detail: "Chat session not found" }, 404);
      throw new Error(`unexpected ${path}`);
    });
    renderWithQuery();
    expect(await screen.findByRole("button", { name: "Earlier chat" })).toHaveAttribute("aria-current", "true");
    await send("hello");

    // Shown on the failed turn.
    expect((await screen.findAllByText(/この会話は別の所で削除されました/)).length).toBeGreaterThan(0);
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).toBeNull();
  });

  it("says when a turn was not saved to the history", async () => {
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const path = String(url);
      if (path.endsWith("/api/chat/sessions") && init?.method === "POST") return json(SESSION, 201);
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: [] });
      return chatResponse({ transcript_saved: false });
    });
    renderWithQuery();
    await send("hello");
    expect(await screen.findByText("会話の記録に残せませんでした")).toBeInTheDocument();
  });

  function serveList(sessions: unknown[]) {
    const deleted: string[] = [];
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const path = String(url);
      if (init?.method === "DELETE") { deleted.push(path.split("/").pop() as string); return { ok: true, status: 204 }; }
      if (path.endsWith("/api/chat/sessions")) return json({ sessions: sessions.filter((s) => !deleted.includes((s as typeof SESSION).session_id)) });
      if (path.endsWith("/api/chat/sessions/s-1")) return json({ session: SESSION, turns: [{ role: "user", content: "old question", episode_id: null, created_at: "t0" }] });
      throw new Error(`unexpected ${path}`);
    });
    return deleted;
  }

  it("folds the list into one line that names the open chat, and folds it again after a pick", async () => {
    serveList([SESSION, { ...SESSION, session_id: "s-2", title: "" }]);
    renderWithQuery();
    const summary = (await screen.findByText("一覧 2")).closest("summary") as HTMLElement;
    const list = summary.closest("details") as HTMLDetailsElement;
    expect(list.open).toBe(false);
    expect(summary).toHaveTextContent("新しい会話");
    await userEvent.click(summary);
    await waitFor(() => expect(list.open).toBe(true));
    expect(within(list).getByRole("button", { name: "無題の会話" })).toBeInTheDocument();
    await userEvent.click(within(list).getByRole("button", { name: "Earlier chat" }));
    expect(await screen.findByText("old question")).toBeInTheDocument();
    expect(list.open).toBe(false);
    expect(summary).toHaveTextContent("Earlier chat");
  });

  it("asks before deleting a chat, and deletes only when the Human agrees", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "s-1");
    const deleted = serveList([SESSION]);
    renderWithQuery();
    await screen.findByText("old question");
    await userEvent.click(await screen.findByText("一覧 1"));
    await userEvent.click(screen.getByRole("button", { name: "「Earlier chat」を削除" }));
    const ask = screen.getByRole("alertdialog", { name: "削除の確認" });
    expect(ask).toHaveTextContent("灯織の記憶は消えません");
    expect(within(ask).getByRole("button", { name: "やめる" })).toHaveFocus();
    await userEvent.click(within(ask).getByRole("button", { name: "やめる" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.getByRole("button", { name: "「Earlier chat」を削除" })).toHaveFocus();

    await userEvent.keyboard("{Enter}"); // the same button again, and Escape instead of "やめる"
    expect(screen.getByRole("alertdialog")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.getByRole("button", { name: "「Earlier chat」を削除" })).toHaveFocus();
    expect(deleted).toEqual([]);

    await userEvent.click(screen.getByRole("button", { name: "「Earlier chat」を削除" }));
    await userEvent.click(screen.getByRole("button", { name: "削除する" }));
    await waitFor(() => expect(screen.getByRole("log")).toBeEmptyDOMElement()); // the open chat was the deleted one
    expect(deleted).toEqual(["s-1"]);
    await waitFor(() => expect(screen.queryByText(/^一覧/)).toBeNull()); // no chat left: no list
    expect(screen.getByLabelText("灯織への文")).toHaveFocus();
  });

  it("tells apart a list that is loading, one that failed and one that is empty", async () => {
    let answer: (value: unknown) => void = () => {};
    fetchMock.mockReturnValue(new Promise((r) => { answer = r; }));
    renderWithQuery();
    expect(screen.getByRole("status", { name: "読み込み中" })).toBeInTheDocument();
    await act(async () => answer({ ok: false, status: 500, statusText: "Server Error", text: async () => "boom" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("会話の一覧を読み込めませんでした");
    fetchMock.mockResolvedValue(json({ sessions: [] }));
    await userEvent.click(screen.getByRole("button", { name: "読み直す" }));
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
    expect(screen.queryByRole("status", { name: "読み込み中" })).toBeNull();
    expect(screen.queryByText(/^一覧/)).toBeNull(); // empty: there is nothing to unfold
  });

  it("says that a chat is being opened", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "s-1");
    let finish: (value: unknown) => void = () => {};
    fetchMock.mockImplementation(async (url: string) =>
      String(url).endsWith("/s-1") ? new Promise((r) => { finish = r; }) : json({ sessions: [SESSION] }));
    renderWithQuery();
    expect(await screen.findByText("一覧 1")).toBeInTheDocument(); // the list is there; the chat is not yet
    expect(within(screen.getByRole("log")).getByRole("status", { name: "読み込み中" })).toBeInTheDocument();
    await act(async () => finish(json({ session: SESSION, turns: [] })));
    await waitFor(() => expect(screen.getByRole("log")).toBeEmptyDOMElement());
  });

  it("folds the list with Escape and gives the focus back", async () => {
    serveList([SESSION]);
    renderWithQuery();
    const summary = (await screen.findByText("一覧 1")).closest("summary") as HTMLElement;
    await userEvent.click(summary);
    await waitFor(() => expect(summary.closest("details")?.open).toBe(true));
    act(() => screen.getByRole("button", { name: "Earlier chat" }).focus());
    await userEvent.keyboard("{Escape}");
    expect(summary.closest("details")?.open).toBe(false);
    expect(summary).toHaveFocus();
  });

  it("tells the sending key only where there is a keyboard", async () => {
    fetchMock.mockResolvedValue(json({ sessions: [] }));
    for (const matches of [true, false]) {
      vi.stubGlobal("matchMedia", () => ({ matches }));
      const page = renderWithQuery();
      expect(screen.getByLabelText("灯織への文")).toHaveAttribute("placeholder", matches ? "Ctrl+Enterで送信" : "");
      page.unmount();
    }
    vi.unstubAllGlobals();
  });

  it("shows a reply as plain text: Markdown marks go away, markup stays the text it is", async () => {
    fetchMock.mockResolvedValue(chatResponse({ response: "**bold** <b>x</b> [a](https://example.com)" }));
    renderWithQuery();
    await send("hello");
    const reply = await screen.findByText("bold <b>x</b> [a](https://example.com)");
    expect(reply.children).toHaveLength(0);
  });

  it("changes only what the screen shows of a reply: the user's own words keep their marks, on the screen and in what is sent", async () => {
    const said = "*   **mine**";
    fetchMock.mockResolvedValue(chatResponse({ response: "*   **theirs**: 2**3" }));
    renderWithQuery();
    await send(said);
    expect(await screen.findByText("・theirs: 2**3")).toBeInTheDocument();
    expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === said)).toBeInTheDocument();
    expect(sentBodies()).toEqual([said]);
  });

  it("shows saved replies the same way", async () => {
    window.localStorage.setItem(SESSION_STORAGE_KEY, "s-1");
    fetchMock.mockImplementation(async (url: string) => String(url).endsWith("/api/chat/sessions")
      ? json({ sessions: [SESSION] })
      : json({ session: SESSION, turns: [
          { role: "user", content: "- **old**", episode_id: null, created_at: "t0" },
          { role: "assistant", content: "- **answer**", episode_id: "ep", created_at: "t0" }] }));
    renderWithQuery();
    expect(await screen.findByText("・answer")).toBeInTheDocument();
    expect(screen.getByText("- **old**")).toBeInTheDocument();
  });
});
