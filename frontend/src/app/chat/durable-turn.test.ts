import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POLL, TurnEnded, asChatResponse, newRequestId, readPending, sendTurn, waitForTurn, writePending } from "./durable-turn";

const fetchMock = vi.fn();

function turn(state: string, extra: Record<string, unknown> = {}) {
  return {
    request_id: "r1", attempt: 1, state, reason: state === "COMPLETED" ? "COMPLETED" : state === "FAILED" ? "INTERRUPTED" : "ACCEPTED", cancel_requested: false,
    created_at: "t", updated_at: "t", result: null, result_unavailable: false, command_ticket: null, incarnation: null, ...extra,
  };
}

const RESULT = { episode_id: "episode-1", response: "こんにちは", valence: 0.25, arousal: 0.5, experience_id: "experience-1", model_id: "gemma", adapter_id: null };

function respond(...bodies: Array<unknown | Error | { status: number }>) {
  fetchMock.mockReset();
  for (const body of bodies) {
    if (body instanceof Error) fetchMock.mockRejectedValueOnce(body);
    else if (body && typeof body === "object" && "status" in body && Object.keys(body).length === 1) {
      fetchMock.mockResolvedValueOnce({ ok: false, status: (body as { status: number }).status, statusText: "x", text: async () => JSON.stringify({ detail: "Chat turn not found" }) });
    } else fetchMock.mockResolvedValueOnce({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
  }
}

beforeEach(() => {
  vi.stubGlobal("fetch", fetchMock);
  POLL.every = 0;
  POLL.first = 0;
  POLL.cap = 0;
  POLL.giveUpAfterErrors = 3;
  window.localStorage.clear();
});

describe("durable turns", () => {
  it("submits with the client's own id, polls until the turn completes, and returns the screen's reply shape", async () => {
    respond(turn("QUEUED"), turn("RUNNING"), turn("COMPLETED", { result: RESULT, command_ticket: { ticket_id: "t", kind: "REVIEW_EXPERIENCE", status: "pending" }, incarnation: "inc-1" }));
    const reply = await sendTurn({ message: "hi", attachments: [], chat_session_id: "s1" }, "r1");
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url).replace(/^https?:\/\/[^/]+/, "")).toBe("/api/chat/turns");
    expect(JSON.parse(init.body)).toEqual({ message: "hi", attachments: [], chat_session_id: "s1", request_id: "r1" });
    expect(fetchMock.mock.calls.slice(1).map((c) => String(c[0]).replace(/^https?:\/\/[^/]+/, ""))).toEqual(["/api/chat/turns/r1", "/api/chat/turns/r1"]);
    expect(reply).toMatchObject({ episode_id: "episode-1", response: "こんにちは", emotion: { valence: 0.25, arousal: 0.5 }, model: { model_id: "gemma", adapter_id: null }, experience_id: "experience-1", incarnation: "inc-1" });
    expect(reply.command_ticket).toMatchObject({ ticket_id: "t" });
  });

  it("an already settled first answer needs no polling (a resend of a finished message)", async () => {
    respond(turn("COMPLETED", { result: RESULT }));
    await sendTurn({ message: "hi" }, "r1");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("a failed or cancelled turn ends with a message that says what to do", async () => {
    respond(turn("RUNNING"), turn("FAILED"));
    await expect(sendTurn({ message: "hi" }, "r1")).rejects.toMatchObject({ state: "FAILED", message: expect.stringContaining("Send the message again") });
    respond(turn("QUEUED"), turn("CANCELLED"));
    await expect(sendTurn({ message: "hi" }, "r1")).rejects.toBeInstanceOf(TurnEnded);
  });

  it("a dropped connection while waiting is retried, because the server still has the turn", async () => {
    respond(turn("QUEUED"), new TypeError("network"), new TypeError("network"), turn("COMPLETED", { result: RESULT }));
    const reply = await sendTurn({ message: "hi" }, "r1");
    expect(reply.response).toBe("こんにちは");
  });

  it("gives up after repeated failures, and a turn the server does not know ends the wait", async () => {
    respond(new TypeError("network"), new TypeError("network"), new TypeError("network"));
    await expect(waitForTurn("r1")).rejects.toBeInstanceOf(TypeError);
    respond({ status: 404 });
    expect(await waitForTurn("r1")).toBeNull();
  });

  it("a completed turn whose reply cannot be read back says so", () => {
    expect(() => asChatResponse(turn("COMPLETED", { result_unavailable: true }) as never)).toThrow(/could not be read back/);
  });

  it("request ids are fresh, and the pending record survives a reload but is cleared on request", () => {
    expect(newRequestId()).not.toBe(newRequestId());
    writePending({ request_id: "r1", message: "m", session_id: null });
    expect(readPending()).toEqual({ request_id: "r1", message: "m", session_id: null });
    window.localStorage.setItem("hiori.chat.pending", "not json");
    expect(readPending()).toBeNull();
    writePending(null);
    expect(readPending()).toBeNull();
  });
});

describe("how long the waits are", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    Object.assign(POLL, { every: 500, first: 1_000, cap: 3_000, giveUpAfterErrors: 8 });
    fetchMock.mockReset();
  });
  afterEach(() => vi.useRealTimers());

  const answer = (body: unknown) => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });

  it("shows a reply within half a second of the server keeping it, however long it took", async () => {
    const start = Date.now();
    fetchMock.mockImplementation(async () => answer(Date.now() - start >= 6_100 ? turn("COMPLETED", { result: RESULT }) : turn("PREPARED")));
    const shown = waitForTurn("r1").then(() => Date.now() - start);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(await shown).toBe(6_500);
  });

  it("waits longer between failed requests, so a server that is away for 15 seconds is not given up", async () => {
    const start = Date.now();
    fetchMock.mockImplementation(async () => {
      if (Date.now() - start < 15_000) throw new TypeError("network");
      return answer(turn("COMPLETED", { result: RESULT }));
    });
    const state = waitForTurn("r1").then((found) => found?.state);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await state).toBe("COMPLETED");
    expect(fetchMock).toHaveBeenCalledTimes(7); // at 0, 1, 3, 6, 9, 12 and 15 seconds
  });

  it("goes back to half a second once the server answers again", async () => {
    const asked: number[] = [];
    const start = Date.now();
    fetchMock.mockImplementation(async () => {
      asked.push(Date.now() - start);
      if (asked.length <= 2) throw new TypeError("network");
      return answer(asked.length < 5 ? turn("RUNNING") : turn("COMPLETED", { result: RESULT }));
    });
    const done = waitForTurn("r1");
    await vi.advanceTimersByTimeAsync(10_000);
    await done;
    expect(asked).toEqual([0, 1_000, 3_000, 3_500, 4_000]);
  });
});
