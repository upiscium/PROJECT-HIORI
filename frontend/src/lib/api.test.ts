import { describe, expect, it, vi, beforeEach } from "vitest";
import { api, ApiError, serverDetail } from "./api";

const fetchMock = vi.fn();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

function jsonResponse(body: unknown) {
  return Promise.resolve({ ok: true, json: () => Promise.resolve(body) });
}

describe("api client", () => {
  it("/chat sends requests to /api/chat", async () => {
    fetchMock.mockReturnValue(jsonResponse({ episode_id: "e", response: "ok", emotion: { valence: 0, arousal: 0, optimal_loss: 1 }, model: { model_id: "m", adapter_id: null } }));

    await api.chat({ message: "hello", attachments: [], debug: false });

    expect(fetchMock).toHaveBeenCalledWith("http://127.0.0.1:8000/api/chat", expect.objectContaining({ method: "POST" }));
  });

  it("/debug sends requests through the server-side admin proxy", async () => {
    fetchMock.mockReturnValue(jsonResponse({}));

    await api.debugChat({ message: "hello", attachments: [], debug: true });

    expect(fetchMock).toHaveBeenCalledWith("/admin-proxy/chat/debug", expect.objectContaining({ method: "POST" }));
    expect(fetchMock.mock.calls[0][1]?.headers).not.toHaveProperty("X-HIORI-Admin-Token");
  });

  it("adapter actions call backend lifecycle endpoints", async () => {
    fetchMock.mockReturnValue(jsonResponse({}));

    await api.evaluateAdapter("a");
    await api.trialAdapter("a");
    await api.adapterEvaluations("a");
    await api.acceptEvaluation("a", { record: "r.json", revision: "0".repeat(40) });
    await api.approveAdapter("a", { confirm: "a" });
    await api.activateAdapter("a", { confirm: "a" });
    await api.rollbackAdapter("a", { confirm: "a", reason: "why" });
    await api.rejectAdapter("a");

    expect(fetchMock.mock.calls.map((call) => call[0])).toEqual([
      "/admin-proxy/adapters/a/evaluate",
      "/admin-proxy/adapters/a/trial",
      "/admin-proxy/adapters/a/evaluations",
      "/admin-proxy/adapters/a/accept-evaluation",
      "/admin-proxy/adapters/a/approve",
      "/admin-proxy/adapters/a/activate",
      "/admin-proxy/adapters/a/rollback",
      "/admin-proxy/adapters/a/reject",
    ]);
    expect(JSON.parse(fetchMock.mock.calls[3][1].body)).toEqual({ record: "r.json", revision: "0".repeat(40) });
    expect(JSON.parse(fetchMock.mock.calls[4][1].body)).toEqual({ confirm: "a" });
  });

  it("sleep page action calls /api/sleep/run", async () => {
    fetchMock.mockReturnValue(jsonResponse({}));

    await api.sleepRun();

    expect(fetchMock).toHaveBeenCalledWith("/admin-proxy/sleep/run", expect.objectContaining({ method: "POST" }));
  });
});

describe("API error text", () => {
  it("keeps the server's own words, taken out of its JSON", async () => {
    const body = '{"status":"refused","reason":"api_host_not_accepted","hint":"add this host name to api.allowed_hosts"}';
    fetchMock.mockReturnValue(Promise.resolve({ ok: false, status: 403, statusText: "Forbidden", text: () => Promise.resolve(body) }));

    const error = await api.chatSessions().catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 403, detail: "add this host name to api.allowed_hosts", message: "403 Forbidden: add this host name to api.allowed_hosts" });
  });

  it("keeps the text as it came when there is nothing to take out", () => {
    expect(serverDetail('{"detail":"no such adapter"}')).toBe("no such adapter");
    for (const body of ["boom", "null", '{"hint":"h"}', '{"status":"refused","reason":"x"}', '{"detail":[{"msg":"m"}]}']) expect(serverDetail(body)).toBe(body);
  });
});
