import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AdaptersClient } from "./adapters-client";

const fetchMock = vi.fn();
const ID = "adapter-0123456789abcdef";
const REVISION = "a".repeat(40);

function adapter(status: string, extra: Record<string, unknown> = {}) {
  return {
    adapter_id: ID, base_model: "m", path: "p", status, dataset_path: "d", dataset_hash: "h", eval_score: null, eval_result_path: null,
    created_at: "t", updated_at: "t", notes: "", provenance_sha256: null, evaluation_sha256: null, approved_by: null, retired_reason: null, ...extra,
  };
}

function serve(status: string, records: unknown[] = []) {
  fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
    const path = String(url).replace("/admin-proxy", "");
    const body = (value: unknown) => ({ ok: true, status: 200, json: async () => value, text: async () => JSON.stringify(value) });
    if (path === "/adapters") return body({ adapters: [adapter(status)] });
    if (path === `/adapters/${ID}/evaluations`) return body({ adapter_id: ID, records, serving_revision: null });
    if (init?.method === "POST") return body(adapter("approved"));
    throw new Error(`unexpected ${path}`);
  });
}

function posts() {
  return fetchMock.mock.calls.filter(([, init]) => init?.method === "POST").map(([url, init]) => [String(url).replace("/admin-proxy/adapters/" + ID, ""), init.body ? JSON.parse(init.body) : {}]);
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={client}><AdaptersClient /></QueryClientProvider>);
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

const TYPED = /番号/;

/** Press a step's button and return the question it opens. */
async function ask(label: string) {
  fireEvent.click(await screen.findByRole("button", { name: label }));
  return within(screen.getByRole("group", { name: `${label}の確認` }));
}

describe("Adapters page", () => {
  it("accepts a PASS evaluation record by name with the typed revision, and offers no accept for a FAIL record", async () => {
    serve("candidate", [
      { record: `${ID}.eval-aaaaaaaaaaaaaaaa.json`, overall: "PASS", verdicts: { capability: "PASS" }, record_sha256: "x", base_model_revision: REVISION },
      { record: `${ID}.eval-bbbbbbbbbbbbbbbb.json`, overall: "FAIL", verdicts: { capability: "FAIL" }, record_sha256: "y", base_model_revision: REVISION },
    ]);
    renderPage();
    const accept = await screen.findAllByRole("button", { name: "記録を受け入れる" });
    expect(accept).toHaveLength(2);
    expect(accept[1]).toBeDisabled(); // a FAIL record cannot even be offered (the server refuses it as well)
    fireEvent.change(screen.getByLabelText(/^モデルの版/), { target: { value: REVISION } });
    fireEvent.click(accept[0]);
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0]).toEqual(["/accept-evaluation", { revision: REVISION, record: `${ID}.eval-aaaaaaaaaaaaaaaa.json` }]);
  });

  it("approves only after the adapter id is typed, and sends the typed text as the confirmation", async () => {
    serve("trial_active");
    renderPage();
    const box = await ask("承認");
    expect(posts()).toEqual([]); // the first press only asks
    const approve = box.getByRole("button", { name: "承認" });
    expect(approve).toBeDisabled();
    fireEvent.change(box.getByLabelText(TYPED), { target: { value: "other" } });
    expect(approve).toBeDisabled();
    fireEvent.change(box.getByLabelText(TYPED), { target: { value: ID } });
    expect(approve).toBeEnabled();
    fireEvent.click(approve);
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0]).toEqual(["/approve", { confirm: ID }]);
  });

  it("activates an approved adapter after confirmation, and rolls an active one back only with a reason", async () => {
    serve("approved");
    const first = renderPage();
    const activate = await ask("有効にする");
    expect(activate.getByRole("button", { name: "有効にする" })).toBeDisabled();
    fireEvent.change(activate.getByLabelText(TYPED), { target: { value: ID } });
    fireEvent.click(activate.getByRole("button", { name: "有効にする" }));
    await waitFor(() => expect(posts()).toEqual([["/activate", { confirm: ID }]]));
    first.unmount();

    fetchMock.mockReset();
    serve("active");
    renderPage();
    const box = await ask("取り下げる");
    fireEvent.change(box.getByLabelText(TYPED), { target: { value: ID } });
    const rollback = box.getByRole("button", { name: "取り下げる" });
    expect(rollback).toBeDisabled(); // no reason yet
    fireEvent.change(box.getByLabelText("取り下げる理由"), { target: { value: " too chatty " } });
    fireEvent.click(rollback);
    await waitFor(() => expect(posts()).toEqual([["/rollback", { confirm: ID, reason: "too chatty" }]]));
  });

  it("asks before rejecting, and rejects only when the Human agrees", async () => {
    serve("approved");
    renderPage();
    const first = await ask("却下");
    fireEvent.click(first.getByRole("button", { name: "やめる" }));
    expect(screen.queryByRole("group", { name: "却下の確認" })).toBeNull();
    expect(posts()).toEqual([]);
    const second = await ask("却下");
    expect(posts()).toEqual([]);
    fireEvent.click(second.getByRole("button", { name: "却下" }));
    await waitFor(() => expect(posts()).toEqual([["/reject", {}]]));
  });

  it("shows a refusal with the adapter it belongs to", async () => {
    serve("trial_active");
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const path = String(url).replace("/admin-proxy", "");
      if (path === "/adapters") return { ok: true, status: 200, json: async () => ({ adapters: [adapter("trial_active")] }), text: async () => "" };
      if (init?.method === "POST") return { ok: false, status: 400, statusText: "Bad Request", text: async () => JSON.stringify({ detail: "EVIDENCE_CHANGED" }) };
      throw new Error(`unexpected ${path}`);
    });
    renderPage();
    const box = await ask("承認");
    fireEvent.change(box.getByLabelText(TYPED), { target: { value: ID } });
    fireEvent.click(box.getByRole("button", { name: "承認" }));
    expect(await screen.findByText(`${ID} を承認できませんでした`)).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("評価の記録が変わっています。");
    expect(screen.getByRole("alert")).toHaveTextContent("EVIDENCE_CHANGED");
  });

  it("trims the typed revision, and a typed confirmation does not survive a move to the next stage", async () => {
    serve("trial_active");
    const first = renderPage();
    fireEvent.change(await screen.findByLabelText(/^モデルの版/), { target: { value: `  ${REVISION}  ` } });
    expect((screen.getByLabelText(/^モデルの版/) as HTMLInputElement).value).toBe(REVISION);
    const box = await ask("承認");
    fireEvent.change(box.getByLabelText(TYPED), { target: { value: ID } });
    fireEvent.click(box.getByRole("button", { name: "承認" }));
    await waitFor(() => expect(posts()).toEqual([["/approve", { revision: REVISION, confirm: ID }]]));
    first.unmount();
    fetchMock.mockReset();
    serve("approved");
    renderPage();
    expect((await ask("有効にする")).getByRole("button", { name: "有効にする" })).toBeDisabled(); // a fresh row starts with nothing typed
  });

  it("tells the Human that evaluating is done with the CLI and has no evaluate button", async () => {
    serve("candidate");
    renderPage();
    expect(await screen.findByText(/評価の記録はありません/)).toBeInTheDocument();
    expect(screen.getByText(/adapter_cli evaluate/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /evaluate|評価/i })).toBeNull();
  });

  it("does not call the list empty while it loads or after it failed", async () => {
    let answer: (value: unknown) => void = () => {};
    fetchMock.mockReturnValue(new Promise((r) => { answer = r; }));
    renderPage();
    expect(screen.getByRole("status", { name: "読み込み中" })).toBeInTheDocument();
    expect(screen.queryByText("学習結果はありません")).toBeNull();
    answer({ ok: false, status: 503, statusText: "x", text: async () => "down" });
    expect(await screen.findByText("学習結果を読み込めませんでした")).toBeInTheDocument();
    expect(screen.queryByText("学習結果はありません")).toBeNull();

    fetchMock.mockResolvedValue({ ok: true, status: 200, json: async () => ({ adapters: [] }) });
    fireEvent.click(screen.getByRole("button", { name: "読み直す" }));
    expect(await screen.findByText("学習結果はありません")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByLabelText(/^モデルの版/)).toBeNull(); // nothing to move, nothing to fill in
  });

  it("shows only the groups that hold something", async () => {
    serve("active");
    renderPage();
    expect(await screen.findByRole("region", { name: "使用中" })).toBeInTheDocument();
    expect(screen.getAllByRole("region")).toHaveLength(1);
  });

  it("closes a question with Escape and gives the focus back to the button that asked", async () => {
    serve("active");
    renderPage();
    const box = await ask("取り下げる");
    fireEvent.keyDown(box.getByLabelText(TYPED), { key: "Escape" });
    expect(screen.queryByRole("group", { name: "取り下げるの確認" })).toBeNull();
    expect(screen.getByRole("button", { name: "取り下げる" })).toHaveFocus();
    expect(posts()).toEqual([]);
  });
});
