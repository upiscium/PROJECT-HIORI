import { describe, expect, it } from "vitest";
import { ApiError } from "./api";
import { failure } from "./failure";

const api = (status: number, detail: string) => new ApiError(status, `${status} x: ${detail}`, detail);

describe("what a failure says", () => {
  it("a connection that is not there", () => {
    expect(failure("T", new TypeError("Failed to fetch"))).toEqual({ title: "T", cause: "灯織につながりません。" });
    expect(failure("T", api(502, "<html>"))).toEqual({ title: "T", cause: "灯織につながりません。" });
  });

  it("a known cause is told in Japanese alone, or with the server's text where that says more", () => {
    expect(failure("T", api(503, "Agent runtime is temporarily unavailable"))).toEqual({ title: "T", cause: "灯織が応答できない状態です。" });
    expect(failure("T", api(500, "Agent mutation durability is indeterminate"))).toEqual({ title: "T", cause: "保存できたか分かりません。" });
    expect(failure("T", api(403, "add this host name to api.allowed_hosts")).cause).toContain("api.allowed_hosts");
    expect(failure("T", api(400, "EVIDENCE_CHANGED: digest"))).toEqual({ title: "T", cause: "評価の記録が変わっています。", raw: "400 x: EVIDENCE_CHANGED: digest" });
    expect(failure("T", api(400, "EVIDENCE_SOMETHING_NEW"))).toMatchObject({ cause: "評価の記録を確かめられません。", raw: "400 x: EVIDENCE_SOMETHING_NEW" });
  });

  it("an unknown cause is not guessed at: the server's text stays readable", () => {
    expect(failure("T", api(500, "boom"))).toEqual({ title: "T", raw: "500 x: boom" });
  });
});
