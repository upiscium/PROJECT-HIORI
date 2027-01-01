import { describe, expect, it } from "vitest";
import { PIECE, japaneseVoice, pieces } from "./read-aloud";

const voice = (lang: string, localService: boolean, extra = {}) => ({ name: lang, lang, localService, default: false, voiceURI: lang, ...extra }) as SpeechSynthesisVoice;

describe("japaneseVoice", () => {
  it("takes only a Japanese voice of the device", () => {
    expect(japaneseVoice([])).toBeNull();
    expect(japaneseVoice([voice("en-US", true), voice("ja-JP", false), voice("jav-ID", true)])).toBeNull();
    for (const lang of ["ja", "ja-JP", "ja_JP", "JA-jp"]) expect(japaneseVoice([voice("ja-JP", false), voice(lang, true)])?.lang).toBe(lang);
  });
  it("prefers the one the device has as its default", () => {
    expect(japaneseVoice([voice("ja-JP", true), voice("ja-JP", true, { default: true, name: "mine" })])?.name).toBe("mine");
  });
});

describe("pieces", () => {
  it("cuts at sentences and lines, and leaves out what has no words", () => {
    expect(pieces("はい。「いいね！」と言った\n\n・次は？\n---\n…")).toEqual(["はい。", "「いいね！」", "と言った", "・次は？"]);
  });
  it("loses nothing of a long sentence and keeps every piece short", () => {
    for (const long of ["あ".repeat(1000), "とても長い文、".repeat(100), "𠮷".repeat(400), "word ".repeat(100).trim()]) {
      const cut = pieces(long);
      expect(cut.join("").replace(/ /g, "")).toBe(long.replace(/ /g, ""));
      for (const piece of cut) expect([...piece].length).toBeLessThanOrEqual(PIECE);
    }
  });
  it("keeps decimal points and English sentences readable", () => {
    expect(pieces("値は3.14です。")).toEqual(["値は3.14です。"]);
  });
});
