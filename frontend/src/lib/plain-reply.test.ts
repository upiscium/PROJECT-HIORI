import { describe, expect, it } from "vitest";
import { plainReply } from "./plain-reply";

describe("plainReply", () => {
  it.each([
    ["*   **活動内容**: 山に登る", "・活動内容: 山に登る"],
    ["- 靴下\n- ライト", "・靴下\n・ライト"],
    ["1. **朝**: 早い\n    *   **昼**: 寝る", "1. 朝: 早い\n    ・昼: 寝る"],
    ["これは**とても重要**です。", "これはとても重要です。"],
    ["**「道具店」**と**駅前**です", "「道具店」と駅前です"],
    ["**`npm test`** を打つ", "`npm test` を打つ"],
    ["**a** and **b**", "a and b"],
    ["**値は2**3です**", "値は2**3です"],
  ])("takes the marks away: %j", (from, to) => expect(plainReply(from)).toBe(to));

  it.each([
    "2**3 は 8、4**5 は 1024",
    "x**2 + y**2 = (a+b)**2 - (c)**(d)",
    "2 ** 3 ** 4",
    "f(**kwargs) と g(**options)",
    "`a**b` と `**c**`",
    "``- `x` **y**``",
    "ここに**だけある",
    "終わりだけ**ある",
    "**一行目\n二行目**",
    "****",
    "-5 度、*印、- ",
    "* * *\n---\n- - -",
    "a - b * c",
    "```python\n- x = 2**3\n**太字**\n```",
    "~~~\n* a\n```\n**b**\n~~~",
    "```\n閉じていない\n- **a**",
    "<b>タグ</b> と [名前](https://example.com/)",
    "",
  ])("leaves it as it is: %j", (text) => expect(plainReply(text)).toBe(text));

  it("goes on after the end of a code block", () => {
    expect(plainReply("- 前\n```\n- 中\n```\n- **後**")).toBe("・前\n```\n- 中\n```\n・後");
  });

  it("keeps every other character, spaces and line ends included", () => {
    expect(plainReply("  一\n\n\t二  \r\n* 三\r\n")).toBe("  一\n\n\t二  \r\n・三\r\n");
  });

  it("does not hang on a long run of marks", () => {
    const started = performance.now();
    plainReply("**a ".repeat(3000)); plainReply("*".repeat(20000)); plainReply("`".repeat(20000)); plainReply("- ".repeat(10000));
    expect(performance.now() - started).toBeLessThan(2000);
  });
});
