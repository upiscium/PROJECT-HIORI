/** A reply as the screen shows it: still plain text, without the Markdown marks that only get in the way.
 *  A pair of `**` goes away and a leading "* " or "- " becomes "・".  Code, sums such as 2**3 and marks without a partner
 *  stay as they are.  The stored conversation, the model's history and Discord keep the reply as it was written. */
export function plainReply(text: string): string {
  if (text.includes(HELD)) return text;
  let fence = "";
  return text.split("\n").map((line) => {
    const mark = /^\s*(`{3,}|~{3,})(.*)$/.exec(line);
    if (fence) {
      if (mark && mark[1].startsWith(fence) && !mark[2].trim()) fence = "";
      return line;
    }
    if (mark && !mark[2].includes("`")) {
      fence = mark[1];
      return line;
    }
    return plainLine(line);
  }).join("\n");
}

const HELD = ""; // stands for a piece of inline code while the rest of the line is changed
const CODE = /(?<!`)(`+)(?!`)(.*?[^`])\1(?!`)/g;
const RULE = /^\s*(?:(?:\*\s*){3,}|(?:-\s*){3,})$/;
// Opens before a word, closes after one; between two of A-Z, 0-9 and brackets it is a power (2**3), not a mark.
const BOLD = /(?<![*\\])\*\*(?![\s*])(?<![\w)\]]\*\*(?=[\w(]))(.+?)(?<![\s*\\([{（「『,=])\*\*(?!\*)(?<![\w)\]]\*\*(?=[\w(]))/g;

function plainLine(line: string): string {
  if (RULE.test(line)) return line;
  const code: string[] = [];
  const held = line.replace(CODE, (piece) => (code.push(piece), HELD));
  let next = 0;
  return held
    .replace(/^(\s*)[*-]\s+(?=\S)/, "$1・")
    .replace(BOLD, "$1")
    .replaceAll(HELD, () => code[next++]);
}
