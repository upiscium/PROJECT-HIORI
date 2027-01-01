// A file given with a message: what the screen checks before it is sent, and how it is sent and shown.
import type { Attachment, FileRead, FileTypes } from "@/lib/api";

/** What stands for a file in a message, here and in everything the server keeps (hiori/attached_file/quote.py). */
const MARK = "［ファイル 1つ］";

export const withMark = (message: string): string => `${MARK}\n${message}`;

/** Why this file cannot be sent, or null. What only its contents tell (an unknown encoding), the server says. */
export function fileProblem(file: File, { types }: FileTypes): string | null {
  const most = Object.entries(types).find(([type]) => file.name.toLowerCase().endsWith(type))?.[1];
  if (most === undefined) return `選べるのは ${Object.keys(types).join("、")} です`;
  if (file.size === 0) return "ファイルが空です";
  if (file.size > most) return `ファイルが大きすぎます（${Math.floor(most / 1_000_000)} MBまで）`;
  return null;
}

export function asAttachment(file: File): Promise<Attachment> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ type: "file", name: file.name, data: String(reader.result).split(",", 2)[1] ?? "" });
    reader.onerror = () => reject(new Error("ファイルを開けません。選び直してください。"));
    reader.readAsDataURL(file);
  });
}

/** Said under a reply that did not see the whole file. */
export function partRead(read: FileRead | null | undefined): string | null {
  if (!read) return null;
  if (read.shown === 0) return "ファイルを読めませんでした";
  if (read.unit === "pages") {
    const said = [
      read.cut ? `PDFの${read.total}ページのうち、${read.shown}ページ目の途中まで読みました` : null,
      read.no_text ? `${read.no_text}ページは文字がなく、読めていません` : null,
    ].filter(Boolean);
    return said.length ? said.join("。") : null;
  }
  if (!read.cut) return null;
  return `ファイルの${read.total.toLocaleString("ja-JP")}字のうち、最初の${read.shown.toLocaleString("ja-JP")}字を読みました`;
}
