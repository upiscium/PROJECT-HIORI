// What a failure says on the screen: what failed and why, in Japanese. A cause this file does not know is left out, and the
// server's own text stays readable under it.
import { ApiError } from "@/lib/api";

export type Failure = { title: string; cause?: string; raw?: string };

const UNREACHABLE = "灯織につながりません。";
const BUSY = "灯織が応答できない状態です。";

/** The start of a server message, and what it means. */
const CAUSES: Array<[string, string]> = [
  ["Agent runtime is temporarily unavailable", BUSY],
  ["Agent runtime durability is temporarily unavailable", BUSY],
  ["Chat turns are temporarily unavailable", BUSY],
  ["Agent mutation durability is indeterminate", "保存できたか分かりません。"],
  ["Committed episodic Memory is", "記憶の保存場所を読めません。"],
  ["Committed Context unavailable", "会話の状態を読めません。"],
  ["That request_id has failed too many times", "同じ文の失敗が続いています。"],
  ["add this host name", "このアドレスは許可されていません（api.allowed_hosts）。"],
  ["same-origin requests only", "別のサイトからの要求は受け付けません。"],
  ["no such adapter", "この学習結果はありません。"],
  ["UNKNOWN_ADAPTER", "この学習結果はありません。"],
  ["WRONG_STATE", "学習結果の状態が変わっています。"],
  ["EVIDENCE_MISSING", "評価の記録がありません。"],
  ["EVIDENCE_CHANGED", "評価の記録が変わっています。"],
  ["EVIDENCE_BASE_MODEL_MISMATCH", "モデルの版が評価の時と違います。"],
  ["EVIDENCE_", "評価の記録を確かめられません。"],
  ["FILE_TYPE", "この種類のファイルは読めません。"],
  ["FILE_TOO_LARGE", "ファイルが大きすぎます。"],
  ["FILE_EMPTY", "ファイルが空です。"],
  ["FILE_NOT_TEXT", "文字のファイルではありません。"],
  ["FILE_ENCODING", "文字コードが分かりません。UTF-8で保存し直してください。"],
  ["FILE_PDF_NO_TEXT", "このPDFには読める文字がありません。"],
  ["FILE_PDF_LOCKED", "鍵の付いたPDFは読めません。"],
  ["FILE_PDF_BROKEN", "PDFが壊れていて読めません。"],
  ["FILE_PDF_HEAVY", "このPDFは重すぎて読めません。"],
  ["FILE_", "ファイルを受け取れません。"],
  ["Attachments are", "サーバーの read_file.enabled がオフです。"],
  ["REGISTRY_REFUSED", "学習結果の一覧が変更を受け付けません。"],
];
/** Of these the exact text still says more than the Japanese does (which check failed, which state it is in). */
const KEEP_RAW = /^(EVIDENCE_|REGISTRY_REFUSED|WRONG_STATE)/;

/** `title` says what failed. */
export function failure(title: string, error: unknown): Failure {
  if (error instanceof TypeError) return { title, cause: UNREACHABLE };
  if (!(error instanceof ApiError)) return { title, cause: error instanceof Error ? error.message : String(error) };
  const known = CAUSES.find(([start]) => error.detail.startsWith(start));
  if (known) return KEEP_RAW.test(error.detail) ? { title, cause: known[1], raw: error.message } : { title, cause: known[1] };
  if (error.status === 502 || error.status === 504) return { title, cause: UNREACHABLE };
  if (error.status === 422) return { title, cause: "サーバーがこの内容を受け付けません。", raw: error.message };
  return { title, raw: error.message };
}
