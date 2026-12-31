export function formatNumber(value: number | null | undefined, digits = 3): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "無効";
}

const RECORD_TYPES: Record<string, string> = {
  episodic_log: "会話",
  thought_log: "考え",
  extracted_fact: "事実",
  semantic_memory: "意味",
  evaluation_log: "評価",
};

/** The Japanese name of a stored record's type; a type this screen does not know is shown as it is. */
export function recordType(type: string): string {
  return RECORD_TYPES[type] ?? type;
}

export const ADAPTER_STATUS: Record<string, string> = {
  active: "使用中",
  trial_active: "試用中",
  approved: "承認済み",
  candidate: "候補",
  rejected: "却下",
  archived: "保管",
};

/** What a failed request says: a dropped connection gets plain words, an answer from the server its own text. */
export function errorText(error: unknown): string {
  if (error instanceof TypeError) return "接続が切れました。";
  return error instanceof Error ? error.message : String(error);
}
