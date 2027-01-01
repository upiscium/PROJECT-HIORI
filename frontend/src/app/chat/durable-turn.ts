// R23 (#555): a chat turn the server keeps under the client's own request id.  Sending, waiting and reconnecting are
// separate: the page can be closed or reloaded while the reply is made, and the same id fetches it afterwards.
import { ApiError, api, type ChatRequest, type ChatResponse, type ChatTurnResponse } from "@/lib/api";

// Opt-in at build time (with the server's chat_turns.enabled): off, the page keeps using the synchronous POST /api/chat.
export const durableTurns = (): boolean => process.env.NEXT_PUBLIC_CHAT_TURNS === "1";

export const PENDING_STORAGE_KEY = "hiori.chat.pending";
export type PendingTurn = { request_id: string; message: string; session_id: string | null; file?: boolean };

// Mutable on purpose: tests shorten the waits.  `every` is the wait while the server answers: a reply shows at most that long
// after it is kept.  `first` doubling up to `cap` is the wait after a failed request, so a server that restarts is not given up early.
export const POLL = { every: 500, first: 1_000, cap: 3_000, giveUpAfterErrors: 8 };

const FINAL_STATES = new Set(["COMPLETED", "FAILED", "CANCELLED"]);

export class TurnEnded extends Error {
  constructor(
    readonly state: "FAILED" | "CANCELLED",
    readonly reason: string,
  ) {
    super(state === "CANCELLED" ? "取り消しました" : `返事を作れませんでした（${reason}）`);
  }
}

/** The server does not know the turn any more, or kept the reply but cannot read it back: the wait is over for good. */
export class TurnLost extends Error {
  constructor(
    message: string,
    readonly reason?: string,
  ) {
    super(message);
  }
}

export function newRequestId(): string {
  const crypto = globalThis.crypto;
  if (crypto?.randomUUID) return crypto.randomUUID();
  return `req-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function readPending(): PendingTurn | null {
  try {
    const raw = window.localStorage.getItem(PENDING_STORAGE_KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as Partial<PendingTurn>;
    return typeof value.request_id === "string" && typeof value.message === "string"
      ? { request_id: value.request_id, message: value.message, session_id: typeof value.session_id === "string" ? value.session_id : null, ...(value.file === true ? { file: true } : {}) }
      : null;
  } catch {
    return null;
  }
}

export function writePending(pending: PendingTurn | null) {
  try {
    if (pending) window.localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify(pending));
    else window.localStorage.removeItem(PENDING_STORAGE_KEY);
  } catch {
    // Storage may be unavailable (private window); the screen still works, without resuming after a reload.
  }
}

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true });
  });

/** Poll one turn until it is final.  A dropped connection is retried (that is the point of keeping the turn on the server);
 * a turn the server does not know (404) ends the wait with ``null``. */
export async function waitForTurn(requestId: string, signal?: AbortSignal): Promise<ChatTurnResponse | null> {
  let delay = POLL.every;
  let errors = 0;
  for (;;) {
    if (signal?.aborted) throw new DOMException("aborted", "AbortError");
    try {
      const turn = await api.chatTurn(requestId);
      errors = 0;
      delay = POLL.every;
      if (FINAL_STATES.has(turn.state)) return turn;
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null;
      if (++errors >= POLL.giveUpAfterErrors) throw error;
      delay = Math.min(POLL.first * 2 ** (errors - 1), POLL.cap);
    }
    await sleep(delay, signal);
  }
}

/** What a COMPLETED turn looks like to the rest of the screen (the same shape the synchronous reply has). */
export function asChatResponse(turn: ChatTurnResponse): ChatResponse {
  const result = turn.result;
  if (!result) throw new TurnLost("返事を読み出せませんでした");
  return {
    episode_id: result.episode_id,
    response: result.response,
    emotion: { valence: result.valence, arousal: result.arousal, optimal_loss: 0 },
    model: { model_id: result.model_id ?? "unknown", adapter_id: result.adapter_id },
    experience_id: result.experience_id,
    command_ticket: turn.command_ticket,
    incarnation: turn.incarnation,
    file_read: turn.file_read,
  };
}

/** Send a message as a durable turn and wait for its reply. */
export async function sendTurn(body: ChatRequest, requestId: string, signal?: AbortSignal): Promise<ChatResponse> {
  const first = await api.submitChatTurn({ ...body, request_id: requestId });
  const turn = FINAL_STATES.has(first.state) ? first : await waitForTurn(requestId, signal);
  if (turn === null) throw new TurnLost("文がサーバーに残っていません");
  if (turn.state !== "COMPLETED") throw new TurnEnded(turn.state as "FAILED" | "CANCELLED", turn.reason);
  return asChatResponse(turn);
}
