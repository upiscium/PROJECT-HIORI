"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  type ChatLogTurn,
  type ChatResponse,
  type ChatSession,
  type CommandKind,
  type Voice,
  type CommandStatus,
} from "@/lib/api";
import {
  TurnEnded,
  TurnLost,
  asChatResponse,
  durableTurns,
  newRequestId,
  readPending,
  sendTurn,
  waitForTurn,
  writePending,
  type PendingTurn,
} from "./durable-turn";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Textarea } from "@/components/ui/input";
import { Alert, Wait } from "@/components/ui/notice";
import { plainReply } from "@/lib/plain-reply";
import { useChosenVoice, useReadAloud, voiceLabel, type ReadAloud } from "@/lib/read-aloud";
import { PageTop } from "@/components/page-top";
import { failure, type Failure } from "@/lib/failure";
import { formatNumber } from "@/lib/format";
import { asAttachment, fileProblem, partRead, withMark } from "@/lib/given-file";

type Sent = { message: string; file: File | null };

type ChatTurn =
  | { role: "user" | "assistant"; content: string; result?: ChatResponse; turnId?: number; failed?: Failure; cancelled?: boolean }
  | { role: "system"; ticketId: string; kind: CommandKind; status: string };

// #370 D1 2-4: poll from 1 s, doubling, for at most 60 s in total.
export const FIRST_POLL_MS = 1_000;
export const POLL_LIMIT_MS = 60_000;

const KIND_LABEL: Record<CommandKind, string> = {
  REVIEW_EXPERIENCE: "見直しの依頼",
  COMMIT_REVIEW_EXPERIENCE: "見直す約束",
};

// Settled statuses end polling; "pending" keeps it going.
const FINAL = new Set(["adopted", "accepted", "hold", "unavailable", "dropped", "unknown_after_restart", "not_found"]);

const STATUS_LABEL: Record<string, string> = {
  not_found: "見つかりません（結果はもう残っていません）",
  pending: "受け付けました（進行中）",
  adopted: "目標にしました",
  accepted: "約束として記録しました",
  hold: "保留",
  unavailable: "今は使えません",
  dropped: "取りやめました",
  unknown_after_restart: "不明（サーバーが再起動しました）",
};

const TURN_REASON: Record<string, string> = {
  INTERRUPTED: "途中で止まりました。",
  HANDLER_FAILED: "作っている途中で失敗しました。",
  ADMISSION_REFUSED: "灯織が応答できない状態です。",
  REQUEST_REJECTED: "この文は受け付けられません。",
};

function replyFailure(title: string, reason: string): Failure {
  return TURN_REASON[reason] ? { title, cause: TURN_REASON[reason] } : { title, raw: reason };
}

function sendFailure(error: Error): Failure {
  if (error instanceof TurnEnded) return replyFailure("返事を作れませんでした", error.reason);
  if (error instanceof TurnLost) return { title: error.message, cause: error.reason };
  return failure("文を送れませんでした", error);
}

// Per-viewer convenience: which session to reopen. Not authoritative state.
export const SESSION_STORAGE_KEY = "hiori.chat.session";

function storedSession(): string | null {
  try {
    return window.localStorage.getItem(SESSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

function storeSession(sessionId: string | null) {
  try {
    if (sessionId) window.localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    else window.localStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // Storage may be unavailable (private window); the screen still works.
  }
}

function turnsFromLog(turns: ChatLogTurn[]): ChatTurn[] {
  // Restored turns carry no response metadata, so they offer no review actions.
  return turns.map((turn) => ({ role: turn.role, content: turn.content }));
}

export function reviewCommand(kind: CommandKind, experienceId: string): string {
  // The screen builds the exact command text the owners check (DRV-3).
  return kind === "REVIEW_EXPERIENCE"
    ? `REVIEW_EXPERIENCE:${experienceId}`
    : `COMMIT_REVIEW_EXPERIENCE:1:${experienceId}`;
}

export function ChatClient() {
  const [message, setMessage] = useState("");
  const [history, setHistory] = useState<ChatTurn[]>([]);
  // The composer text that was just sent, so a failed send can put it back.
  const sentDraft = useRef<string | null>(null);
  // One file for the next message, and why the last one picked was not taken.
  const [file, setFile] = useState<File | null>(null);
  const [fileNote, setFileNote] = useState<string | null>(null);
  const pickerRef = useRef<HTMLInputElement | null>(null);
  const nextTurnId = useRef(0);
  const [sessionId, setSessionId] = useState<string | null>(null);
  // The mutation reads the session through a ref so review buttons on an
  // already-rendered turn still post to the current session.
  const sessionRef = useRef<string | null>(null);
  const [loadError, setLoadError] = useState<(Failure & { reload?: boolean }) | null>(null);
  const [keyHint, setKeyHint] = useState("");
  const [opening, setOpening] = useState(false);
  // The folded list of chats, and the chat whose deletion is being asked about.
  const [listOpen, setListOpen] = useState(false);
  const [deleting, setDeleting] = useState<ChatSession | null>(null);
  const listRef = useRef<HTMLElement | null>(null);
  const deleteRef = useRef<HTMLElement | null>(null); // the button that asked: the focus goes back to it
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  // Bumped when a message is sent or answered: the page then moves to the newest turn.
  const [moved, setMoved] = useState(0);
  const endRef = useRef<HTMLDivElement | null>(null);
  // R23 (#555): the id of the turn being waited for (to cancel it), and a turn picked up again after a reload.
  const requestRef = useRef<string | null>(null);
  const [activeRequest, setActiveRequest] = useState<string | null>(null);
  // After a dropped connection the turn may still be running on the server: sending the same message again reuses its id, so
  // it is never run twice (the server returns the turn it already has).
  const lostRef = useRef<{ message: string; data?: string; sessionId: string | null; requestId: string } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const [resuming, setResuming] = useState<PendingTurn | null>(null);
  const queryClient = useQueryClient();
  // Off, or an older server: only the device's voice, and nothing to choose.
  const tsumgi = useQuery({ queryKey: ["voices"], queryFn: api.voices, retry: false, staleTime: 60_000 });
  const [chosen, choose] = useChosenVoice();
  const aloud = useReadAloud(tsumgi.data?.enabled ? chosen : null);
  const sessions = useQuery({ queryKey: ["chat-sessions"], queryFn: api.chatSessions });
  // No types: the server does not take files (or is older than they are), and the screen does not offer it.
  const fileTypes = useQuery({ queryKey: ["file-types"], queryFn: api.fileTypes, retry: false, staleTime: Infinity });
  const takes = fileTypes.data?.types?.length ? fileTypes.data : null;

  const selectSession = (id: string | null) => {
    sessionRef.current = id;
    setSessionId(id);
    storeSession(id);
  };

  // Bumped by every load and every send: a load whose token is no longer
  // current (a later click, or a message sent meanwhile) is dropped.
  const loadToken = useRef(0);

  const openSession = async (id: string): Promise<boolean> => {
    const token = ++loadToken.current;
    setLoadError(null);
    setOpening(true);
    try {
      const detail = await api.chatSession(id);
      if (token !== loadToken.current) return false;
      selectSession(id);
      setHistory(turnsFromLog(detail.turns));
      return true;
    } catch (error) {
      if (token !== loadToken.current) return false;
      if (error instanceof ApiError && error.status === 404) {
        if (storedSession() === id) storeSession(null);
        setLoadError({ title: "この会話はもうありません" });
      } else {
        setLoadError(failure("会話を開けませんでした", error));
      }
      return false;
    } finally {
      if (token === loadToken.current) setOpening(false);
    }
  };

  useEffect(() => {
    // Only a device with a keyboard is told the key.
    if (window.matchMedia?.("(hover: hover) and (pointer: fine)").matches) setKeyHint("Ctrl+Enterで送信");
  }, []);

  useEffect(() => {
    const id = storedSession();
    if (id) void openSession(id);
    // Only on first render: reopen the last session this viewer used.
  }, []);

  const startNewChat = () => {
    loadToken.current += 1;
    selectSession(null);
    setHistory([]);
    setLoadError(null);
    setOpening(false);
    setListOpen(false);
    setDeleting(null);
  };

  const closeQuestion = () => {
    setDeleting(null);
    deleteRef.current?.focus();
  };

  const deleteSession = async (session: ChatSession) => {
    setDeleting(null);
    listRef.current?.focus();
    try {
      await api.deleteChatSession(session.session_id);
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) {
        setLoadError(failure("会話を削除できませんでした", error));
        return;
      }
    }
    if (sessionRef.current === session.session_id) startNewChat();
    await queryClient.invalidateQueries({ queryKey: ["chat-sessions"] });
    // The last chat takes the list with it: the focus must not be lost.
    if (queryClient.getQueryData<{ sessions?: ChatSession[] }>(["chat-sessions"])?.sessions?.length === 0) composerRef.current?.focus();
  };

  // R23 (#555): a message sent before a reload or a lost connection: the server still has the turn, fetch its reply.
  useEffect(() => {
    if (!durableTurns()) return;
    const pending = readPending();
    if (!pending) return;
    let cancelled = false;
    const abort = new AbortController();
    setResuming(pending);
    requestRef.current = pending.request_id;
    setActiveRequest(pending.request_id);
    void (async () => {
      try {
        const turn = await waitForTurn(pending.request_id, abort.signal);
        if (cancelled) return;
        if (turn && turn.state === "COMPLETED") {
          const reply = turn.result ? asChatResponse(turn) : null;
          // The transcript was written when the turn completed: reload it, unless the Human has moved to another chat.
          const here = sessionRef.current === null || sessionRef.current === pending.session_id;
          const reloaded = pending.session_id && here ? await openSession(pending.session_id) : false;
          if (cancelled) return;
          if (!reloaded && here && reply) {
            setHistory((current) => [...current, { role: "user", content: pending.file ? withMark(pending.message) : pending.message }, { role: "assistant", content: reply.response, result: reply }]);
          } else if (!reply && here) {
            setLoadError({ title: "前の文の返事を読み出せませんでした" });
          }
          writePending(null);
          void queryClient.invalidateQueries({ queryKey: ["chat-sessions"] });
        } else {
          writePending(null);
          setLoadError(turn === null ? { title: "前の文がサーバーに残っていません" } : turn.state === "CANCELLED" ? { title: "前の文は取り消されました" } : replyFailure("前の文の返事を作れませんでした", turn.reason));
          setMessage((draft) => draft || pending.message);
          if (pending.file) setFileNote("ファイルを選び直してください");
        }
      } catch (error) {
        if (!cancelled) setLoadError({ ...failure("前の文の返事を受け取れませんでした", error), reload: true });
      } finally {
        if (!cancelled) {
          requestRef.current = null;
          setActiveRequest(null);
          setResuming(null);
        }
      }
    })();
    return () => {
      cancelled = true;
      abort.abort();
    };
    // Only on first render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Leaving the page stops the waiting loop (the server keeps the turn; a reload picks it up again).
  useEffect(() => () => abortRef.current?.abort(), []);

  const cancelTurn = () => {
    // A cancel that comes too late (the reply is already kept) is refused by the server: the reply then simply arrives.
    if (activeRequest) void api.cancelChatTurn(activeRequest).catch(() => undefined);
  };

  const mutation = useMutation({
    mutationFn: async ({ message: text, file: given }: Sent) => {
      const body = { message: text, attachments: given ? [await asAttachment(given)] : [], debug: false };
      const data = body.attachments[0]?.data;
      let id = sessionRef.current;
      let unsaved = false;
      if (!id) {
        // The first message of a new chat opens its session. The transcript
        // is display-only, so failing to open one never blocks the turn.
        try {
          const created = await api.createChatSession();
          if (typeof created?.session_id === "string") {
            id = created.session_id;
            selectSession(id);
          }
        } catch {
          unsaved = true;
        }
      }
      let result: ChatResponse;
      try {
        const full = id ? { ...body, chat_session_id: id } : body;
        if (durableTurns()) {
          // The server keeps this turn under our own id: closing or reloading the page does not lose the reply.
          const lost = lostRef.current;
          const requestId = lost && lost.message === body.message && lost.data === data && lost.sessionId === id ? lost.requestId : newRequestId();
          lostRef.current = null;
          requestRef.current = requestId;
          setActiveRequest(requestId);
          writePending({ request_id: requestId, message: body.message, session_id: id, ...(given ? { file: true } : {}) });
          abortRef.current = new AbortController();
          try {
            result = await sendTurn(full, requestId, abortRef.current.signal);
          } catch (error) {
            // Not a refusal and not a settled failure: the connection dropped, the turn may be alive on the server.
            if (!(error instanceof TurnEnded || error instanceof TurnLost || error instanceof ApiError)) {
              lostRef.current = { message: body.message, data, sessionId: id, requestId };
            }
            throw error;
          }
        } else {
          result = await api.chat(full);
        }
      } catch (error) {
        if (durableTurns() && error instanceof ApiError && error.status === 404 && /not enabled/i.test(error.message)) {
          // Built for durable turns but the server has them off: say so, and keep the chat.
          throw new TurnLost("文を送れませんでした", "サーバーの chat_turns.enabled がオフです。");
        }
        // The session was deleted elsewhere: leave it, so the next send opens a new one.
        if (id && error instanceof ApiError && error.status === 404) {
          selectSession(null);
          throw new Error("この会話は別の所で削除されました。");
        }
        throw error;
      }
      return unsaved ? { ...result, transcript_saved: false } : result;
    },
    // The user's turn shows as soon as it is sent; the reply follows it.
    onMutate: (variables) => {
      loadToken.current += 1;
      setOpening(false);
      setMoved((count) => count + 1);
      const turnId = ++nextTurnId.current;
      setHistory((current) => [...current, { role: "user", content: variables.file ? withMark(variables.message) : variables.message, turnId }]);
      return { turnId };
    },
    onError: (error, variables, context) => {
      // A refusal or a settled failure ends the turn; a dropped connection leaves it for a reload to pick up again.
      if (error instanceof TurnEnded || error instanceof TurnLost || error instanceof ApiError) writePending(null);
      // Mark the turn that did not get through, and give the draft back.
      const mark = error instanceof TurnEnded && error.state === "CANCELLED" ? { cancelled: true } : { failed: sendFailure(error) };
      setMoved((count) => count + 1);
      if (context) {
        setHistory((current) =>
          current.map((turn) =>
            "turnId" in turn && turn.turnId === context.turnId ? { ...turn, ...mark } : turn,
          ),
        );
      }
      if (sentDraft.current === variables.message) {
        setMessage((draft) => draft || variables.message);
        setFile((picked) => picked ?? variables.file);
      }
    },
    onSettled: () => {
      sentDraft.current = null;
      requestRef.current = null;
      setActiveRequest(null);
      void queryClient.invalidateQueries({ queryKey: ["chat-sessions"] });
    },
    onSuccess: (result) => {
      writePending(null);
      setMoved((count) => count + 1);
      const ticket = result.command_ticket;
      setHistory((current) => [
        ...current,
        { role: "assistant", content: result.response, result },
        ...(ticket
          ? [{ role: "system" as const, ticketId: ticket.ticket_id, kind: ticket.kind, status: ticket.status }]
          : []),
      ]);
    },
  });

  useEffect(() => {
    if (moved > 0) endRef.current?.scrollIntoView?.({ block: "end" });
    // activeRequest: the cancel button appears a moment after the message, and makes the page longer.
  }, [moved, mutation.isPending, activeRequest]);

  const latest = [...history]
    .reverse()
    .find((turn): turn is Extract<ChatTurn, { result?: ChatResponse }> => "result" in turn && !!turn.result)?.result;
  // The server incarnation of the latest response: a different value means
  // the server restarted, so earlier turns can no longer be reviewed.
  const incarnation = latest?.incarnation ?? null;

  const send = (text: string, given: File | null = null) => mutation.mutate({ message: text, file: given });
  const pick = (picked: File | undefined) => {
    if (!picked || !takes) return;
    const problem = fileProblem(picked, takes);
    setFileNote(problem);
    if (!problem) setFile(picked);
  };
  const submitDraft = () => {
    if (!message.trim() || mutation.isPending || resuming) return;
    sentDraft.current = message;
    send(message, file);
    setMessage("");
    setFile(null);
    setFileNote(null);
  };

  const chats = sessions.data?.sessions ?? [];
  const title = (session: ChatSession) => session.title || "無題の会話";
  const current = chats.find((session) => session.session_id === sessionId);
  const waiting = mutation.isPending || !!resuming;

  return (
    <>
      <PageTop title="会話" />
      <div className="pickrow">
        {sessions.isPending ? <Wait>読み込み中</Wait> : null}
        {chats.length ? (
          <details
            className="chats"
            open={listOpen}
            onToggle={(event) => setListOpen(event.currentTarget.open)}
            onKeyDown={(event) => {
              if (event.key !== "Escape") return;
              if (deleting) closeQuestion();
              else if (listOpen) { setListOpen(false); listRef.current?.focus(); }
            }}
          >
            <summary ref={listRef}><b>{current ? title(current) : sessionId ? "会話" : "新しい会話"}</b><Badge tone="plain">一覧 {chats.length}</Badge></summary>
            {deleting ? (
              <div className="ask" role="alertdialog" aria-label="削除の確認">
                <p>「{title(deleting)}」の会話の記録を削除しますか？</p>
                <p className="muted">灯織の記憶は消えません。</p>
                <div className="row">
                  <Button type="button" disabled={mutation.isPending} onClick={() => void deleteSession(deleting)}>削除する</Button>
                  <Button type="button" autoFocus onClick={closeQuestion}>やめる</Button>
                </div>
              </div>
            ) : null}
            <ul aria-label="過去の会話">
              {chats.map((session) => (
                <li key={session.session_id}>
                  <button
                    type="button"
                    className="pick"
                    disabled={mutation.isPending}
                    aria-current={session.session_id === sessionId ? "true" : undefined}
                    onClick={() => { setListOpen(false); setDeleting(null); listRef.current?.focus(); void openSession(session.session_id); }}
                  >
                    {title(session)}
                  </button>
                  <button
                    type="button"
                    className="del"
                    disabled={mutation.isPending}
                    aria-label={`「${title(session)}」を削除`}
                    onClick={(event) => { deleteRef.current = event.currentTarget; setDeleting(session); }}
                  >
                    ×
                  </button>
                </li>
              ))}
            </ul>
          </details>
        ) : null}
        <Button type="button" disabled={mutation.isPending} onClick={() => { startNewChat(); composerRef.current?.focus(); }}>新しい会話</Button>
      </div>
      {sessions.error ? (
        <Alert failure={failure("会話の一覧を読み込めませんでした", sessions.error)}><Button type="button" onClick={() => void sessions.refetch()}>読み直す</Button></Alert>
      ) : null}
      {loadError ? (
        <Alert failure={loadError}>{loadError.reload ? <Button type="button" onClick={() => window.location.reload()}>読み直す</Button> : null}</Alert>
      ) : null}

      {latest ? (
        <dl className="mood">
          <div><dt>快・不快</dt><dd>{formatNumber(latest.emotion.valence)}</dd></div>
          <div><dt>高ぶり</dt><dd>{formatNumber(latest.emotion.arousal)}</dd></div>
        </dl>
      ) : null}

      {tsumgi.data?.enabled ? <VoicePicker voices={tsumgi.data.voices} chosen={chosen} device={aloud.device} choose={choose} /> : null}

      <div className="talk" role="log" aria-label="会話の内容">
        {opening ? <Wait>読み込み中</Wait> : null}
        {history.map((turn, index) =>
          turn.role === "system" ? (
            <TicketNotice
              key={`system-${turn.ticketId}`}
              ticketId={turn.ticketId}
              kind={turn.kind}
              initialStatus={turn.status}
            />
          ) : (
            <Fragment key={`${turn.role}-${index}`}>
              <div className={`chat-bubble ${turn.role}`}>
                <span className="spoken">{turn.role === "user" ? "あなた" : "灯織"}</span>
                <p>{turn.role === "assistant" ? plainReply(turn.content) : turn.content}</p>
                {turn.failed ? <Alert failure={turn.failed} /> : null}
                {turn.role === "assistant" && turn.result?.transcript_saved === false ? (
                  <span className="muted">会話の記録に残せませんでした</span>
                ) : null}
                {turn.role === "assistant" && partRead(turn.result?.file_read) ? (
                  <p className="muted">{partRead(turn.result?.file_read)}</p>
                ) : null}
                {turn.role === "assistant" ? (
                  <div className="row">
                    <ReadButton aloud={aloud} turn={index} text={plainReply(turn.content)} />
                    {turn.result ? (
                      <ReviewActions
                        result={turn.result}
                        current={incarnation}
                        disabled={mutation.isPending}
                        onSend={send}
                      />
                    ) : null}
                  </div>
                ) : null}
              </div>
              {turn.cancelled ? <p className="system-notice">取り消しました</p> : null}
            </Fragment>
          ),
        )}
        {resuming ? (
          <div className="chat-bubble user" role="status" aria-label="前の文の返事を取り直しています">
            <span className="spoken">あなた</span>
            <p>{resuming.file ? withMark(resuming.message) : resuming.message}</p>
          </div>
        ) : null}
        {waiting ? (
          <div className="chat-bubble assistant">
            <span className="spoken">灯織</span>
            <Wait>返事を作成中</Wait>
            {durableTurns() && activeRequest ? <div className="row"><Button type="button" onClick={cancelTurn}>取り消す</Button></div> : null}
          </div>
        ) : null}
      </div>

      <form
        className="send"
        onSubmit={(event) => {
          event.preventDefault();
          submitDraft();
        }}
      >
        {file || fileNote ? (
          <div className="given">
            {file ? (
              <>
                <b>{file.name}</b>
                <button type="button" className="del" aria-label={`「${file.name}」を外す`} onClick={() => { setFile(null); composerRef.current?.focus(); }}>×</button>
              </>
            ) : null}
            {fileNote ? <span role="alert">{fileNote}</span> : null}
          </div>
        ) : null}
        <Textarea
          ref={composerRef}
          rows={2}
          value={message}
          onChange={(event) => setMessage(event.target.value)}
          onKeyDown={(event) => {
            // Ignore Enter while an IME is still composing (e.g. Japanese conversion).
            if (event.nativeEvent.isComposing || event.keyCode === 229) return;
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
              event.preventDefault();
              submitDraft();
            }
          }}
          aria-label="灯織への文"
          placeholder={keyHint}
        />
        {takes ? (
          <>
            <input
              ref={pickerRef}
              type="file"
              hidden
              aria-label="渡すファイル"
              accept={[...takes.types, "text/plain", "text/markdown"].join(",")}
              onChange={(event) => {
                pick(event.target.files?.[0]);
                event.target.value = ""; // the same file can be picked again
              }}
            />
            <Button type="button" className="give" onClick={() => pickerRef.current?.click()}>ファイル</Button>
          </>
        ) : null}
        <Button go disabled={waiting || !message.trim()} aria-busy={waiting} type="submit">送信</Button>
      </form>
      <div ref={endRef} className="talk-end" />
    </>
  );
}

function VoicePicker({ voices, chosen, device, choose }: { voices: Voice[]; chosen: Voice | null; device: boolean; choose: (voice: Voice | null) => void }) {
  const same = (one: Voice) => one.model === chosen?.model && one.name === chosen.name;
  // The chosen one stays in the list while TSUMGI does not answer.
  const all = chosen && !voices.some(same) ? [...voices, chosen] : voices;
  return (
    <label className="voice">
      声
      <select className="field" value={all.findIndex(same)} onChange={(event) => choose(all[Number(event.target.value)] ?? null)}>
        <option value={-1}>{device ? "端末の声" : "端末の声（なし）"}</option>
        {all.map((voice, index) => <option key={`${voice.model}/${voice.name}`} value={index}>{voiceLabel(voice, all)}</option>)}
      </select>
    </label>
  );
}

function ReadButton({ aloud, turn, text }: { aloud: ReadAloud; turn: number; text: string }) {
  const { ready, reading, waiting, failed, changed, start, stop } = aloud;
  // The reply leaves the screen (another chat, a new one): its voice stops with it.
  useEffect(() => () => stop(turn), [stop, turn, text]);
  if (!ready) return null;
  const on = reading === turn;
  return (
    <>
      {/* aria-live: the changed word must not be read out over the voice. */}
      <Button type="button" className="say" aria-live="off" onClick={() => (on ? stop() : start(turn, text))}>{on ? "止める" : "読み上げ"}</Button>
      {on && waiting ? <span className="muted">声を用意しています</span> : null}
      {failed === turn ? <span className="muted">読み上げられませんでした</span> : null}
      {changed === turn ? <span className="muted">TSUMGIが使えないため、端末の声です</span> : null}
    </>
  );
}

function ReviewActions({
  result,
  current,
  disabled,
  onSend,
}: {
  result: ChatResponse;
  current: string | null;
  disabled: boolean;
  onSend: (text: string) => void;
}) {
  const experienceId = result.experience_id;
  // Only turns with an Experience, from a server with an active R16 driver.
  if (!experienceId || !result.incarnation) return null;
  const stale = result.incarnation !== current;
  // A null current incarnation means the driver is now inactive, not that
  // the server restarted (review P2-2).
  const note = current === null ? "今は使えません" : "サーバーの再起動前の会話です";
  return (
    <>
      <Button
        type="button"
        disabled={disabled || stale}
        onClick={() => onSend(reviewCommand("REVIEW_EXPERIENCE", experienceId))}
      >
        見直しを頼む
      </Button>
      <Button
        type="button"
        disabled={disabled || stale}
        onClick={() => onSend(reviewCommand("COMMIT_REVIEW_EXPERIENCE", experienceId))}
      >
        見直す約束にする
      </Button>
      {stale ? <span className="muted">{note}</span> : null}
    </>
  );
}

function TicketNotice({
  ticketId,
  kind,
  initialStatus,
}: {
  ticketId: string;
  kind: CommandKind;
  initialStatus: string;
}) {
  const [status, setStatus] = useState<CommandStatus>({ status: initialStatus, reason: null });
  const [gaveUp, setGaveUp] = useState(false);

  useEffect(() => {
    // A ticket already settled at submission (e.g. dropped) is not polled.
    if (FINAL.has(initialStatus)) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    // A fixed deadline, so slow requests count toward the 60 s (P2-4).
    const deadline = Date.now() + POLL_LIMIT_MS;
    let delay = FIRST_POLL_MS;
    const poll = () => {
      timer = setTimeout(async () => {
        try {
          const next = await api.commandStatus(ticketId);
          if (cancelled) return;
          setStatus(next);
          if (next.status !== "pending") return;
        } catch (error) {
          if (cancelled) return;
          if (error instanceof ApiError && error.status === 404) {
            // Unknown or evicted: final, not "in progress" (P2-1).
            setStatus({ status: "not_found", reason: null });
            return;
          }
        }
        const remaining = deadline - Date.now();
        if (remaining <= 0) {
          setGaveUp(true);
          return;
        }
        delay = Math.min(delay * 2, remaining);
        poll();
      }, delay);
    };
    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [ticketId, initialStatus]);

  const label = STATUS_LABEL[status.status] ?? status.status;
  return (
    <div className="system-notice" role="status" aria-label="システムの知らせ">
      <p>
        システム:{" "}
        {KIND_LABEL[kind] ?? "依頼"}: {label}
        {status.reason ? `（${status.reason}）` : ""}
        {gaveUp && status.status === "pending" ? "（まだ結果がありません）" : ""}
      </p>
    </div>
  );
}
