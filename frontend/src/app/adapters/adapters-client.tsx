"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { api, type Adapter, type AdapterActionBody } from "@/lib/api";
import { failure } from "@/lib/failure";
import { ADAPTER_STATUS } from "@/lib/format";
import { PageTop } from "@/components/page-top";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, EmptyCard } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Alert, Wait } from "@/components/ui/notice";

type Action = "accept" | "approve" | "activate" | "rollback" | "reject";
type Move = { adapter: Adapter; action: Action; body: AdapterActionBody };

export function AdaptersClient() {
  const queryClient = useQueryClient();
  const [revision, setRevision] = useState("");
  const adapters = useQuery({ queryKey: ["adapters"], queryFn: api.adapters });
  const move = useMutation<Adapter, Error, Move>({
    mutationFn: ({ adapter, action, body }: Move) => runMove(adapter.adapter_id, action, body),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["adapters"] }),
  });
  const list = adapters.data?.adapters;

  const shown = Object.entries(ADAPTER_STATUS)
    .map(([status, title]) => ({ status, title, items: (list ?? []).filter((adapter) => adapter.status === status) }))
    .filter(({ items }) => items.length > 0);
  // The revision goes with every step but a rejection.
  const movable = shown.some(({ items }) => items.some((adapter) => adapter.status in STEPS));

  return (
    <>
      <PageTop title="学習" />
      {movable ? (
        <div className="line">
          <label>モデルの版（40桁。サーバーに設定があれば不要）
            <Input value={revision} onChange={(event) => setRevision(event.target.value.trim())} placeholder="例: 3f9c…" />
          </label>
        </div>
      ) : null}
      {move.error && move.variables ? <Alert failure={failure(`${move.variables.adapter.adapter_id} を${ACTION[move.variables.action]}ませんでした`, move.error)} /> : null}
      {adapters.error ? (
        <Alert failure={failure("学習結果を読み込めませんでした", adapters.error)}><Button type="button" onClick={() => void adapters.refetch()}>読み直す</Button></Alert>
      ) : null}
      {adapters.isPending ? <div className="cards"><Card title="学習結果" wide><Wait>読み込み中</Wait></Card></div> : null}
      {list && shown.length === 0 ? <EmptyCard>学習結果はありません</EmptyCard> : null}
      {shown.length ? (
        <div className="cards">
          {shown.map(({ status, title, items }) => (
            <Card key={status} title={title} wide={status === "active"}>
              {items.map((adapter) => (
                <AdapterRow key={adapter.adapter_id} adapter={adapter} busy={move.isPending} onMove={(action, body) => move.mutate({ adapter, action, body: { ...(revision ? { revision } : {}), ...body } })} />
              ))}
            </Card>
          ))}
        </div>
      ) : null}
    </>
  );
}

const ACTION: Record<Action, string> = { accept: "受け入れられ", approve: "承認でき", activate: "有効にでき", rollback: "取り下げられ", reject: "却下でき" };

type Question = "approve" | "activate" | "rollback" | "reject";
// What each step asks before it runs: only what the button does not say. Every step but the rejection asks for the id to be typed.
const QUESTIONS: Record<Question, { label: string; effect: string }> = {
  approve: { label: "承認", effect: "" },
  activate: { label: "有効にする", effect: "この学習結果で返事をするようになります。" },
  rollback: { label: "取り下げる", effect: "学習前のモデルに戻ります。" },
  reject: { label: "却下", effect: "却下すると元に戻せません。" },
};
const STEPS: Record<string, Question[]> = { candidate: ["reject"], trial_active: ["approve", "reject"], approved: ["activate", "reject"], active: ["rollback"] };

function AdapterRow({ adapter, busy, onMove }: { adapter: Adapter; busy: boolean; onMove: (action: Action, body: AdapterActionBody) => void }) {
  const [asking, setAsking] = useState<Question | null>(null);
  const opener = useRef<HTMLButtonElement | null>(null);
  const id = adapter.adapter_id;
  const facts = [
    adapter.evaluation_sha256 ? `評価 ${adapter.evaluation_sha256.slice(0, 12)}` : null,
    adapter.approved_by ? `承認した人 ${adapter.approved_by}` : null,
    adapter.retired_reason ? `取り下げの理由 ${adapter.retired_reason}` : null,
  ].filter(Boolean);
  const steps = STEPS[adapter.status] ?? [];
  return (
    <article className="record">
      <p className="id">{id}</p>
      <p className="muted">{adapter.path}</p>
      {facts.length ? <p className="muted">{facts.join(" / ")}</p> : null}
      {adapter.status === "candidate" ? <Records adapterId={id} busy={busy} onAccept={(record) => onMove("accept", { record })} /> : null}
      {steps.length ? (
        <div className="row">
          {steps.map((step) => <Button key={step} type="button" disabled={busy} aria-expanded={asking === step} onClick={(event) => { opener.current = event.currentTarget; setAsking(step); }}>{QUESTIONS[step].label}</Button>)}
        </div>
      ) : null}
      {asking ? <Ask key={asking} question={asking} adapterId={id} busy={busy} onYes={(body) => onMove(asking, body)} onNo={() => { setAsking(null); opener.current?.focus(); }} /> : null}
    </article>
  );
}

function Ask({ question, adapterId, busy, onYes, onNo }: { question: Question; adapterId: string; busy: boolean; onYes: (body: AdapterActionBody) => void; onNo: () => void }) {
  const [typed, setTyped] = useState("");
  const [reason, setReason] = useState("");
  const { label, effect } = QUESTIONS[question];
  const typing = question !== "reject";
  const ready = (!typing || typed === adapterId) && (question !== "rollback" || reason.trim() !== "");
  const body: AdapterActionBody = { ...(typing ? { confirm: typed } : {}), ...(question === "rollback" ? { reason: reason.trim() } : {}) };
  return (
    <div className="ask" role="group" aria-label={`${label}の確認`} onKeyDown={(event) => { if (event.key === "Escape" && !event.nativeEvent.isComposing) onNo(); }}>
      {typing ? (
        <label>{effect}番号 <b>{adapterId}</b> を入力
          <Input value={typed} onChange={(event) => setTyped(event.target.value)} autoComplete="off" autoFocus />
        </label>
      ) : <p>{effect}</p>}
      {question === "rollback" ? <Input value={reason} onChange={(event) => setReason(event.target.value)} aria-label="取り下げる理由" placeholder="取り下げる理由" /> : null}
      <div className="row">
        <Button type="button" disabled={busy || !ready} aria-busy={busy} onClick={() => onYes(body)}>{label}</Button>
        <Button type="button" onClick={onNo} autoFocus={!typing}>やめる</Button>
      </div>
    </div>
  );
}

const OVERALL: Record<string, string> = { PASS: "合格", FAIL: "不合格" };

function Records({ adapterId, busy, onAccept }: { adapterId: string; busy: boolean; onAccept: (record: string) => void }) {
  const records = useQuery({ queryKey: ["adapter-evaluations", adapterId], queryFn: () => api.adapterEvaluations(adapterId) });
  if (records.isPending) return <Wait>読み込み中</Wait>;
  if (!records.data) return <Alert failure={failure("評価の記録を読み込めませんでした", records.error)} />;
  if (records.data.records.length === 0) return <p className="muted">評価の記録はありません。評価はホストで行います: <code>python -m hiori.learning.adapter_cli evaluate {adapterId} --revision REV</code></p>;
  return records.data.records.map((record) => (
    <div key={record.record} className="row">
      <span className="raw">{record.record.slice(-26)}</span>
      <Badge tone={record.overall === "PASS" ? "plain" : "idle"}>{OVERALL[record.overall] ?? record.overall}</Badge>
      <span className="muted">{Object.entries(record.verdicts).map(([key, value]) => `${key} ${value}`).join(" / ")}</span>
      <Button type="button" disabled={busy || record.overall !== "PASS"} onClick={() => onAccept(record.record)}>記録を受け入れる</Button>
    </div>
  ));
}

function runMove(adapterId: string, action: Action, body: AdapterActionBody) {
  if (action === "accept") return api.acceptEvaluation(adapterId, body);
  if (action === "approve") return api.approveAdapter(adapterId, body);
  if (action === "activate") return api.activateAdapter(adapterId, body);
  if (action === "rollback") return api.rollbackAdapter(adapterId, body);
  return api.rejectAdapter(adapterId);
}
