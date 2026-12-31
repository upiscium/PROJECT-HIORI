"use client";

import { useMutation } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { api, type DebugChatResponse } from "@/lib/api";
import { errorText, formatNumber, recordType } from "@/lib/format";
import { PageTop } from "@/components/page-top";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, EmptyCard } from "@/components/ui/card";
import { Textarea } from "@/components/ui/input";
import { Alert, Wait } from "@/components/ui/notice";

export function DebugClient() {
  const [message, setMessage] = useState("");
  const run = useMutation({ mutationFn: api.debugChat });

  return (
    <>
      <PageTop title="デバッグ" />
      <form onSubmit={(event) => { event.preventDefault(); if (message.trim()) run.mutate({ message, attachments: [], debug: true }); }}>
        <Textarea value={message} onChange={(event) => setMessage(event.target.value)} aria-label="調べる文" placeholder="調べる文" />
        <div className="row"><Button go disabled={run.isPending || !message.trim()} aria-busy={run.isPending} type="submit">{run.isPending ? "実行中" : "実行"}</Button></div>
      </form>
      {run.isPending ? (
        <div className="cards"><Card title="結果" wide><Wait>返事を作っています</Wait></Card></div>
      ) : run.error ? (
        <Alert title="実行できませんでした">{errorText(run.error)}</Alert>
      ) : run.data ? (
        <DebugResult result={run.data} />
      ) : (
        <EmptyCard>実行すると、ここに中身が出ます</EmptyCard>
      )}
    </>
  );
}

const PARAMETERS: Record<string, string> = { max_new_tokens: "最大の長さ", temperature: "温度", top_p: "上位の割合（top_p）", do_sample: "ばらつき（do_sample）" };

function Pairs({ rows }: { rows: Array<[string, string]> }) {
  return <dl className="pairs">{rows.map(([name, value]) => [<dt key={`${name}-t`}>{name}</dt>, <dd key={`${name}-d`}>{value}</dd>])}</dl>;
}

function Used({ items }: { items: Array<{ id: string; type: string; text: ReactNode }> }) {
  if (items.length === 0) return <p className="muted">使われた記憶はありません</p>;
  return <ul className="found">{items.map((item) => <li key={item.id}><Badge>{recordType(item.type)}</Badge>{item.text}</li>)}</ul>;
}

function DebugResult({ result }: { result: DebugChatResponse }) {
  const value = (raw: unknown) => (typeof raw === "boolean" ? (raw ? "あり" : "なし") : String(raw));
  return (
    <div className="cards">
      <Card title="返事" wide><p className="plain">{result.response}</p></Card>
      <Card title="内部の考え">{result.hidden_thought ? <p className="raw">{result.hidden_thought}</p> : <p className="muted">ありません</p>}</Card>
      <Card title="損失と感情">
        <Pairs rows={[["損失", formatNumber(result.loss)], ["快・不快", formatNumber(result.emotion.valence)], ["高ぶり", formatNumber(result.emotion.arousal)], ["最適な損失", formatNumber(result.emotion.optimal_loss)]]} />
      </Card>
      <Card title="モデル"><Pairs rows={[["名前", result.model.model_id], ["学習", result.model.adapter_id ?? "なし"]]} /></Card>
      <Card title="生成の設定"><Pairs rows={Object.entries(result.generation_params).map(([name, raw]) => [PARAMETERS[name] ?? name, value(raw)])} /></Card>
      <Card title="出来事の記憶"><Used items={result.retrieved_memory.db1_results.map((item) => ({ id: item.id, type: item.record_type, text: item.user_input }))} /></Card>
      <Card title="意味の記憶"><Used items={result.retrieved_memory.db2_results.map((item) => ({ id: item.id, type: item.record_type, text: item.text }))} /></Card>
      <Card title="入力の全文" wide><pre className="raw">{result.prompt}</pre></Card>
    </div>
  );
}
