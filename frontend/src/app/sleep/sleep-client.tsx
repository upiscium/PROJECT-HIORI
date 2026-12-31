"use client";

import { useMutation } from "@tanstack/react-query";
import { api, type SleepRunResponse } from "@/lib/api";
import { ADAPTER_STATUS, errorText } from "@/lib/format";
import { PageTop } from "@/components/page-top";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, EmptyCard } from "@/components/ui/card";
import { Alert, Wait } from "@/components/ui/notice";

export function SleepClient() {
  const run = useMutation({ mutationFn: api.sleepRun });
  return (
    <>
      <PageTop title="睡眠">
        <Button go disabled={run.isPending} aria-busy={run.isPending} onClick={() => run.mutate()}>{run.isPending ? "睡眠中" : "睡眠を始める"}</Button>
      </PageTop>
      {run.isPending ? (
        <div className="cards"><Card title="睡眠" aside={<Badge tone="busy">睡眠中</Badge>} wide><Wait>出来事を要約しています</Wait></Card></div>
      ) : run.error ? (
        <Alert title="睡眠が止まりました">{errorText(run.error)}</Alert>
      ) : run.data ? (
        <SleepResult result={run.data} />
      ) : (
        <EmptyCard>まだ睡眠を実行していません</EmptyCard>
      )}
    </>
  );
}

function SleepResult({ result }: { result: SleepRunResponse }) {
  return (
    <div className="cards">
      <Card title="対象の出来事"><p className="big">{result.selected_episode_ids.length}<small>件</small></p></Card>
      <Card title="できた意味の記憶"><p className="big">{result.semantic_memory_ids.length}<small>件</small></p></Card>
      <Card title="学習の候補" aside={result.adapter_status ? <Badge>{ADAPTER_STATUS[result.adapter_status] ?? result.adapter_status}</Badge> : null}>
        {result.adapter_id ? <p className="id">{result.adapter_id}</p> : <p className="muted">候補はありません</p>}
        {result.dry_run === null ? null : <p className="muted">試し実行: {result.dry_run ? "はい" : "いいえ"}</p>}
      </Card>
      <Card title="夢のデータ" wide>
        {result.dream_dataset_path ? <p className="raw">{result.dream_dataset_path}</p> : <p className="muted">データはありません</p>}
      </Card>
    </div>
  );
}
