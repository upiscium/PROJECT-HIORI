"use client";

import { useMutation } from "@tanstack/react-query";
import { api, type SleepRunResponse } from "@/lib/api";
import { failure } from "@/lib/failure";
import { ADAPTER_STATUS } from "@/lib/format";
import { PageTop } from "@/components/page-top";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Alert, Wait } from "@/components/ui/notice";

export function SleepClient() {
  const run = useMutation({ mutationFn: api.sleepRun });
  return (
    <>
      <PageTop title="睡眠">
        <Button go disabled={run.isPending} aria-busy={run.isPending} onClick={() => run.mutate()}>睡眠を始める</Button>
      </PageTop>
      {run.isPending ? (
        <div className="cards"><Card title="睡眠" wide><Wait>要約中</Wait></Card></div>
      ) : run.error ? (
        <Alert failure={failure("睡眠が途中で止まりました", run.error)} />
      ) : run.data ? (
        <SleepResult result={run.data} />
      ) : null}
    </>
  );
}

function SleepResult({ result }: { result: SleepRunResponse }) {
  const trained = result.adapter_id !== null || result.dry_run !== null;
  return (
    <div className="cards">
      <Card title="対象の出来事"><p className="big">{result.selected_episode_ids.length}<small>件</small></p></Card>
      <Card title="できた意味の記憶"><p className="big">{result.semantic_memory_ids.length}<small>件</small></p></Card>
      {trained ? (
        <Card title="学習の候補" aside={result.adapter_status ? <Badge>{ADAPTER_STATUS[result.adapter_status] ?? result.adapter_status}</Badge> : null}>
          <p className="id">{result.adapter_id ?? "なし"}</p>
          {result.dry_run ? <p className="muted">試し実行</p> : null}
        </Card>
      ) : null}
      {result.dream_dataset_path ? <Card title="夢のデータ" wide><p className="raw">{result.dream_dataset_path}</p></Card> : null}
    </div>
  );
}
