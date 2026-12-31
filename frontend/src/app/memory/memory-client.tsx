"use client";

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api, type MemorySearchResponse } from "@/lib/api";
import { errorText, recordType } from "@/lib/format";
import { PageTop } from "@/components/page-top";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, EmptyCard } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Alert, Wait } from "@/components/ui/notice";

export function MemoryClient() {
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const search = useQuery({
    queryKey: ["memory", submitted],
    queryFn: () => api.memorySearch(submitted),
    enabled: submitted.length > 0,
  });
  const waiting = submitted.length > 0 && search.isPending;

  return (
    <>
      <PageTop title="記憶" />
      <form className="line" onSubmit={(event) => { event.preventDefault(); setSubmitted(query.trim()); }}>
        <Input value={query} onChange={(event) => setQuery(event.target.value)} aria-label="記憶を探す言葉" placeholder="記憶を探す言葉" />
        <Button go disabled={waiting || !query.trim()} aria-busy={waiting} type="submit">検索</Button>
      </form>
      {waiting ? (
        <div className="cards"><Card title="結果" wide><Wait>記憶を探しています</Wait></Card></div>
      ) : search.error ? (
        <Alert title="探せませんでした">{errorText(search.error)}</Alert>
      ) : search.data ? (
        <Found query={submitted} result={search.data} />
      ) : (
        <EmptyCard>検索すると、ここに記憶が出ます</EmptyCard>
      )}
    </>
  );
}

function Found({ query, result }: { query: string; result: MemorySearchResponse }) {
  const { db1_results: episodes, db2_results: meanings } = result;
  if (episodes.length + meanings.length === 0) return <EmptyCard>「{query}」に合う記憶はありません</EmptyCard>;
  const none = <p className="muted">合う記憶はありません</p>;
  return (
    <div className="cards">
      <Card title="出来事の記憶" aside={<span className="muted">{episodes.length}件</span>}>
        {episodes.length ? (
          <ul className="found">
            {episodes.map((item) => <li key={item.id}><Badge>{recordType(item.record_type)}</Badge><b>{item.user_input}</b><p className="plain">{item.response}</p></li>)}
          </ul>
        ) : none}
      </Card>
      <Card title="意味の記憶" aside={<span className="muted">{meanings.length}件</span>}>
        {meanings.length ? <ul className="found">{meanings.map((item) => <li key={item.id}><Badge>{recordType(item.record_type)}</Badge>{item.text}</li>)}</ul> : none}
      </Card>
    </div>
  );
}
