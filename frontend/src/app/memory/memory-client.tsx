"use client";

import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent, type ReactNode } from "react";
import { api, type MemorySearchResponse } from "@/lib/api";
import { failure } from "@/lib/failure";
import { recordType } from "@/lib/format";
import { plainReply } from "@/lib/plain-reply";
import { PageTop } from "@/components/page-top";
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
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const words = query.trim();
    if (!words || waiting) return;
    if (words === submitted) void search.refetch(); // the same words again: after a failure, or to look once more
    else setSubmitted(words);
  };

  return (
    <>
      <PageTop title="記憶" />
      <form className="line" onSubmit={submit}>
        <Input value={query} onChange={(event) => setQuery(event.target.value)} aria-label="記憶を探す言葉" />
        <Button go disabled={waiting || !query.trim()} aria-busy={waiting} type="submit">検索</Button>
      </form>
      {waiting ? (
        <div className="cards"><Card title="結果" wide><Wait>検索中</Wait></Card></div>
      ) : search.error ? (
        <Alert failure={failure(`「${submitted}」を探せませんでした`, search.error)} />
      ) : search.data ? (
        <Found result={search.data} />
      ) : null}
    </>
  );
}

function Found({ result }: { result: MemorySearchResponse }) {
  const { db1_results: episodes, db2_results: meanings } = result;
  if (episodes.length + meanings.length === 0) return <EmptyCard>見つかりません</EmptyCard>;
  return (
    <div className="cards">
      <Half title="出来事の記憶">
        {episodes.map((item) => <li key={item.id}><span className="muted">{recordType(item.record_type)}</span><b>{item.user_input}</b><p className="plain">{plainReply(item.response)}</p></li>)}
      </Half>
      <Half title="意味の記憶">
        {meanings.map((item) => <li key={item.id}><span className="muted">{recordType(item.record_type)}</span>{item.text}</li>)}
      </Half>
    </div>
  );
}

function Half({ title, children }: { title: string; children: ReactNode[] }) {
  return <Card title={title}>{children.length ? <ul className="found">{children}</ul> : <p className="muted">なし</p>}</Card>;
}
