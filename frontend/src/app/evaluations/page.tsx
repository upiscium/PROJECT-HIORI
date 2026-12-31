import { PageTop } from "@/components/page-top";
import { Card } from "@/components/ui/card";

export default function EvaluationsPage() {
  return (
    <>
      <PageTop title="評価" />
      <div className="cards"><Card title="今の範囲" wide><p>評価は画面の外で行います。ここに操作はありません。</p></Card></div>
    </>
  );
}
