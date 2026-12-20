# 判断基準

## merge
- **C1** 次をすべて満たす PR は、自動で merge してよい：CI がすべて通る、Issue の受入条件を満たす、revert で戻せる、設計セッションとは別のセッションによる独立レビューがすべて PASS、never.md と asking.md に当たらない。
- **C2** 次に触れる PR は「revert で戻せない」とみなし、自動で merge しない：保存データの形式、ハッシュ・保存識別子、SubjectHistory・Journal の形式、状態の置き場所、本番の設定に関わる既定値（PR #597 の停止の再発防止）。

## close
- **C3** 実装の Issue は、PR が merge され、本番への反映が要らない（または反映が済んだ）ら、確かめたことを書いて close してよい。
- **C4** kickoff Issue と段階の Issue は、owner が受け入れてから閉じる（never.md#N6）。

## Issue の起票
- **C5** owner が承認した kickoff・設計 Issue の範囲の中での、分割・派生・延期の Issue の起票は、自動でよい。延期の候補には「実装の承認ではない」と書く。

## 反映（deploy）
- **C6** 本番への反映は、時期の提案と手順の作成までを行う。実行は owner（never.md#N2）。
