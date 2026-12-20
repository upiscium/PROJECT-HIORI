# 設計原則

正本は `PHILOSOPHY.md`・`AGENTS.md`・impl-plan/00。PHILOSOPHY のうち【Human承認方針】の印の無い節（§4・§5・§7 など）は、今の設計の記述として引く（承認済みの方針としては扱わない）。要点：
- **D1** 振る舞いの判定は 3 つに分ける：COGNITIVE-VARIATION / ENGINEERING-DEFECT / UNDETERMINED。UNDETERMINED は、測定と対照実験を先にする（PHILOSOPHY §2）。
- **D2** 確定した記録は、捏造も消去もしない。実行済みの外部への作用を、自動で再実行しない（PHILOSOPHY §3）。
- **D3** 観測と信念を分ける。LLM や利用者の発言を、主体の内的な事実にしない（PHILOSOPHY §4）。
- **D4** 各 Domain の持ち主の権限を保つ。影響は書き換えの権限ではない（PHILOSOPHY §5）。
- **D5** 外部への作用には、方針・Human の承認・冪等性・実行直前の再検証・独立した結果の検証を付ける（PHILOSOPHY §7）。
- **D6** 外部の LLM API は使わない。モデル ID は設定だけで変える。hidden reasoning を永続化・学習・通常の応答に出さない（impl-plan/00）。
- **D7** PR は責任の単位にする。無関係の整理を混ぜない。テストが通ることは必要条件で、十分条件ではない（AGENTS.md）。
- **D8** 新しい段階は、kickoff Issue（最小の受け入れ・延期・不変条件・分割・決定）から始める（#323）。
- **D9** 保存データに入る識別子（ハッシュの区切りタグなど）は固定し、変えない（`docs/frozen-identifiers.md`）。
- **D10** 実験は本番に対して行わず、lab で行う（README）。
