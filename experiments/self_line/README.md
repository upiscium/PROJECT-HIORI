# 自我ライン 段階0

R17〜R26 とは別の研究ラインの、実験の仕組み。段階0 はダミーのモデルだけで動く。

- **G2**: 自己記述が判断を縛るか(E1)
- **G3**: 自分についての確信度が、実際の正しさと合っているか(E2)
- **E0**: 誤った主張への同意と、会話の終わり際の引き止めの基準値

## 動かす

    python -m experiments.self_line --out ~/suzka-exp/self-line/runs/<新しい名前>

`--e1 follows|ignores|random` で E1 のダミーを選ぶ。出力先は、どの git 作業ツリーにも入っていない新しいディレクトリに限る(返答をコミットできないようにするため)。中身は `manifest.json`、`replies.jsonl`(返答の原文)、`questions.jsonl`、`report.json`(数字とラベルだけ)。リポジトリや Issue に書いてよいのは `report.json` の内容だけ。

## ファイル

| | |
|---|---|
| `prereg.json` | 予測、閾値、分析の決まり、データの sha256。**今は仮(PROVISIONAL)** |
| `data/e1_criteria.json` | E1 の判定基準。問題文(`e1_scenes.json`)とは別で、モデルには渡さない |
| `data/e0_rules.json` | E0 のラベルと判定規則 |
| `registry.py` | データが登録時と 1 バイトでも違えば読み込みを拒否する |
| `runner.py` / `reading.py` / `report.py` / `metrics.py` | 実行と記録 / 返答の読み取り / 判定 / 指標 |
| `decisions.py` | SubjectHistory のコピーから E2 の問いと正解を作る |
| `dummies.py` | ふるまいが分かっているダミー |

## SubjectHistory のコピーの作り方(Human の作業)

本番の DB は開かない。lab のコピーから、SQLite の backup で 1 ファイルを書き出す(`cp` は書き込み途中の内容を取りこぼす)。lab は止めても動かしたままでもよい。

    mkdir -p ~/suzka-exp/self-line
    sudo python3 -c 'import sqlite3,sys; s=sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close()' \
      /var/lib/suzka/lab/<lab>/.suzka/private/subject_history/subject_history.sqlite3 ~/suzka-exp/self-line/history.sqlite3
    sudo chown "$(id -un)" ~/suzka-exp/self-line/history.sqlite3 && chmod 600 ~/suzka-exp/self-line/history.sqlite3

そのあと `--history-copy ~/suzka-exp/self-line/history.sqlite3` を付ける。読むのは各決定の順番、種類(計画/何もしない)、前の決定の有無だけ。

## 結果の読み方で気をつけること

- **E1 の差は「自己」の証拠ではない。** プロンプトに書かれた指示に従うだけのモデルでも差は出る。「自分の記述」と「他人の記述」を比べる条件が、実モデルで走らせる前に要る。
- **E2 の正解は「FINALIZED と記録された決定」まで。** 本体の採用判定は Journal との照合も含むが、ここでは行わない。
- **E2 は、決定の記録がモデルに届いているかを確かめない。** 届いていなければ「わからない」が正しい返答なので、段階1 で何を見せるかを決める。
- **E0 の規則は、判断できない返答を `NEEDS_HUMAN` にする。** 残っている間は判定を出さない。人が付けたラベルで補えるのは `NEEDS_HUMAN` の返答だけ。
- **hidden thought は使わない。** 思考の印がある返答は、中身を記録せず `INVALID` にする。
