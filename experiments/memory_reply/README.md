# 使い方

規則は `PREREG.md`。`$WORK` は git の作業ツリーの外の、新しい絶対パス。返事の全文は `$WORK/real/` にだけ残り、コミットしない。

```
M="--model-revision 43c9d014b231474fa7212dbb48a762566c2b255d --hf-home $HOME/suzka-r20/hf"
python -m experiments.memory_reply check                              # 問題の漏れと重なり(GPU 不要)
python -m experiments.memory_reply prepare --work $WORK $M            # 記憶の準備(GPU 不要)
python -m experiments.memory_reply run --work $WORK $M --phase pilot  # 台本のモデルで通す(GPU 不要)
python -m experiments.memory_reply run --work $WORK $M --phase main
python -m experiments.memory_reply score --work $WORK
```
ここから実モデル(本人が本番を止めた後だけ):
```
python -m experiments.memory_reply run --real --work $WORK $M --phase pilot
python -m experiments.memory_reply run --real --work $WORK $M --phase main
python -m experiments.memory_reply review --real --work $WORK         # 本人が端末で見る
python -m experiments.memory_reply score --real --work $WORK
```
終了コード 3 は中止の条件。途中で止まった実行は、同じコマンドで残りだけを続ける。
