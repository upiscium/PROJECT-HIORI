# R24 段階1: 写しの目録と、起動前の照合

#323 の R24(暗号化バックアップと隔離環境での復元)の最初の段階。**まだ暗号化していない。** 写しの中の会話はそのまま読めるので、本番のデータにはまだ使わない。

## なぜ要るか

API の起動時の検査だけでは、復元できたと言えない。chroma や experience が無くても、古くても、警告なしで正常に起動する。全部が無ければ、新しい主体として起動する。
そこで、写すときに目録を作り、**最初に起動する前に**、目録と 1 つでも違えば拒否する。

## 使い方

```bash
# 1. API と Discord の連携を止めてから
python -m hiori.backup create --root DIR --config config.yaml --discord-config discord_bridge.yaml --discord-state discord_bridge_state.json \
  --unit hiori-llama.service --unit 10-hiori-llama.conf --unit hiori-discord-bridge.service --model-sums SHA256SUMS OUT
# 2. 空の場所に戻す(照合が通ったときだけ、そこに現れる)
python -m hiori.backup restore OUT THERE
# 3. 戻した場所で起動して止めた後に、変わったものを見る
python -m hiori.backup after-start THERE
```

`verify DIR` は照合だけをする。`create` と `restore` と `verify` は、写した日時と最後の番号を先頭に表示する。
**全部がそろって古い写しは、正しい写しとして通る。** この 2 行を人が見て確かめる。

## 写しの中身

- `.suzka/` の全ファイル、`config.yaml`、`discord/`(設定と状態)、`units/`(手で置いた 3 つ)、`manifest.json`。戻した場所も同じ形になる
- 入れない: Journal のロックファイル。R18 の `obligation.key`(名前だけを目録の `set_aside` に書く。別の束に入れるのは段階2)
- Discord のトークンと `HF_TOKEN` は、入れる場所がない。`.suzka` の外のファイルに、それらしい値があれば写さない(ファイル名と行番号だけを表示する)
- 目録: 写した日時、コードの commit、モデルのファイル名とハッシュ、全ファイルの相対パスと sha256 と大きさ、件数(chroma、経験、semantic、ほかの SQLite の表ごとの行数)、Journal の最後の番号とハッシュ、目録自身のハッシュ

目録自身のハッシュは、壊れたことを見つけるためのもの。**書き換えた人を見つけることはできない。**

## 拒否するもの

| いつ | 符号 | 内容 |
| --- | --- | --- |
| 写すとき | `RUNNING` | API が動いている(Journal のロックを持っている) |
| | `UNFINISHED_WORK` | 強制終了などで、途中の処理が Journal に残っている。一度起動して普通に止めてから写す |
| | `CHANGED_WHILE_COPYING` | API 以外の何かが `.suzka` に書いた |
| | `STATE_INCOMPLETE` `NOT_A_STATE` | 必要なデータが元に無い |
| | `STATE_ELSEWHERE` | 設定のパスが `.suzka/` の中の相対パスではない(写し漏れや、戻した側が元に書くことを防ぐ) |
| | `OUTSIDE_FILES` `SECRET_IN_FILE` | `.suzka` の外の 6 つがそろっていない、秘密らしい値がある |
| 戻すとき | `MANIFEST_MISSING` `MANIFEST_DAMAGED` `MANIFEST_UNKNOWN_VERSION` | 目録が無い、壊れている、知らない版 |
| | `FILE_MISSING` `FILE_EXTRA` `FILE_CHANGED` `STRANGE_FILE` | ファイルが足りない、余分、違う、リンクなど |
| | `COUNT_DIFFERS` | 件数か最後の番号が目録と違う |
| | `TARGET_NOT_EMPTY` | 戻す先が空でない |

## 確かめたこと(作り物の会話、ダミーのモデル)

- **止まっているかの見分け。** API は起動から停止まで Journal のロックを持つ。写す間はこちらがそのロックを持つので、途中で API が起動することもない。
- **普通に止めた後の写しに、#320 と #343 は要らない。** 普通に止めると、Journal に途中の処理が残らず、書き手もいない。写しは別の場所で起動し、件数と最後の番号は元と同じになる。動いている間に写す場合は、この限りではない。
- **強制終了の直後。** 会話の途中の不規則な時点で 24 回強制終了し、写しと元をそれぞれ起動すると、24 回とも件数と番号が互いに同じになった。ただし 24 回のうち 21 回は途中の処理が Journal に残っていて、起動時の回復がそれを片付ける。写した時の件数と起動後の件数がずれ得るので、残っている間は写さない。
- **起動だけで変わるファイル。** `chroma/chroma.sqlite3`、chroma の `data_level0.bin` と `length.bin`、`private/state_wal/boot_anchor.json`。Journal とほかのデータは変わらない。起動するとロックファイルもできるので、`verify` は起動した後には通らない。

## できないこと

- Discord の連携が動いているかは分からない。写す手順で止める。
- 元のデータが写す前から欠けていて、しかも形は整っている場合(chroma の行だけが少ないなど)は、その件数のまま写す。件数の表示を人が見る。
- `hiori.backup` を通さずに手で戻したものは、API が自分で拒否することはない。
- semantic の記録、R16 の Decision、`memory_index` を有効にした状態、実際の大きさのデータでは試していない。
