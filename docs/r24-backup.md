# R24: 暗号化した写しと、起動前の照合

#323 の R24。止めた灯織を写し、2 つの束に分けて別々の鍵で暗号化し、別の場所で復号して、**最初に起動する前に**目録と照合する。1 つでも違えば拒否する。
段階1(目録と照合)と段階2(暗号化)まで。**本番のデータと本物の鍵では、まだ使っていない。**

## なぜ照合が要るか

API の起動時の検査だけでは、復元できたと言えない。chroma や experience が無くても、古くても、警告なしで正常に起動する。全部が無ければ、新しい主体として起動する。

## 使い方

`age` と、`unshare`・`mount`(util-linux)が要る。Python の依存は増えない。

```bash
# 暗号化する側(公開鍵だけを置く)。API と Discord の連携を止めてから
python -m hiori.backup create --root DIR --config config.yaml --discord-config discord_bridge.yaml --discord-state discord_bridge_state.json \
  --unit hiori-llama.service --unit 10-hiori-llama.conf --unit hiori-discord-bridge.service --model-sums SHA256SUMS \
  --memory-key memory.pub --secret-key secret.pub OUT
# 鍵なしで見る(運んだ後に、作った時のままか)
python -m hiori.backup inspect OUT
# 復号する側。鍵は画面で聞かれる(表示されない)。端末でないときは標準入力から読む
python -m hiori.backup check OUT            # 照合だけ。どこにも置かない
python -m hiori.backup restore OUT THERE    # 照合が通ったときだけ、空の THERE に現れる
# THERE で起動して止めた後に
python -m hiori.backup after-start THERE
```

`check` と `restore` は、写した日時と最後の番号を先頭に表示する。**全部がそろって古い束は、正しい束として通る。** この 2 行を人が見て確かめる。

## 束の中身

| ファイル | 中身 | 鍵 |
| --- | --- | --- |
| `memory.age` | `.suzka/` の全ファイル、`config.yaml`、`discord/`(設定と状態)、`units/`(手で置いた 3 つ)、目録 `manifest.json` | 記憶の鍵 |
| `secrets.age` | R18 の `obligation.key`(あれば)と、回の番号。**無いときも必ず作る。** 大きさは、有っても無くても同じ | 秘密の鍵 |
| `index.json` | 2 つの束の名前、大きさ、sha256 と、写した日時。**暗号化していないのはこれだけ** | なし |

- 目録: 回の番号、写した日時、コードの commit、モデルのファイル名とハッシュ、両方の束の全ファイルの相対パスと sha256 と大きさ、件数、Journal の最後の番号とハッシュ
- 入れない: Journal のロックファイル、Discord のトークン、`HF_TOKEN`。`.suzka` の外のファイルに秘密らしい値があれば、写さない(ファイル名と行番号だけを表示する)
- `create` の画面にも、件数や番号は出ない

## 暗号化していないものが残る場所

復号や照合に使う平文は、**そのプロセスだけに見える tmpfs**(メモリの上)に置く。プロセスが終われば、強制終了(SIGKILL)でも消える。この仕組みが使えない機械では、`NO_PRIVATE_PLACE` で拒否する。

| いつ | 残るもの |
| --- | --- |
| 普通に終わった、拒否した、SIGTERM | 何も残らない |
| `create` の途中で SIGKILL | `.OUT.partial-*` に暗号化した束の途中。一時ディレクトリに空のディレクトリ 1 つ |
| `check`、または `restore` の照合までに SIGKILL | 一時ディレクトリに空のディレクトリ 1 つ |
| **`restore` の最後、THERE に書いている間に SIGKILL や停電** | **`THERE` の隣の `.THERE.partial-*` に平文が残る。** 次の `restore` は、消すまで `LEFTOVER` で拒否して場所を示す |
| `restore` が終わった後 | `THERE` は平文。試した後に消すのは人 |

スワップのある機械では、tmpfs の中身がスワップに書かれることがある。`THERE` を tmpfs の上(`$XDG_RUNTIME_DIR` など)にすれば、試すときの平文もディスクに残らない。

鍵は age にパイプで渡す。ファイル、引数、表示、記録には書かない。

## 拒否するもの

| いつ | 符号 | 内容 |
| --- | --- | --- |
| 写すとき | `RUNNING` | API が動いている(Journal のロックを持っている) |
| | `UNFINISHED_WORK` | 強制終了などで、途中の処理が Journal に残っている。一度起動して普通に止めてから写す |
| | `CHANGED_WHILE_COPYING` | API 以外の何かが `.suzka` に書いた |
| | `STATE_INCOMPLETE` `NOT_A_STATE` | 必要なデータが元に無い |
| | `STATE_ELSEWHERE` | 設定のパスが `.suzka/` の中の相対パスではない |
| | `OUTSIDE_FILES` `SECRET_IN_FILE` | `.suzka` の外の 6 つがそろっていない、秘密らしい値がある |
| | `PRIVATE_KEY_HERE` `PUBLIC_KEY_UNREADABLE` `KEYS_NOT_SEPARATE` | 公開鍵の場所に復号の鍵がある、読めない、2 つが同じ鍵 |
| 復号するとき | `INDEX_MISSING` `INDEX_DAMAGED` `BUNDLE_MISSING` `BUNDLE_CHANGED` | 束か `index.json` が足りない、`index.json` と違う |
| | `KEY_MISSING` `KEY_UNREADABLE` `WRONG_KEY` | 鍵が無い、読めない、違う(束の先頭の破損も `WRONG_KEY` になることがある) |
| | `BUNDLE_DAMAGED` | 途中で切れている、変わっている、写しの形でない(`index.json` を合わせて書き換えても、age が見つける) |
| | `PAIR_DIFFERS` | 2 つの束が別々の回のもの |
| 照合するとき | `MANIFEST_MISSING` `MANIFEST_DAMAGED` `MANIFEST_UNKNOWN_VERSION` | 目録が無い、壊れている、知らない版 |
| | `FILE_MISSING` `FILE_EXTRA` `FILE_CHANGED` `STRANGE_FILE` | ファイルが足りない、余分、違う、リンクなど |
| | `COUNT_DIFFERS` | 件数か最後の番号が目録と違う |
| 置くとき | `TARGET_NOT_EMPTY` `LEFTOVER` | 戻す先が空でない、前の途中のものが残っている |

## 確かめたこと(作り物の会話、ダミーのモデル、使い捨ての鍵)

- **止まっているかの見分け。** API は起動から停止まで Journal のロックを持つ。写す間はこちらが持つので、途中で API が起動することもない。
- **普通に止めた後の写しに、#320 と #343 は要らない。** 途中の処理が残らず、書き手もいない。動いている間に写す場合は、この限りではない。
- **強制終了の直後。** 会話の途中の不規則な時点で 24 回強制終了し、写しと元をそれぞれ起動すると、24 回とも件数と番号が互いに同じになった。ただし 21 回は途中の処理が残っていて、起動時の回復が片付ける。残っている間は写さない。
- **本番に近い設定**(chat_turns、memory_index、R19、SubjectHistory が有効、R18 は無効)と、semantic の記録、R16 の Decision がある状態で、写しから別の場所での起動まで通る。`memory_index` のベクトルは、大きさだけ同じ作り物。
- **R18 を有効にして `obligation.key` がある状態**でも、戻して起動できる。

### 起動した後の番号

R19 と R16 が動く設定では、会話をしなくても、起動しただけで灯織自身の処理が Journal に書き、**最後の番号が進む。** そのため `after-start` は「同じか」ではなく「写しのものが全部あるか」を見る: 写しの最後の Journal の記録が今の Journal の鎖に含まれ、記憶、経験、semantic、会話、履歴のどれも減っていないこと。進んだものは別に表示する。

## できないこと

- **束を作った人は分からない。** 公開鍵を持つ人は、正しい形の束を作れる。
- 作った機械では復号できないので、`create` は出来た束の中身を確かめられない。運んだ後に `check` をする。
- Discord の連携が動いているかは分からない。写す手順で止める。
- 元のデータが写す前から欠けていて、形は整っている場合は、その件数のまま写す。件数の表示を人が見る。
- `THERE` を通さずに手で戻したものは、API が自分で拒否することはない。
- 鍵の交代、増分、複数の置き場、古い束の削除は、#323 で後回しにしたもの。
