# llama.cpp で動かす手順(案)

**まだ実行しない。** 下の「前に確かめること」が済み、利用者が承認してから使う。本番の操作は人が行う。
パスと利用者名は例なので、実際の配置(サービス名、利用者、`/opt` の下)に読み替える。

## 使うもの

試験で使ったものと同じにする。

| もの | 値 |
| --- | --- |
| llama.cpp | b13729、`llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz`、sha256 `9051915e45dde7258272131c896548670a91446954d74317fa64336bec9398f5` |
| CUDA の部品 | `cudart-llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz`、sha256 `59f4ef4c65378beeb4264d16f1bbadff3fd0d22da1a475bf94ea3128a044acf2` |
| 重み | gemma-4-12B-it の revision `43c9d014b231474fa7212dbb48a762566c2b255d` を Q4_K_M にしたもの(7,381,391,296 バイト)、sha256 `8088aa0f8b428c165fc061da33261a1bffd9ff681444a507100f42c6c7e62106` |

重みは、試験で使ったファイルを写すのがいちばん確実。作り直すときは `prepare.sh` を使い、上の sha256 と比べる。違ったら、試験したものとは別のファイルなので使わない。

## 前に確かめること(実モデル、別に承認が要る)

GPU で約 30 分。どれか 1 つでも外れたら配置しない。

1. 24 往復の会話で、返事までの時間の中央値が 4.0 秒以下
2. 入力 1,000、4,000、7,168 トークンでのグラフィックメモリ。夜の学習と合わせて 21 GiB 以下
3. 返事 200 回で、メモリが増え続けず、空の返事がなく、上限まで続く返事が今の方式より多くない
4. 途中で llama.cpp を止めると失敗と表示され、半分の返事が保存されない
5. 眠りの要約 80 件が #622 の線に合格
6. 学習の評価に使う 86 問で、今の方式より悪くない
7. 下の「戻し方」を 1 回通す

## 配置

1. 今の設定ファイルと、動いている版の commit を控える。
2. `/opt/hiori-llama/` に置く: `bin/`(配布物の中身と CUDA の部品)、`model.gguf`、`SHA256SUMS`(中身は 1 行: `<重みの sha256>  /opt/hiori-llama/model.gguf`)。HIORI の利用者が読めて、書けないようにする。
3. `/etc/hiori-llama/llama.env` に `LD_LIBRARY_PATH=/opt/hiori-llama/bin:<ドライバーの場所>` を書く。
4. `hiori-llama.service.example` を写し、`User` と `Group` を HIORI と同じ利用者にする。
5. HIORI を止める(グラフィックメモリを空ける)。
6. llama.cpp を起動し、確かめる。
   - `curl --unix-socket /run/hiori-llama/llama.sock http://localhost/health` が `{"status":"ok"}`(HIORI の利用者で実行)
   - `ss -ltnp | grep llama` に何も出ない(ネットワークの口がない)
7. HIORI の設定を変える。

   ```yaml
   model:
     provider: transformers      # 変えない
     revision: 43c9d014b231474fa7212dbb48a762566c2b255d
     engine: llama_server
     llama_server:
       socket_path: /run/hiori-llama/llama.sock
       context_tokens: 8192
   emotion:
     surprise_enabled: false
   conversation_trace:
     base_stability_hours: 2.0   # 驚きを切ると、直近の会話を忘れるのが早まるため
   prompt_composition:
     max_input_tokens: 7168      # 8192 から、返事の上限 1024 を引いた値
   ```

8. HIORI を起動し、`/health`、会話 1 回、記憶が 1 件増えたことを確かめる。
9. 使い続けるなら、両方を自動で起動するようにする。HIORI の側には `Wants=hiori-llama.service` と `After=hiori-llama.service` だけを足す。`Requires` にはしない(llama.cpp が止まっても、HIORI の画面や記憶は使えるほうがよい)。

## 知っておくこと

- llama.cpp が止まっている間、会話は「失敗」になる。今の方式へは自動で切り替わらない。
- 学習した差分は付かない。有効なものがあっても、元のモデルで返事をする。
- 夜の学習は今の方式のまま別のプロセスで動くので、今の重みと bitsandbytes は消さない。
- 眠りの要約も llama.cpp で作られる。

## 戻し方

1. HIORI を止め、`model.engine` を `transformers` にする(`max_input_tokens` は残してよい)。
2. llama.cpp を止め、自動起動も切る。
3. HIORI を起動し、`/health` と会話 1 回を確かめる。

記憶や状態の形は同じなので、変換は要らない。驚きを切っていた間の記録は、`surprise_enabled` がない古い版では読めない。**だから、戻すときは版を下げず、設定だけを戻す。** どうしても版を下げるときは、`engine`、`llama_server`、`max_input_tokens` などの新しい行も消す(古い版は知らない設定を断る)。
