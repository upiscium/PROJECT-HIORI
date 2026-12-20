# 固定する識別子 (Frozen identifiers)

プロジェクト名は 2026-12 に **SUZKA から 灯織(HIORI)** に改めた。ただし、**記録のハッシュに入る名前入りの識別子**は、旧綴りのまま**永久に固定**する
(Human 決定 2026-12-18)。

## なぜ
- これらは SHA-256 の入力に混ぜる「区切りタグ」(hash domain tag)で、永続された記録のダイジェストの一部になっている。
  タグを 1 つ変えると、その種類の記録のダイジェストがすべて変わり、保存済みの記録の検証が通らなくなる。
- 分類調査(2026-12-18、約 182 種)の結果、約 68 種は「記録ごとに、どの区切りで作られたかを保持する」構造変更が要り、
  ID・重複排除・UNIQUE 制約に入るものは、切り替えると同じ入力が別の ID になる(二重書き込み・見失い)。event journal(個体の全履歴の連鎖)は、
  行に旧新の印がなく、schema の新設が要る。得られるのは内部の見た目だけで、機能は変わらない。個体の連続性を守る方を優先する。

## 対象(`tests/frozen_hash_tags.txt` が正本。テストで固定)
- `PROJECT-SUZKA:Rnn:…`(R07〜R19)、`PROJECT-SUZKA:event-journal:v1〜v4`、`SUZKA:R07:JOURNAL-ARCHIVE:V1`、`SUZKA:R15:…`
- `suzka-working-memory-item-v1`(WM の item id)、`suzka.r18.target-facts.v1`
- 書き込み側が旧のままの識別子: `suzka.state-wal.*`、`suzka.identity.*/v1`、`suzka.dc.manifest.v1`、`subject_identity_suzka`、`SUZKA_API_CLIENT_V1`、`x-suzka-r18`
- SubjectHistory の subject id: 作成時の `project.name`(本番は `PROJECT-SUZKA`)。保存済みの id は書き換えず、`LEGACY_SUBJECT_IDS` で同じ個体として受け入れる。

## 両読み(すでに入っているもの)
state-WAL の接頭辞、価値・起源のドメイン、R10 較正キー、DC マニフェスト、R15 / R19 の識別子、R18 のヘッダは、新綴り(`hiori.*` / `HIORI_*` / `x-hiori-r18`)も
**受け入れる**。ただし**書き込みは旧のまま**で、切り替える予定はない(切り替えるなら別の設計と承認。保存済みの旧記録を書き換えない二重読みが前提)。

## 新しいタグを作るとき
新しい記録の種類のタグは、新しい綴り(`PROJECT-HIORI:…`)を使ってよい。`tests/frozen_hash_tags.txt` には載せない(載せるのは旧綴りの凍結分だけ)。
`tests/test_frozen_identifiers.py` が、凍結分の増減と、新綴りの混入(R10 較正キーの受け入れ側 2 件を除く)を検知する。

## 関連
- 分類調査の結果(タグごとの用途・保存先・切り替えの安全度): `docs/frozen-identifiers/`。
- 互換: 旧環境変数 `SUZKA_CONFIG_PATH`、旧データディレクトリ `.suzka` を検出して起動を拒否するガード、`python -m suzka.api.server` の互換の入口(`suzka/` の shim)。
