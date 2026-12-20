# ハッシュドメインタグ分類: r15 / r18 / r19 (hiori/)

対象: `git grep -nE "PROJECT-SUZKA:|\bSUZKA:R[0-9]" -- hiori/r15 hiori/r18 hiori/r19` の全ヒット + 同スコープで正規表現に掛からない旧綴りタグ1件 (`hiori/r18/facts.py:40` の `suzka.r18.target-facts.v1`)。
コードを読んで判定した。判定できなかった点は「不明」と明記した。

## サマリ

異なるタグ(定数)の総数: **59** (r15=25, r18=18, r19=16)。r18 の approve.js (JS) に python と同文字列の複製が4つあるが、同じ定数として数え、表では該当行に [JS] と付けた。

主分類 (1タグ1分類、複合は主たる側):

| 区分 | r15 | r18 | r19 | 計 |
|---|---|---|---|---|
| I+C (ID/キー かつ 他ダイジェストの入力) | 3 | 9 | 5 | 17 |
| I (ID/キー) | 3 | 0 | 2 | 5 |
| V+C | 6 | 6 | 2 | 14 |
| V | 1 (RELATIONSHIP-PROJECTION。再計算比較コード自体は無く保存のみ) | 1 (CONFIRMATION-CODE) | 4 | 6 |
| C | 0 | 1 (target-facts) | 1 (EVENT-REF) | 2 |
| E | 12 | 1 | 2 | 15 |

反転安全度:

| 安全度 | r15 | r18 | r19 | 計 |
|---|---|---|---|---|
| S (両タグ検証のみで可) | 5 | 7 | 7 | 19 |
| A (旧IDも計算/エイリアスが必要) | 2 | 5 | 7 | 14 |
| X (明示的バージョニング/移行設計が必要) | 6 | 5 | 0 | 11 |
| N (対応不要: E) | 12 | 1 | 2 | 15 |

## 全タグに共通する構造上の重要事項 (S 判定の前提条件)

1. **ID/ダイジェストが「プロパティ」として毎回再計算される。** r18/r19 の `intent_id`, `intent_digest`, `challenge_digest`, `claim_id`, `claim_digest`, `outcome_digest`, `wakeup_id`, `message_id` 等は、保存済みボディから property で再計算される。`from_json` は `canonical_bytes() != payload` なら拒否する。したがって、タグを反転すると **旧レコードの from_json 自体が失敗する**。デュアルリードは「各レコードでどちらのタグが保存値を再現するかを試す」処理を from_json に入れ、その結果(世代)をインスタンスに保持し、以降の property はその世代で計算する必要がある。ここでの S は「その世代保持が実装される」ことを前提とする。
2. **保存値と再計算値の比較箇所が多い。** 例: `target._bind` は challenge/claim の保存された (intent_id, intent_digest) と intent の再計算値を比較する。`ledger.py` は `record.intent_digest != intent.intent_digest` を比較する。`verifier.py:130,189` は `payload_digest(artifact.payload)` と保存済み `forward.payload_digest` を比較する。世代を保持しないと旧レコード同士の比較が壊れる。
3. **R18 のダイジェストは R16 の証拠指紋 → R19 の wakeup_id に流れ込む。** `r16/successor_policy.py:684 evidence_fingerprint()` は ledger refs (intent/challenge/claim/outcome のダイジェスト) を含む body をハッシュする(`as_of` と `predecessor` だけ除外)。R19 の `wakeup_id` と `logical_cycle_id` はこの指紋を入力に持つ。よって R18 タグの反転で参照ダイジェストが再計算値に変わると、同じ論理状況でも指紋と wakeup_id が変わる。R16 側のコードは今回のスコープ外のため、この連鎖は R16 の `ledger_refs`/`canonical_value` を読んだ範囲での推測である(要確認)。結論としては、旧レコード由来の ref ダイジェストは常に「保存値(旧タグ)」を使い、再計算値を使ってはならない。
4. **ライブキー(重複排除)は文字列にハッシュ値を埋める。** `r16/history_records.py` の `claim:{operation_key}`, `operation:{inc}:{op}`, `group:{inc}:{group}:DIR`, `wake:{wakeup_id}`, `cycle:{inc}:{logical_cycle_id}`, `outbox:{message_id}`, `challenge-end:{challenge_digest}` など。反転後に新タグで計算したキーは旧キーと衝突しないので、同一論理入力の二重処理(二重効果・二重通知・二重Wake)をすり抜ける。

## 分類表

凡例: 場所の「定義」は定数定義行。クラス V/I/C/E、安全度 S/A/X/N。golden = ハードコードされた値/タグをピン留めしているテスト(「なし」は文字列/ハッシュ値のピン留めが無く、テストは定数をインポートして使うか、挙動のみ検証)。

### r15

r15 は「プロセスローカル」の NarrativeSelf/Relationship/SelfModel を持つ。`state_port.py` が root を `canonical_bytes()` で AgentState v10/WAL に export/restore する(復元時 receipts は `()` に戻る)。NarrativeContinuation チェックポイント(`continuity_state.py`)は `root_digest` と episode_id 等を WAL に持つ。

| タグ(定数名: タグ文字列) | file:line | 何をハッシュするか | 永続化先 | クラス | 反転安全度 | golden |
|---|---|---|---|---|---|---|
| (inline) `PROJECT-SUZKA:R15:INTERPRETATION-REVISION:V1` | r15/common.py:515 | `RevisionProof.record_digest` (証明1件の正準JSON) | root JSON 内の `revision_history[].previous_digest` と root の `history_anchor` として次の証明に埋め込まれる (WAL/AgentState v10) | V+C: `validate_history` (common.py:545-554) が `record_digest` を再計算して次の `previous_digest` と比較。連鎖 | S: validate_history と anchor 照合で証明ごとに両タグを試す。新証明の `previous_digest` は旧証明の保存値を使う | なし |
| `RELATIONSHIP_DOMAIN`: `PROJECT-SUZKA:R15:RELATIONSHIP-ROOT:V1` | r15/contracts.py:50 | RelationshipState の `state_digest` (root 全体) | root JSON の `state_digest` (v10 WAL)。receipts の before/result_state_digest はメモリのみ | V+C: `check_root_digest` で再計算比較。復元後も `canonical_value()` が再計算して出力する | X: 復元した旧 root を再 export すると新タグの digest で出る (中身が同じなのに digest が変わる)。「再 export しても旧タグを保つ」か「全比較を両タグ許容」にする設計が要る | test_r15_u1_contracts.py (定数をインポートして root の checksum を再構成; 文字列は直書きしていない) |
| `NARRATIVE_DOMAIN`: `PROJECT-SUZKA:R15:NARRATIVE-ROOT:V1` | r15/contracts.py:51 | NarrativeSelfState の `state_digest` | 同上。加えて継続チェックポイント `root_digest` (continuity_state.py:166, WAL `narrative_admission_checkpoint`) | V+C: continuity_state.py:268 が `self.root_digest != root.canonical_value()["state_digest"]` を再計算比較し、不一致は `ContinuityInvalid` | X: 同上。チェックポイントの保存値と復元 root の再計算値が不一致になり、復元が拒否される | なし (r15 テストは定数 import) |
| `SELF_MODEL_DOMAIN`: `PROJECT-SUZKA:R15:SELF-MODEL-ROOT:V1` | r15/contracts.py:52 | SelfModelState の `state_digest` | 同上。さらに SelfModel の初回 `RevisionProof.before_digest` は空 root の `state_digest` を保存 (self_model_system.py:518) し、`_is_closed_admitted_attempt` (:384) が空 root の再計算値と比較する | V+C | X: 保存した before_digest と再計算した空 root digest が不一致になり、旧 root が positive view と認識されなくなる (fail-closed の HOLD)。両タグ許容が要る | test_r15_u1_contracts.py:487,494,501 (定数 import) |
| (inline) `PROJECT-SUZKA:R15:SEMANTIC-CLAIM:V1` | r15/contracts.py:139 | `ClaimMeaning.statement_id` (NarrativeClaim/SelfClaim の statement_id) | root JSON の claims[].interpretation.statement_id (並び順キー、RevisionProof.target_id)。本番に claims を生成するコードは無し (bounds.py のフィクスチャのみ) | I(+V): `NarrativeClaim`/`SelfClaim` の検証 (contracts.py:420, 561) が `meaning.statement_id(...)` を再計算して保存値と比較 | A: 検証は両タグ許容、同じ意味の claim を新タグで再発行すると別IDになる(重複 claim)。現状プロデューサ無しなので実害は将来 | なし (bounds.py は容量フィクスチャ、値のピン留めは無し) |
| `_REQUEST_DOMAIN`: `PROJECT-SUZKA:R15:U3:BOUNDARY-REVIEW:V1` | r15/narrative_self_system.py:61 | availability_review の request_digest | `self._receipts` (メモリ)。restore で `()` に戻る (:463) | E | N | なし |
| `_RECEIPT_DOMAIN`: `PROJECT-SUZKA:R15:U3:BOUNDARY-RECEIPT:V1` | r15/narrative_self_system.py:62 | receipt_digest (receipt 連鎖 `previous_receipt_digest`) | メモリのみ (プロセス内連鎖) | E (プロセス内 C のみ) | N | なし |
| `_NARRATIVE_EPISODE_DOMAIN`: `PROJECT-SUZKA:R15:P1BA:EPISODE:V1` | r15/narrative_self_system.py:291 | `_source_episode_id(scope, stage)` = NarrativeEpisode.episode_id、リンク `NarrativeLink(EPISODE, S1 の id)`、RevisionProof.target_id (stage=TARGET) | root JSON の episodes[].episode_id、links、proof.target_id (WAL)。継続チェックポイントは scope を保持 | I+C: private_projection.py:136,145 が `derive_episode` で再導出した episode と保存 episode を `_source_episode_digest` で全体比較。`_require_stored` (narrative_self_system.py:629) も同様。不一致は `ContinuityInvalid` (HOLD) | X: 旧 S1 を新タグで再導出すると別 episode_id になり復元が HOLD。S2 の link は S1 の id を指すので、1つの root 内で世代が混ざる。root ごとに世代を固定する設計が必要 | なし |
| `_NARRATIVE_CHANGE_DOMAIN`: `PROJECT-SUZKA:R15:P1BA:REVISION:V1` | r15/narrative_self_system.py:292 | `_source_episode_digest(episode)`。RevisionProof の before_digest/after_digest | root JSON の proof.before_digest/after_digest | V+C: 上と同じ再導出比較 (private_projection.py:136,145; narrative_self_system.py:568-572,629) | X: EPISODE と一体で扱う (episode 全体を再計算比較するため) | なし |
| `_OPTION_DOMAIN`: `SUZKA:R15:P1BA:SOURCE-REFERENT:V1\x00` (注: `PROJECT-` 接頭辞が無く、終端が `\x00`) | r15/qualified_proposal.py:71 | `scoped_option_key(scope, option)` = episode.interpretation.statement_id (A/B/UNKNOWN の選択肢ID) | root JSON の episodes[].interpretation.statement_id (WAL) | I+C: `restore_scoped_option` (:158-167) が A/B/UNKNOWN の3通りを再計算して保存 statement_id と照合。一致が1件でなければ `QualifiedProposalUnavailable` (continuity_state.py:~219)。root digest にも入る | X: EPISODE/REVISION と同じ世代固定が必要。新旧両方の3通りを試すと解決はできるが、episode 間の整合 (同一 root は同一世代) の設計が要る。移行時は接頭辞が2種類あることに注意 | test_r15_p1b_positive.py:349-354, test_r15_p1bb_failures.py:26,512 (関数経由。文字列/値はピン留めせず) |
| `_IDENTITY_DOMAIN`: `PROJECT-SUZKA:R15:U2:OPAQUE-RELATIONSHIP:V1` | r15/relationship_system.py:53 | `relationship_id` = hash(interlocutor_key) | root JSON の records[].relationship_id (並び順キー、proof.target_id)。AXIS の入力 | I+C: ただし既存 record の検索は `interlocutor_key` 一致 (:437) で ID の再計算は無い。保存値は不透明IDとして使われるのみ | S: 新規 record だけ新タグ。旧 record は保存値のまま。注: 将来 ID 再計算で検索する実装に変えると A | なし |
| `_AXIS_DOMAIN`: `PROJECT-SUZKA:R15:U2:RELATIONSHIP-AXIS:V1` | r15/relationship_system.py:54 | 各 axis の `statement_id` = hash(relationship_id, axis) | root JSON の axes[].interpretation.statement_id (重複チェックのみ contracts.py:224) | I: 再計算比較コードなし (保存のみ) | S | なし |
| `_PROJECTION_DOMAIN`: `PROJECT-SUZKA:R15:U2:RELATIONSHIP-PROJECTION:V1` | r15/relationship_system.py:55 | `_projection_digest(revision, records)` = RevisionProof.before/after_digest | root JSON の proof.before_digest/after_digest | V(保存のみ。復元時に再計算して比較するコードは見つからなかった)。proof の record_digest 経由で C | S | なし |
| `_R09_PROJECTION_DOMAIN`: `PROJECT-SUZKA:R15:U2:SELECTED-R09:V1` | r15/relationship_system.py:56 | receipt.context_digest (R09 選択射影) | receipts (メモリ、restore で破棄) | E | N | なし |
| `_R09_AUTHORITY_DOMAIN`: `PROJECT-SUZKA:R15:U2:R09-AUTHORITY:V1` | r15/relationship_system.py:57 | R09 registry 全体の digest | `_last_registry_digest` (メモリ) | E | N | なし |
| `_REQUEST_DOMAIN`: `PROJECT-SUZKA:R15:U2:OBSERVE-REQUEST:V1` | r15/relationship_system.py:58 | observe の request_digest (同一 event の再送比較) | receipts (メモリ) | E | N | なし |
| `_RECEIPT_DOMAIN`: `PROJECT-SUZKA:R15:U2:OBSERVATION-RECEIPT:V1` | r15/relationship_system.py:59 | receipt_digest (receipt 連鎖) | メモリのみ | E (プロセス内 C のみ) | N | なし |
| `_REQUEST_DOMAIN`: `PROJECT-SUZKA:R15:U4:BOUNDARY-REVIEW:V1` | r15/self_model_system.py:51 | request_digest | receipts (メモリ。:430 で restore 時に破棄) | E | N | なし |
| `_RECEIPT_DOMAIN`: `PROJECT-SUZKA:R15:U4:BOUNDARY-RECEIPT:V1` | r15/self_model_system.py:52 | receipt_digest (連鎖) | メモリ | E | N | なし |
| `_ATTEMPT_STATEMENT_DOMAIN`: `PROJECT-SUZKA:R15:U4:OBSERVED-ATTEMPT:V1` | r15/self_model_system.py:53 | 試行 claim の `statement_id` = hash(TASK_CLASS, experience 参照) | root JSON の capabilities[].attempted.statement_id (WAL) | I(+V): `_is_closed_admitted_attempt` (:365-367) が再計算して保存値と比較。不一致なら positive view にならない | A: 検証は両タグ許容。新規採用時に旧IDを持つ root があるかの照合 (:484-490) も両タグで行う | なし (test_r15_u4* は挙動検証) |
| `_ATTEMPT_CAPABILITY_DOMAIN`: `PROJECT-SUZKA:R15:U4:ATTEMPT-CHANGE:V1` | r15/self_model_system.py:54 | capability の digest = proof.after_digest | root JSON の proof.after_digest | V+C: :386 が再計算して保存 `after_digest` と比較 | S (両タグ許容) | なし |
| (inline) `PROJECT-SUZKA:R15:EVENT-CONTEXT-PROJECTION:V1` | r15/stance.py:179 | `context_projection_checksum` (SourceWitness.source_digest) | InteractionStance はメモリのみ。stance.py 冒頭に「永続化ポートなし」と明記。state_port から live で生成 (:259) | E (呼び出し側が保存しないことは今回のスコープでは未確認) | N | なし |
| (inline) `PROJECT-SUZKA:R15:EVENT-GLOBAL-EMOTION-PROJECTION:V1` | r15/stance.py:189 | `emotion_projection_checksum` | 同上 | E | N | なし |
| (inline) `PROJECT-SUZKA:R15:LIVE-R09:V1` | r15/state_port.py:248 | live stance 用の context root digest (SourceWitness.root_digest) | メモリ (stance) | E | N | なし |
| (inline) `PROJECT-SUZKA:R15:LIVE-R10:V1` | r15/state_port.py:254 | live stance 用の emotion root digest | メモリ (stance) | E | N | なし |

### r18

永続化は2系統。(1) SubjectHistory SQLite (`r16/history_records.py`, `history_schema_v*`): `action_intents`(record_id=intent_id, record_digest=intent_digest, operation_key, obligation_group_key), `policy_verdicts`(record_id=verdict_digest), `approval_challenges`(record_id=challenge_digest), `approval_expirations`, `approval_nonce_consumptions`, `execution_claims`(record_id=claim_id), `verified_outcomes`(PK=verified_outcome_id+revision)、および重複排除のライブキー。(2) target SQLite (`r18/target.py`): `target_operations`(operation_key PK, obligation_group_key, payload_digest, UNIQUE(group, direction)), `target_artifacts`(obligation_group_key PK)。

| タグ(定数名: タグ文字列) | file:line | 何をハッシュするか | 永続化先 | クラス | 反転安全度 | golden |
|---|---|---|---|---|---|---|
| `_GROUP_DOMAIN`: `PROJECT-SUZKA:R18:OBLIGATION-GROUP:V1` | r18/contracts.py:64 (使用 :255) | `obligation_group_key(subject, 内容digest, scope, namespace)` = 義務グループキー | target: `target_operations.obligation_group_key`, `target_artifacts` PK, UNIQUE(group,direction)。history: `action_intents.obligation_group_key`、ライブキー `group:{inc}:{key}:DIR`。毎回の issuance で入力から再計算 (obligation.py:104) | I+C: 再計算した値で「同じ義務」を判定する。operation_key の入力 | X: 反転すると同一リクエストが別グループになり、target の UNIQUE をすり抜けて **効果が二重に書かれる** 恐れ。target(物理UNIQUE)・ledger・ライブキーの全部で旧キー照合が要る。凍結が妥当 | なし |
| `_OPERATION_DOMAIN`: `PROJECT-SUZKA:R18:OPERATION-KEY:V1` | r18/contracts.py:65 (使用 :277) | `operation_key(group_key, direction)` = forward/inverse の操作キー | target: `target_operations.operation_key` PK。history: intents/challenges/claims/outcomes の `operation_key`、ライブキー `claim:{op}`, `operation:{inc}:{op}`。再計算箇所: ledger.py:191-192, facts.py:124, sweep.py:186, target.py:714,823, r16/decision_issuer.py:964、contracts.py:549,697,701 | I+C: 再計算して保存済みキーと比較・突合 | X: 同上。FENCED キーの再発行防止 (#380) が壊れる | なし |
| `_ARTIFACT_DOMAIN`: `PROJECT-SUZKA:R18:REVIEW-ARTIFACT:V1` [JS] | r18/contracts.py:66 (使用 :445 `payload_digest`)。JS approve.js:12 | review artifact の payload_digest (`sha256(tag + payload)`) | challenge.payload_digest (history)、`target_operations.payload_digest` (target)、R17 forecast の predicted_payload_digest、outcome.observed_payload_digest。`intent.payload_digest` はプロパティ | V+C: 再計算比較が少なくとも6箇所 (target.py:756,880; verifier.py:130,189; policy_owner.py:798; r17 forecast)。challenge/outcome ダイジェストに埋め込まれる | S: ただし検証箇所を全て両タグ化すること。漏れると、旧 effect が「foreign (UNAUTHORIZED_EFFECT)」と誤分類される (verifier.py:130-131)、inverse の CAS が拒否される (target.py:880) | test_r18_ip13_contracts.py:266 (タグ文字列そのものをピン留め) / test_r18_ip17c_api.py:301 (JS と Python の定数一致) |
| `_INTENT_ID_DOMAIN`: `PROJECT-SUZKA:R18:INTENT-ID:V1` | r18/contracts.py:67 (使用 :593) | `intent_id` = `intent-` + hash(ボディ) | `action_intents.record_id` PK、全ての後続レコードの intent_id、ledger の ref id、承認ページのURLパス (`/api/r18/approvals/{intent_id}/...`)。既存 intent の検索は decision_id (intent_issuer.py:372) で ID 再計算ではない | I+C: ただし ID はプロパティとして毎回再計算され、`from_json` が正準性を再検証 | A: from_json を両タグ許容にし、世代を保持。旧 intent の再計算IDを使うと保存IDと不一致になる | なし |
| `_INTENT_DOMAIN`: `PROJECT-SUZKA:R18:INTENT:V1` [JS] | r18/contracts.py:68 (使用 :597)。JS approve.js:11 | `intent_digest` | `action_intents.record_digest`。challenge/verdict/claim の intent_digest にコピー。ledger の PolicyRef digest、R16 証拠指紋 | V+C: ledger.py (`record.intent_digest != intent.intent_digest`)、target._bind、ブラウザ JS (`same("intent_digest", ...)`) が再計算比較 | S: 世代保持が前提 (共通事項1,2)。JS は両ドメインを試す必要あり | test_r18_ip17c_api.py:300 (JS 一致) |
| `_INVERSE_ID_DOMAIN`: `PROJECT-SUZKA:R18:INVERSE-INTENT-ID:V1` | r18/contracts.py:69 (使用 :725) | inverse の `intent_id` | `action_intents.record_id` (direction=INVERSE) | I+C: INTENT-ID と同様 | A | なし |
| `_INVERSE_DOMAIN`: `PROJECT-SUZKA:R18:INVERSE-INTENT:V1` | r18/contracts.py:70 (使用 :729) | inverse の `intent_digest` | `action_intents.record_digest`、inverse challenge/claim にコピー | V+C | S | なし |
| `_POLICY_DOMAIN`: `PROJECT-SUZKA:R18:POLICY-VERDICT:V1` | r18/contracts.py:71 (使用 :856) | `verdict_digest` (これ自体が record_id でもある) | `policy_verdicts.record_id` = `record_digest`。ledger の ref id/digest (ledger.py:`_stage_ref`)。ライブキー `verdict:{intent_id}` は intent_id ベースで digest ではない | V+C。ID 兼用だが入力からの再計算で検索する箇所は見つからなかった | S | なし |
| `_CHALLENGE_DOMAIN`: `PROJECT-SUZKA:R18:APPROVAL-CHALLENGE:V1` [JS] | r18/contracts.py:72 (使用 :1071)。JS approve.js:9 | `challenge_digest` | `approval_challenges.record_id`, `approval_expirations.record_id`, `approval_nonce_consumptions.challenge_digest`, `execution_claims.challenge_digest`、ライブキー `challenge-end:{digest}`、ledger ref。承認ページが表示する "Challenge digest" | I+C: 保存済み expiry/claim の `challenge_digest` と challenge の再計算値の集合照合 (ledger.py:337-349; approval_owner.py:662-663,1194-1195,1267-1275; executor.py:236; target.py:917) | A: 世代保持が必要。照合が壊れると expired/consumed 判定が外れ、**使用済み/失効済み challenge が live に見える**恐れ。ただし challenge は boot_id 拘束で最大15分 | test_r18_ip17c_api.py:298 (JS 一致) |
| `_CODE_DOMAIN`: `PROJECT-SUZKA:R18:CONFIRMATION-CODE:V1` [JS] | r18/contracts.py:73 (使用 :1078)。JS approve.js:10 | 確認コード = base32(sha256(tag + challenge_digest))[:8]。オペレータが画面で見て入力する値 | 保存しない (challenge から毎回導出)。表示: ブラウザ JS が再計算 + サーバーが `hmac.compare_digest` で比較 (approval_owner.py:921,1199,1263) | V: 派生値の比較。オペレータ可視 | S: challenge は `boot_id` (プロセス起動ごとの uuid4、approval_owner.py:432) と15分TTLに拘束され、再起動を跨げないため、**保留中承認が反転で無効になるのは再起動時 (どのみち失効) のみ**。ただしブラウザにキャッシュされた旧 approve.js と新サーバーの組合せは「differs」で ABORT (安全側。承認不可になるだけ)。コードは challenge_digest の世代と同じ世代のタグで導出すること | test_r18_ip17c_api.py:299 (JS 一致) |
| `_CLAIM_ID_DOMAIN`: `PROJECT-SUZKA:R18:CLAIM-ID:V1` | r18/contracts.py:74 (使用 :1236) | `claim_id` | `execution_claims.record_id`, `approval_nonce_consumptions.claim_id`、ledger の claim ref、承認成功表示 (approve.js `claim_id`) | I+C: プロパティ再計算 + `from_json` 検証。`prior_claim_ref` (ledger.py:`row.get("record_id") != claim.claim_id`) が保存行と再計算を比較 | A | なし |
| `_CLAIM_DOMAIN`: `PROJECT-SUZKA:R18:CLAIM:V1` | r18/contracts.py:75 (使用 :1240) | `claim_digest` | `execution_claims.record_digest`、receipt/R16 cycle の claim_digest | V+C (ledger.py:`row.get("record_digest") != claim.claim_digest` で再計算比較) | S | なし |
| `_RECEIPT_DOMAIN`: `PROJECT-SUZKA:R18:EXECUTION-RECEIPT:V1` | r18/contracts.py:76 (使用 :1382) | `ExecutionReceiptV1.receipt_digest` | 永続化されない (history_records に Receipt 用 RecordKind なし)。receipt_digest を使う r18 コードも無い (r16 の receipt_digest は別物) | E | N | なし |
| `_OUTCOME_ID_DOMAIN`: `PROJECT-SUZKA:R18:OUTCOME-ID:V1` | r18/contracts.py:77 (使用 :1529) | `verified_outcome_id` = hash(direction, operation_key) | `verified_outcomes` PK(id, revision)、`outcome_assessments`、R17 feedback、ライブキー `assessment:{id}:{rev}`、ledger の outcome ref | I+C: r17/feedback_owner.py:196,430-445,608,829-840 が保存 ID と再計算 ID を比較 | A | なし |
| `_OUTCOME_DOMAIN`: `PROJECT-SUZKA:R18:OUTCOME:V1` | r18/contracts.py:78 (使用 :1535) | `outcome_digest` | `verified_outcomes.record_digest`、R17 assessment、R19 Wake の origin_refs (Outcome ref) | V+C (feedback_owner.py:614 `outcome.outcome_digest != assessment.outcome_digest`) | S | なし |
| `_TEXT_DOMAIN`: `PROJECT-SUZKA:R18:OBLIGATION-TEXT:V1` | r18/obligation.py:47 (使用 :97) | `experience_content_digest` = HMAC-SHA256(obligation.key, tag + {context_id, 正規化テキスト}) | 直接は保存されない。group_key の入力として毎回再計算 | I+C (GROUP の入力) | X: GROUP と同じ理由 (HMAC秘密鍵ごと再計算するため旧キー計算は可能だが、target の UNIQUE が絡む) | なし |
| `_SCOPE_DOMAIN`: `PROJECT-SUZKA:R18:OBLIGATION-SCOPE:V1` | r18/obligation.py:48 (使用 :100) | `scope_id` = `scope-` + hash(scope タプル) | 直接は保存されない。group_key の入力 | I+C | X | なし |
| `_DOMAIN`: `suzka.r18.target-facts.v1\x00` (注: 小文字、`PROJECT-SUZKA:` 形式ではなく grep に掛からない) | r18/facts.py:40 (使用 :150, :175) | target facts の PolicyRef digest (`r18-target-fence/effect/blocked`) | Decision の ledger refs として R16 の Decision に保存され、証拠指紋にも入る。`target_blocked_ref` は「no churn」を目的に定数 | C(+V): 毎回再計算し、保存済み Decision の head/refs と比較される (R16 の head 比較)。この比較コードは R16 側で未確認 | X: 保存済み Decision の ref digest と新タグ再計算値が一致しなくなり、**Decision の再発行 (churn)** と R19 wakeup_id 変化の恐れ。適用範囲は target 事実が出た義務のみ (狭い) | なし (tests/test_r18_ip18b_policy.py に固定ハッシュはあるが SuccessorPolicy 表のハッシュで本タグとは無関係) |

### r19

永続化: SubjectHistory SQLite の `wakeups`, `wake_claims`, `wake_attempt_outcomes`, `wake_terminals`, `outbox_messages`, `outbox_acks`, `logical_cycle_resolutions` と、重複排除のライブキー (`wake:`, `wake-cause:`, `wake-attempt:`, `attempt-end:`, `cycle:`, `outbox:`, `ack:`)。

| タグ(定数名: タグ文字列) | file:line | 何をハッシュするか | 永続化先 | クラス | 反転安全度 | golden |
|---|---|---|---|---|---|---|
| `_WAKEUP_DOMAIN`: `PROJECT-SUZKA:R19:WAKEUP-ID:V1` | r19/contracts.py:104 (使用 :323) | `wakeup_id` = `wakeup-` + hash(incarnation, goal, kind, evidence_fingerprint) | `wakeups.record_id` PK、ライブキー `wake:{id}`、claim/terminal の wakeup_id。materializer.py:688-690 が入力から再計算して保存済み `wake.wakeup_id` と比較・`wake:` キー確認 (同一証拠の Wake を重複させない) | I+C | A: 旧IDも計算して照合しないと、同一指紋の Wake が二重に作られる。なお `wake-cause:{inc}:{cause_event_id}` キーが同一原因イベントの二重 Wake は防ぐ | なし |
| `_CYCLE_DOMAIN`: `PROJECT-SUZKA:R19:LOGICAL-CYCLE-ID:V1` | r19/contracts.py:105 (使用 :331) | `logical_cycle_id` (論理サイクルごとの結果は1つ) | `wakeups.logical_cycle_id`, `logical_cycle_resolutions`, ライブキー `cycle:{inc}:{id}` (Wake terminal と cycle closure が同じキーを予約)。outbox message の `source_id` | I+C | A: 旧IDでの `cycle:` キー照合が要る。漏れると同じサイクルが二重に閉じる (二重 Decision/二重通知) | なし |
| `_WAKE_DOMAIN`: `PROJECT-SUZKA:R19:WAKE:V1` | r19/contracts.py:106 (使用 :620) | `wake_digest` | `wakeups.record_digest`。他レコードに埋め込む箇所は見つからなかった | V | S | なし |
| `_CLAIM_ID_DOMAIN`: `PROJECT-SUZKA:R19:WAKE-CLAIM-ID:V1` | r19/contracts.py:107 (使用 :795) | `claim_id` = `WAKE_CLAIM_ID_PREFIX` + hash | `wake_claims.record_id`、`wake_attempt_outcomes.record_id`、ライブキー `attempt-end:{claim_id}`、R16 cycle resolution の claim_id。scheduler.py:638 等が `entry.outcome_of(claim.claim_id)` で結合 | I+C | A: プロパティ再計算なので世代保持が必要 (旧 claim の再計算 ID が保存 ID と合わなくなり、attempt outcome との結合が切れる) | なし |
| `_CLAIM_DOMAIN`: `PROJECT-SUZKA:R19:WAKE-CLAIM:V1` | r19/contracts.py:108 (使用 :799) | `claim_digest` | `wake_claims.record_digest`。R16 cycle_contracts.py (claim_digest を PlanHold/Resolution/ExistingDecision に保存)、review_owner.py:447,502,560 | V+C | S | なし |
| `_ATTEMPT_DOMAIN`: `PROJECT-SUZKA:R19:WAKE-ATTEMPT:V1` | r19/contracts.py:109 (使用 :889) | `attempt_digest` | `wake_attempt_outcomes.record_digest` | V | S | なし |
| `_TERMINAL_ID_DOMAIN`: `PROJECT-SUZKA:R19:WAKE-TERMINAL-ID:V1` | r19/contracts.py:110 (使用 :1000) | `terminal_id` = `wake-terminal-` + hash(wakeup_id) | `wake_terminals.record_id`、outbox message の `source_id` (CYCLE_FAILED)。outbox_owner.py:288 が `terminal.terminal_id != message.source_id` を再計算比較 | I+C | A | なし |
| `_TERMINAL_DOMAIN`: `PROJECT-SUZKA:R19:WAKE-TERMINAL:V1` | r19/contracts.py:111 (使用 :1004) | `terminal_digest` | `wake_terminals.record_digest`。outbox の `result_digest` として保存され、**dedupe_key の入力**になる。outbox_owner.py:289 が再計算比較 | V+C | A: 世代保持しないと dedupe_key/メッセージ照合が崩れる (OUTBOX-DEDUPE と連動) | なし |
| `_DEDUPE_DOMAIN`: `PROJECT-SUZKA:R19:OUTBOX-DEDUPE:V1` | r19/contracts.py:112 (使用 :1185) | `dedupe_key` = hash(context, incarnation, result_digest, source_id, template) | outbox メッセージ JSON の `dedupe_key` (outbox_messages)。message_id の入力 | I: 再スキャンごとに入力から再計算 (inbox.py:610 `identity.message_id in adopted_ids`) | A: 旧キーでも「採用済みか」を照合しないと、**同じ通知が二重に Outbox に入る** | なし |
| `_MESSAGE_ID_DOMAIN`: `PROJECT-SUZKA:R19:OUTBOX-MESSAGE-ID:V1` | r19/contracts.py:113 (使用 :1197) | `message_id` = `outbox-` + hash(dedupe_key) | `outbox_messages.record_id`、ライブキー `outbox:{id}` と `ack:{id}`。**クライアントに見える ID**(Inbox API が返し、クライアントが ACK で送り返す。inbox.py の is_message_id は64桁hex形式を要求) | I+C | A: 既発行メッセージのACKは保存IDで引けるので継続可。再スキャンの重複判定は旧IDも計算する。`is_message_id` の形式検査は新旧とも同形式 | なし |
| `_MESSAGE_DOMAIN`: `PROJECT-SUZKA:R19:OUTBOX-MESSAGE:V1` | r19/contracts.py:114 (使用 :1215) | `message_digest` | `outbox_messages.record_digest` | V | S | なし |
| `_ACK_ID_DOMAIN`: `PROJECT-SUZKA:R19:INBOX-ACK-ID:V1` | r19/contracts.py:115 (使用 :1308) | `ack_id` = `inbox-ack-` + hash(message_id) | `outbox_acks.record_id`。ACK の一意性は `ack:{message_id}` キー (生の message_id) で担保され、ack_id の再計算で引く箇所は見つからなかった | I (再計算検索なし) | S | なし |
| `_ACK_DOMAIN`: `PROJECT-SUZKA:R19:INBOX-ACK:V1` | r19/contracts.py:116 (使用 :1312) | `ack_digest` | `outbox_acks.record_digest` | V | S | なし |
| `_REPLY_ID_DOMAIN`: `PROJECT-SUZKA:R19:INBOX-REPLY-ID:V1` | r19/contracts.py:117 (使用 :1404) | `reply_id` = hash(message_id, received_event_id) (「同じ event の再生で2つ目の返信を作らない」) | `InboxReplyV1` は contracts.py と `__init__.py` 以外から参照されず、永続化も history_records の decoder にも無い (本番未配線) | E (未配線。将来配線されたら I) | N | なし |
| `_REPLY_DOMAIN`: `PROJECT-SUZKA:R19:INBOX-REPLY:V1` | r19/contracts.py:118 (使用 :1410) | `reply_digest` | 同上 (未配線) | E | N | なし |
| `_EVENT_REF_DOMAIN`: `PROJECT-SUZKA:R19:WAKE-EVENT-REF:V1` | r19/materializer.py:155 (使用 :1075) | 自己起源 Wake の `origin_refs` の EVENT ref の digest = hash([experience_event_id, sequence]) | Wake JSON の `origin_refs[].digest` (wakeups.record_bytes)。それ以降に再計算して比較するコードは tree 内に見つからなかった | C: wake_digest の入力になるのみ | S | なし |

## 要人間判断 / リスク

1. **GROUP / OPERATION-KEY / OBLIGATION-TEXT / OBLIGATION-SCOPE (r18) は反転しない (凍結) ことを推奨。** target SQLite の UNIQUE(operation_key)・UNIQUE(group, direction)・`target_artifacts` PK は物理的な一意制約で、反転すると同一リクエストが別キーとなり二重効果を許す。やる場合は target 側・ledger・ライブキー・facts/sweep の全比較で新旧2通りのキーを引く設計(A 以上)が必要。決定: 凍結 / 二重キー照合のどちらか。
2. **r15 の root タグ3つ (RELATIONSHIP/NARRATIVE/SELF-MODEL-ROOT) は「復元した旧 root を再 export したときに digest が変わる」問題がある。** `canonical_value()` は常に現行タグで `state_digest` を再計算する。継続チェックポイントの `root_digest` 比較 (continuity_state.py:268) と SelfModel の `before_digest` 比較 (self_model_system.py:384) が崩れる。決定: root ごとに世代フィールドを持つか、`canonical_value()` が保存世代を保つか、root 系は凍結か。
3. **r15 の P1BA 系 (EPISODE / REVISION / SOURCE-REFERENT) は同一 root 内で世代が混ざると再導出比較に失敗し HOLD になる。** S1 を旧、S2 を新で作ると S2 の link が存在しない新IDを指す。3つを同時に root 単位の世代として扱う必要がある。SOURCE-REFERENT だけ `PROJECT-` 接頭辞が無く終端が `\x00` (他は `\0`、バイトとしては同じ)。置換規則を接頭辞2種に対応させること。
4. **世代保持の実装が全 S/A 判定の前提 (共通事項1)。** r18/r19 の ID・ダイジェストは property で毎回再計算され、`from_json` が正準性を要求する。「各レコードを両タグで試し、当たったタグを保持し、以降のプロパティもその世代で計算する」基盤を最初に作らないと、1タグ反転しただけで旧レコードが読めなくなる。基盤の置き場所 (r16 の共通 codec か各 contracts か) の判断が要る。
5. **承認フロー (r18) の保留中承認: 実害は小さいが JS が要注意。** challenge は `boot_id` (プロセス起動ごとの uuid4) とTTL15分に拘束されており、再起動を跨げない。したがって反転デプロイ(=再起動)で失効するのは元々失効するものだけ。ただし approve.js (ブラウザ側) は CHALLENGE/CODE/INTENT/ARTIFACT の4ドメインを自前で持ち、不一致なら ABORT する (安全側)。JS も両ドメイン対応にし、キャッシュ (`Cache-Control: no-store` はAPIのみ。静的JSのキャッシュ挙動は未確認) を確認すること。確認コードの導出世代は challenge_digest の世代と必ず揃えること。tests/test_r18_ip17c_api.py:298-305 は JS と Python のドメイン文字列の一致をピン留めしているので、デュアル化時にテストの書き換えが必要。
6. **REVIEW-ARTIFACT (payload digest) の検証箇所が6箇所以上に散在 (target.py:756,880 / verifier.py:130,189 / policy_owner.py:798 / R17 forecast)。** 漏れると旧 effect が「foreign (UNAUTHORIZED_EFFECT)」と誤分類され、inverse (取り消し) の CAS が拒否される。test_r18_ip13_contracts.py:266 はタグ文字列そのものをピン留めしている (唯一の文字列直書き golden)。
7. **facts.py の `suzka.r18.target-facts.v1\x00` は grep の対象外の旧綴り。** 命名規則も違う (小文字・ドット区切り)。新綴りの決め方 (`hiori.r18...` か `PROJECT-HIORI:R18:...` か) の判断が要る。Decision の ref として R16 に保存され、R19 の wakeup_id にも波及し得るため X とした。ただし範囲は target 事実が出た義務のみ。R16 側の比較コードは今回のスコープ外のため未確認。
8. **R18 → R16 → R19 の連鎖 (共通事項3) は未確認の推測を含む。** R16 の `evidence_fingerprint` が R18 の ref ダイジェストを含むことは `canonical_value()` から推測したが、R16 のコードは読み切っていない。R16 担当の分析結果と突き合わせること。
9. **R19 の outbox 重複排除 (DEDUPE / MESSAGE-ID / TERMINAL digest) は、反転後の再スキャンで二重通知になり得る。** クライアントに見える `message_id` が2系統になる。旧IDの ACK は保存IDで引けるが、新旧が混在するクライアント側の扱いは Inbox API (inbox_api.py) 側の確認が必要 (未確認)。
10. **r15 の E 判定の根拠は「コード上の保存箇所が無い」こと。** stance 系 (EVENT-CONTEXT-PROJECTION 等) は stance.py の docstring (永続化ポート無し) と state_port の live 生成に依拠する。呼び出し側が後で保存する将来実装は未確認なので、永続化が追加されたらクラス再判定が要る。
11. **golden test の状況:** タグ文字列/値を直接ピン留めしているのは test_r18_ip13_contracts.py:266 (REVIEW-ARTIFACT) と test_r18_ip17c_api.py:298-305 (JS 4ドメインの一致) のみ。r15/r19 は定数を import するだけでタグ文字列はピン留めされていない。固定ハッシュ値を持つ tests/test_r18_ip17a_policy.py:179-180 と test_r18_ip18b_policy.py:88-92 は SuccessorPolicy の遷移表のハッシュで、本タグとは無関係。ID/ダイジェスト値そのものの golden は見つからなかったので、反転しても既存 golden は上の2テスト以外では落ちない見込み(実行は未実施)。
