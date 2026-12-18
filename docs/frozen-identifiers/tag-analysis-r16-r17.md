# ハッシュドメインタグ分類: hiori/r16 と hiori/r17

対象: `git grep -nE "PROJECT-SUZKA:|\bSUZKA:R[0-9]" -- hiori/r16 hiori/r17` で見つかる 43 個の別個のタグ(定数)。
末尾の `\0` は省略して書く。調査はコードを読んだだけで、実行はしていない。

## サマリ

分類(使われ方)。
| 区分 | 数 | 該当 |
|---|---|---|
| V (検証のみ) | 9 | RESOLUTION-ID, RESOLUTION, PLAN-HOLD-ID, PLAN-HOLD, ATTESTED-OPERATIONS, ATTESTED-SCOPES, SUBJECT-HISTORY-OPERATION, SUBJECT-HISTORY-POSTCOMMIT, RECORD-OPERATION:V2 |
| V+C | 16 | contracts の 7 個 (PLAN-STEP〜DECISION-RECORD), CYCLE-HOLD(-ID), CYCLE-EXISTING(-ID), COMMITTED-DECISION, R18 APPROVAL-EXPIRATION, R17 の FORECAST / ASSESSMENT / FEEDBACK (digest 側) |
| V+I+C | 1 | SUBJECT-HISTORY-BASELINE |
| I+C | 12 | WAKE-REVIEW-INTENT, REVIEW-LINEAGE-SCOPE, REVIEW-INTENT, CONTEXT-FRAME-REF, CLEARED-RECORD-REF, SUBJECT-HISTORY-INCARNATION, COMMITTED-DECISION-ID, FINGERPRINT V2/V3, R17 の FORECAST-ID / ASSESSMENT-ID / FEEDBACK-ID |
| C のみ | 2 | NO-PREDECESSOR-HORIZON, ISSUER-PLAN |
| E (一時的) | 3 | HOLD-ASSESSMENT, EXPLANATION-PROJECTION, PREVIEW |

反転の安全性。
- S (デュアルリード検証だけで安全): 11 (V の 9 個、および C のみの 2 個。後者は下の注を参照)
- A (旧 ID も計算する必要あり): 5 (WAKE-REVIEW-INTENT, REVIEW-LINEAGE-SCOPE, REVIEW-INTENT, FINGERPRINT V2, V3)
- X (明示的なバージョニングや移行設計が必要): 24
- N (何もしない): 3

内訳: r16 が 37 個、r17 が 6 個。

### 全体に効く構造上の事実(X が多い理由)

1. **ダイジェストが「プロパティ」で、毎回再計算される。** `_Contract.content_digest`、`CommittedDecisionV1.content_digest`、`forecast_id` などは保存された値を読むのではなく、本体から `checksum(domain, body)` で求め直す(`r16/contracts.py:224,230`, `r16/history_codec.py:318,325`, `r17/contracts.py:330-335,597-601,763-767`)。
   さらに `from_json` / `from_value` は「再計算値 == 保存値」と「`canonical_bytes() == payload`」の両方を課す。
   そのため新タグで書く方式にすると、読み込んだオブジェクトに「どのスキームで一致したか」を持たせる必要がある。
   持たせないと、旧レコードの `.content_digest` や `.forecast_id` を参照した瞬間に新タグで再計算されてしまう。
2. **入れ子と連鎖がある。** PlanStep → PlanDAG → PlanCandidate → DecisionRecord → CommittedDecisionV1 は、子の `content_digest` が親の本体に入る。
   さらに `predecessor_digest` は親の `content_digest` を保存する(`history_reader.py:625-626` で検証)。
   ForecastV1 → Assessment → Feedback も子の id / digest を本体に埋め込む。
   同一レコード内では、全部同じスキームで揃っている必要がある。
3. **ポリシー入力とフィンガープリントを通じて ID が戻ってくる。** 以下は sealed policy input (`policy_input_bytes`) に埋め込まれ、`evidence_fingerprint()` → `review_intent_key` → `decision_id` に入る。
   - CONTEXT-FRAME-REF
   - CLEARED-RECORD-REF
   - BASELINE
   - 先行 Decision の `content_digest`
   - R17 の feedback ref
   - R18 の expiry ref (`r18/ledger.py:401`)
   - R17 の forecast ref
   これらは毎サイクル、保存済みレコードから再計算され、sealed 側と比較される (`decision_issuer.py:1163`)。
4. SQL スキーマにタグは入っていない(SQL スキーマのハッシュ検証は別物)。

## 分類表

列: タグ(定数名とタグ文字列) / file:line / 何をハッシュするか / 永続化先 / 区分 / 安全性 / ゴールデンテスト。

### r16/contracts.py (`_Contract` 派生。永続化は CommittedDecisionV1 の本体 JSON 内 `decision.*.content_digest`)

永続化先は共通。`history_decisions.decision_bytes` / `committed_bytes` (BLOB), `history_operations.pending_bytes`, R16_CYCLE_DECISION では `CycleClosureV1` の中。`decision_digest` 列は `sha256(decision_bytes)` でタグなし。

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_domain` PLAN-STEP `PROJECT-SUZKA:R16:PLAN-STEP:V1` | r16/contracts.py:266 | PlanStep の `content_digest` | 上記 BLOB の JSON 内 (PlanDAG.steps の要素) | V+C | X | tests/test_r16_u1_contracts.py (L436,454 にタグのリテラル) |
| `_domain` PLAN-DAG `PROJECT-SUZKA:R16:PLAN-DAG:V1` | r16/contracts.py:318 | PlanDAG の `content_digest` | 同上 (PlanCandidate.plan) | V+C | X | 同上 (L41 `PLAN_DOMAIN`, L147-156 で独立再計算) |
| `_domain` GOAL-EVIDENCE-REF `PROJECT-SUZKA:R16:GOAL-EVIDENCE-REF:V1` | r16/contracts.py:364 | GoalEvidenceRef | 同上 (PlanCandidate.goal) | V+C | X | なし |
| `_domain` VALUE-EVIDENCE-REF `PROJECT-SUZKA:R16:VALUE-EVIDENCE-REF:V1` | r16/contracts.py:390 | ValueEvidenceRef | 同上 (PlanCandidate.value) | V+C | X | なし |
| `_domain` PLAN-CANDIDATE `PROJECT-SUZKA:R16:PLAN-CANDIDATE:V1` | r16/contracts.py:417 | PlanCandidate。`CandidateSelection.candidate_digest` と R17 forecast の `selected_candidate_digest` に複写される | 同上、および `r17` の forecast レコード | V+C | X | なし |
| `_domain` CANDIDATE-SELECTION `PROJECT-SUZKA:R16:CANDIDATE-SELECTION:V1` | r16/contracts.py:456 | CandidateSelection | 同上 (DecisionRecord.selected) | V+C | X | なし |
| `_domain` DECISION-RECORD `PROJECT-SUZKA:R16:DECISION-RECORD:V1` | r16/contracts.py:487 | DecisionRecord の `content_digest` | 同上 (CommittedDecisionV1 本体の `decision`) | V+C | X | tests/test_r16_u1_contracts.py (L42, L347-350, L420-450) |
| `_domain` HOLD-ASSESSMENT `PROJECT-SUZKA:R16:HOLD-ASSESSMENT:V1` | r16/contracts.py:575 | HoldAssessment | 永続化なし。メモリ上の結果値 (`plan_preview.py:719`, `successor_policy.py:774`, `decision_issuer.py:282`)。永続化経路は見つからなかった | E | N | なし |
| `_domain` EXPLANATION-PROJECTION `PROJECT-SUZKA:R16:EXPLANATION-PROJECTION:V1` | r16/contracts.py:618 | ExplanationProjection | 永続化なし。contracts.py 内の `explanation()` 以外に呼び出し元が見当たらない | E | N | tests/test_r16_u1_contracts.py (L43, L405, L422 にタグのリテラル。ゴールデンというより回帰) |

### r16/cycle_contracts.py (R19 Wake サイクルのレシート。永続化先は `logical_cycle_resolutions` と `plan_hold_receipts`)

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_REVIEW_INTENT_DOMAIN` WAKE-REVIEW-INTENT `PROJECT-SUZKA:R16:WAKE-REVIEW-INTENT:V1` | cycle_contracts.py:61 (使用 L240) | Wake 起点の `review_intent_key` (cycle_id、frozen predecessor、policy kind、fingerprint)。docstring に「同じサイクルのリトライは同じ鍵になる」と明記 | Decision 本体、`history_operations.review_intent_key` (UNIQUE スロット)、`logical_cycle_resolutions.review_intent_key`、`decision_id` の入力 | I+C | A | なし |
| `_HOLD_ID_DOMAIN` CYCLE-HOLD-ID `PROJECT-SUZKA:R16:CYCLE-HOLD-ID:V1` | cycle_contracts.py:62 (使用 L338) | HoldReceiptV1 の `hold_id` | `receipt_bytes` BLOB、resolution の `result_id` | V+C | X | なし |
| `_HOLD_DOMAIN` CYCLE-HOLD `PROJECT-SUZKA:R16:CYCLE-HOLD:V1` | cycle_contracts.py:63 (L342) | `hold_digest` | `receipt_bytes`、resolution の `result_digest`、outbox の `result_digest` | V+C | X | なし |
| `_EXISTING_ID_DOMAIN` CYCLE-EXISTING-ID `PROJECT-SUZKA:R16:CYCLE-EXISTING-ID:V1` | cycle_contracts.py:64 (L448) | ExistingDecisionReceiptV1 の `receipt_id` | `receipt_bytes`、`result_id` | V+C | X | なし |
| `_EXISTING_DOMAIN` CYCLE-EXISTING `PROJECT-SUZKA:R16:CYCLE-EXISTING:V1` | cycle_contracts.py:65 (L452) | `receipt_digest` | `receipt_bytes`、`result_digest`、outbox の `result_digest` | V+C | X | なし |
| `_RESOLUTION_ID_DOMAIN` CYCLE-RESOLUTION-ID `PROJECT-SUZKA:R16:CYCLE-RESOLUTION-ID:V1` | cycle_contracts.py:66 (L609) | `resolution_id` = (incarnation, logical_cycle) のみから算出 | `logical_cycle_resolutions.record_id` (PK)。resolution 本体には含まれない。サイクル重複は `UNIQUE(incarnation_id, logical_cycle_id)` でも防がれる | V | S | なし |
| `_RESOLUTION_DOMAIN` CYCLE-RESOLUTION `PROJECT-SUZKA:R16:CYCLE-RESOLUTION:V1` | cycle_contracts.py:67 (L615) | `resolution_digest` | `logical_cycle_resolutions.record_digest`。他に埋め込む箇所は見当たらない | V | S | なし |
| `_PLAN_HOLD_ID_DOMAIN` PLAN-HOLD-ID `PROJECT-SUZKA:R16:PLAN-HOLD-ID:V1` | cycle_contracts.py:68 (L855) | PlanHoldReceiptV1 の `hold_id` | `plan_hold_receipts.record_id`。重複は `review_intent_key` で制御され、`hold_id` は引かれない | V | S | なし |
| `_PLAN_HOLD_DOMAIN` PLAN-HOLD `PROJECT-SUZKA:R16:PLAN-HOLD:V1` | cycle_contracts.py:69 (L859) | `hold_digest` | `plan_hold_receipts.record_digest` | V | S | なし |

検証の根拠: `record_rows_match` (`history_store.py:1937`) が保存行と、エンベロープから導出した行を比べる。`from_json` の `canonical_bytes() != payload` も同様。

### r16/decision_issuer.py

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_SCOPE_DOMAIN` REVIEW-LINEAGE-SCOPE `PROJECT-SUZKA:R16:REVIEW-LINEAGE-SCOPE:V1` | decision_issuer.py:210 (L382) | `lineage_scope_for(experience_id)` = `"x-" + sha256(tag+experience_id)`。ハッシュ前置の生バイト列 | `history_operations.lineage_scope`、`history_decisions.lineage_scope`、`plan_hold_receipts`、Decision 本体。`UNIQUE(incarnation, lineage_scope, predecessor_key)`。R17/R18 intent にも `lineage_scope` | I+C | A | なし |
| `_INTENT_DOMAIN` REVIEW-INTENT `PROJECT-SUZKA:R16:REVIEW-INTENT:V1` | decision_issuer.py:211 (L1344) | PLAN_PREVIEW 起点の `review_intent_key` (incarnation, predecessor_key, fingerprint, policy kind) | `history_operations.review_intent_key` (UNIQUE スロット。`decision_slot_occupied` が再計算値と比較、`history_store.py:936`)、plan hold の dedupe キー (`plan-hold:{inc}:{key}`)、`decision_id` の入力 | I+C | A | tests/legacy_issuer_path.py:289 が同じ定数を import (等価性ハーネス。リテラルの固定ではない) |
| `_HORIZON_DOMAIN` NO-PREDECESSOR-HORIZON `PROJECT-SUZKA:R16:NO-PREDECESSOR-HORIZON:V1` | decision_issuer.py:212 (L1087) | 先行なしの照会ホライズン (incarnation, scope, as_of, snapshot_hash, attested) | `policy_input_bytes` の `predecessor.ref.digest` (BLOB。`policy_input_digest` → `decision_id` に入る)。fingerprint からは除外 (`successor_policy.py:693`)。as_of と snapshot を含むため再計算で再現できず、比較にも使われない | C | S (注 1) | なし |
| `_CONTEXT_REF_DOMAIN` CONTEXT-FRAME-REF `PROJECT-SUZKA:R16:CONTEXT-FRAME-REF:V1` | decision_issuer.py:213 (L1380) | (context_id, revision) → ソース参照ダイジェスト | `history_source_refs.digest`、sealed policy input の source_refs。毎サイクル再計算され fingerprint 経由で sealed と比較される (`decision_issuer.py:1163`) | I+C | X (注 2) | なし |
| `_CLEARED_DOMAIN` CLEARED-RECORD-REF `PROJECT-SUZKA:R16:CLEARED-RECORD-REF:V1` | decision_issuer.py:214 (L889) | R07 の gate-clear 情報 | sealed policy input の `lineage.ref.cleared_record_hash`。fingerprint に入る | I+C | X (注 2) | なし |
| `_PLAN_DOMAIN` ISSUER-PLAN `PROJECT-SUZKA:R16:ISSUER-PLAN:V1` | decision_issuer.py:215 (L1434) | `plan_id` のスタンプ (goal/value の id と digest、branch) | DecisionRecord 内 `plan_id` → PlanDAG の `content_digest` に入る (注 1)。再計算での検索や比較は見当たらない | C | S (注 1) | なし (tests/legacy_issuer_path.py の等価性ハーネスが旧経路と突き合わせる) |

### r16/history_adoption.py

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_BASELINE_DOMAIN` SUBJECT-HISTORY-BASELINE `PROJECT-SUZKA:R16:SUBJECT-HISTORY-BASELINE:V1` | history_adoption.py:61 (L93) | `baseline_digest(R07 participant baseline)` | `history_meta.adopted_baseline_hash` (起動時に再計算と比較、L323)。`LineageRef.baseline_hash` として sealed policy input と fingerprint に入る。`genesis_incarnation_id` の入力 (L117) | V+I+C | X | なし |
| `_INCARNATION_DOMAIN` SUBJECT-HISTORY-INCARNATION `PROJECT-SUZKA:R16:SUBJECT-HISTORY-INCARNATION:V1` | history_adoption.py:62 (L114, L126) | `genesis_incarnation_id` / `rollback_incarnation_id` | `history_meta.genesis_incarnation_id` (起動時に再計算と比較、L324)。全テーブルの `incarnation_id` パーティションキー。レコード ID の入力 (R19 の注釈にも「ID は incarnation をハッシュする」とある) | I+C | X (最重要) | なし |

### r16/history_attestation_digest.py

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_OPERATIONS_DOMAIN` HISTORY-ATTESTED-OPERATIONS `PROJECT-SUZKA:R16:HISTORY-ATTESTED-OPERATIONS:V1` | history_attestation_digest.py:19 (L49) | 証明済みの operation 行の列 (保存済みの `operation_digest` を入力にする) | イベントジャーナルの COMPACTION attestation の `operations_digest` (r16 の外)。リーダーが SQLite から再計算して等価を要求 (`history_reader.py:356`)。`approval_owner` / `intent_issuer` / `outcome_owner` / `expectation_issuer` / `feedback_owner` が同じ関数を使うが、`rows_digest` は同一プロセス内の PREPARE と FINALIZE の間の突き合わせ (E) | V | S | なし |
| `_SCOPES_DOMAIN` HISTORY-ATTESTED-SCOPES `PROJECT-SUZKA:R16:HISTORY-ATTESTED-SCOPES:V1` | history_attestation_digest.py:20 (L59) | (scope, tip の `decision_id`, tip の `content_digest`, depth) | 同上 (`scopes_digest`、リーダー検証 `history_reader.py:425`) | V | S (注 3) | なし |

### r16/history_codec.py

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_DECISION_DOMAIN` COMMITTED-DECISION `PROJECT-SUZKA:R16:COMMITTED-DECISION:V1` | history_codec.py:48 (L318, L325) | CommittedDecisionV1 の `content_digest` | JSON の `content_digest`、`history_decisions.committed_digest`。子 Decision の `predecessor_digest` に複写される (`history_reader.py:625`)。`history_operations.pending_bytes`。R17 forecast の `decision_committed_digest` (`expectation_issuer.py:538`、比較は再計算値)。sealed policy input の先行 ref。`CycleClosureV1`、`ExistingDecisionReceipt.head_committed_digest`、`scopes_digest`。R18 intent にも入る | V+C | X | なし |
| `_DECISION_ID_DOMAIN` COMMITTED-DECISION-ID `PROJECT-SUZKA:R16:COMMITTED-DECISION-ID:V1` | history_codec.py:49 (L126) | `decision_id_for(incarnation, event, seq, review_intent_key, policy_input_digest)`。値は `decision-` + hex | `history_decisions.decision_id` (PK)、`predecessor_key` (連鎖)、`source_refs` の FK、`logical_cycle_resolutions.decision_id`、R17/R18 レコード。構築時に `__post_init__` が再計算して等価を要求 (history_codec.py:286) | I+C | X (注 4) | なし (tests/legacy_issuer_path.py が `decision_id_for` を旧経路と突き合わせる) |
| `_OPERATION_DOMAIN` SUBJECT-HISTORY-OPERATION `PROJECT-SUZKA:R16:SUBJECT-HISTORY-OPERATION:V1` | history_codec.py:50 (L393) | `history_operation_digest` = `sha256(tag + canonical_bytes)` | `history_operations.operation_digest`。R07 トランザクションの participant requirement (イベントジャーナル) にも入り、リカバリ時に `binding.operation_digest != self.operation_digest` で比較される (`history_participant.py:267,389`)。reader は再計算して突き合わせる (`history_reader.py:652`)。`operations_digest` の入力として保存値が使われる | V | S (注 5) | なし |
| `_RECEIPT_DOMAIN` SUBJECT-HISTORY-POSTCOMMIT `PROJECT-SUZKA:R16:SUBJECT-HISTORY-POSTCOMMIT:V1` | history_codec.py:51 (L450) | PostcommitReceiptV1 の `receipt_digest` | `history_postcommit_receipts.receipt_digest`。再計算して比較 (`history_reader.py:478,581`、`history_participant.py:417,578`)。他のダイジェストには入らない | V | S | なし |

### r16/history_records.py, plan_preview.py, successor_policy.py

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_OPERATION_DOMAIN_V2` SUBJECT-HISTORY-RECORD-OPERATION:V2 `PROJECT-SUZKA:R16:SUBJECT-HISTORY-RECORD-OPERATION:V2` | history_records.py:74 (L948) | `record_operation_digest` = `sha256(tag + pending_bytes)` (レコード系 operation 全種) | `history_operations.operation_digest`、R07 participant requirement。再計算比較 (`history_reader.py:477,654`、`history_participant.py:479,552`) | V | S (注 5) | なし |
| `_EXPIRATION_DOMAIN` APPROVAL-EXPIRATION (R18 のタグ。r16 内にある) `PROJECT-SUZKA:R18:APPROVAL-EXPIRATION:V1` | history_records.py:75 (L276) | `expiration_digest` | `approval_expirations.record_digest`。`r18/ledger.py:401` が expiry ref の digest として sealed policy input に入れる (fingerprint に入る) | V+C | X | なし |
| `_stable_id` PREVIEW `PROJECT-SUZKA:R16:PREVIEW:V1` (インラインのリテラル) | plan_preview.py:110 (使用 L572, L680) | PLAN_PREVIEW の `plan_id` / `decision_id` (プレビュー値の私的な決定的 ID) | 永続化なし。サーバが `_validate_commit` で同一プロセス内で使うのみ | E | N | なし |
| `_FINGERPRINT_DOMAIN` SUCCESSOR-EVIDENCE-FINGERPRINT:V2 `PROJECT-SUZKA:R16:SUCCESSOR-EVIDENCE-FINGERPRINT:V2` | successor_policy.py:116 (L695) | `evidence_fingerprint()` (V2 入力から as_of と predecessor を除いた本体) | 直接の永続化はないが、`review_intent_key` に入る (上記)。R19 の Wake / hold / existing レシートの `current_fingerprint` と frozen fingerprint に保存される。V2 は現在は発行されず (`POLICY_KIND` = V3)、V2 head との比較 (`as_version`) でのみ使われる | I+C | A | **tests/test_r16_ip13_successor_policy_v3.py** (`V2_GOLDEN`、L54-76 と L110-114: 「V2 は IP-8b と完全に同じでなければならない」。固定の hex) |
| (同上) SUCCESSOR-EVIDENCE-FINGERPRINT:V3 `PROJECT-SUZKA:R16:SUCCESSOR-EVIDENCE-FINGERPRINT:V3` | successor_policy.py:119 (L695) | V3 入力の fingerprint | 同上 (現行の発行は V3) | I+C | A | リテラルの固定なし。同ファイル L235 の `test_fingerprint_domain_is_per_version` が V2 と異なることだけ確認 |

### r17/contracts.py (永続化先は `action_forecasts` / `outcome_assessments` / `decision_feedback` の `record_id` / `record_digest` / `record_bytes`。`history_records.py:393,525,544`)

| タグ | file:line | ハッシュ対象 | 永続化先 | 区分 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_FORECAST_ID_DOMAIN` FORECAST-ID `PROJECT-SUZKA:R17:FORECAST-ID:V1` | r17/contracts.py:59 (L330) | `forecast_id` = `forecast-` + hex | `action_forecasts.record_id` (PK)。`outcome_assessments.forecast_id` と SQL トリガ (`f.record_id = NEW.forecast_id`)。Assessment / Feedback 本体。`feedback_owner.py:624` と `feedback_read.py:122` が保存 forecast から再計算した `forecast_id` と比較する | I+C | X (注 6) | なし |
| `_FORECAST_DOMAIN` FORECAST `PROJECT-SUZKA:R17:FORECAST:V1` | r17/contracts.py:60 (L335) | `forecast_digest` (= R18 の `expectation_digest`) | `action_forecasts.record_digest`。Assessment / Feedback 本体、R18 のチャレンジ `expectation_digest` (`approval_owner.py:651,1328` で再計算値と比較。承認ページが人間に表示する値) | V+C | X (注 6) | なし |
| `_ASSESSMENT_ID_DOMAIN` ASSESSMENT-ID `PROJECT-SUZKA:R17:ASSESSMENT-ID:V1` | r17/contracts.py:61 (L597) | `assessment_id` | `outcome_assessments.record_id`、`decision_feedback.assessment_id`、予約キー `feedback:{assessment_id}` (`history_records.py:552`)。Feedback 本体 | I+C | X | なし |
| `_ASSESSMENT_DOMAIN` ASSESSMENT `PROJECT-SUZKA:R17:ASSESSMENT:V1` | r17/contracts.py:62 (L601) | `assessment_digest` | `outcome_assessments.record_digest`。Feedback 本体 | V+C | X | なし |
| `_FEEDBACK_ID_DOMAIN` FEEDBACK-ID `PROJECT-SUZKA:R17:FEEDBACK-ID:V1` | r17/contracts.py:63 (L763) | `feedback_id` | `decision_feedback.record_id`。`policy_ref()` として sealed policy input の `feedback.ref` に入り fingerprint に入る | I+C | X | なし |
| `_FEEDBACK_DOMAIN` FEEDBACK `PROJECT-SUZKA:R17:FEEDBACK:V1` | r17/contracts.py:64 (L767) | `feedback_digest` | `decision_feedback.record_digest`。`policy_ref().digest` として sealed policy input と fingerprint に入る | V+C | X | なし |

r17 のその他のファイル (expectation_issuer.py, feedback_owner.py, feedback_read.py) にタグのリテラルはない。上記 6 個のみ。

## 脚注

1. NO-PREDECESSOR-HORIZON と ISSUER-PLAN は新規レコードの値を変えるだけで、旧レコードの検証や検索には影響しない。
   前者は as_of と snapshot_hash を含むため再計算で再現できず、保存値のまま sealed 入力として再生される。
   後者は `plan_id` というスタンプに過ぎず、再計算や参照は見当たらなかった。
   ただし新規 Decision の ID / digest は当然変わる。tests/legacy_issuer_path.py の等価性ハーネスとの突き合わせは確認が要る(下記)。
2. CONTEXT-FRAME-REF / CLEARED-RECORD-REF / BASELINE は、毎サイクル再計算した値を、保存された sealed 入力の値と fingerprint で比較する。
   単純に反転すると、同じ入力が「ソースが動いた」と判定され、EXISTING 判定が外れて重複 Decision や DECISION_SOURCE_DRIFT の HOLD が出る。
   `as_version` のように、head の sealed スキームに合わせて比較用の値を作る仕組みが要る。
3. ATTESTED-SCOPES の入力には COMMITTED-DECISION の `content_digest` が入る。
   COMMITTED-DECISION を反転して旧レコードの `.content_digest` が新タグで再計算されるようになると、旧 attestation との比較が割れる。
   レコードごとのスキーム保持 (脚注 4) があって初めて S になる。
4. COMMITTED-DECISION / COMMITTED-DECISION-ID の反転では、新タグで書くのは新規のみにして、既存レコードの `content_digest` / `decision_id` は保存値を信頼する設計が必要。
   具体的には、`__post_init__` の `expected_id` 検証 (history_codec.py:286) と `from_json` の `content_digest` 検証 (L355ごろ) が両タグを試し、一致したスキームをオブジェクトに持たせる。
   その上で `predecessor_digest` (reader L625) と R17/R18 の複写値は保存値と比較する。
5. 操作ダイジェストは R07 イベントジャーナルにも保存されるため、クラッシュで PREPARED のまま新バイナリに切り替わる場合のリカバリ比較 (`binding.operation_digest` 対 再計算) でも両タグを受理する必要がある。
6. forecast_id / forecast_digest は R18 承認チャレンジに束縛され、人間に表示される。
   承認待ちの保留チャレンジがある状態で切り替えると、`expectation_digest` の比較が再計算で割れる。
   切り替え前に保留の承認を空にするか、保存された値を信頼する設計が要る。

## 人間の判断が要る / 危険なもの

- **SUBJECT-HISTORY-INCARNATION と BASELINE (最危険)**:
  `genesis_incarnation_id` は `history_meta` に保存され、起動時に再計算と比較される (history_adoption.py:323-324)。
  単純に反転すると、既存ストアが fail-closed で開けなくなる (または別 incarnation として全 ID が変わる)。
  この 2 つは「新規ストアのみ新タグ、既存ストアは `history_meta` に記録されたスキームを使う」という明示的なバージョニングが必須。
- **REVIEW-LINEAGE-SCOPE**:
  `lineage_scope` は系譜の ID で、`classify((scope,))` が `experience_id` から再計算して引く (decision_issuer.py:615)。
  新タグで引くと既存系譜が見えず、ABSENT_INITIAL から新しい GENESIS を作ってしまう。
  既存系譜が存在すれば旧 scope を使い続けるルールが要る。
- **REVIEW-INTENT / WAKE-REVIEW-INTENT / FINGERPRINT V2・V3**:
  保存された `review_intent_key` / frozen fingerprint を再計算値と比べる。
  特に plan hold の dedupe (`plan-hold:{inc}:{review_intent_key}` と `UNIQUE(incarnation, review_intent_key)`) は鍵だけが頼りなので、反転で同一証拠の HOLD レシートが重複する。
  Wake のリトライ間でも鍵が変わりうる。Wake の frozen fingerprint は R19 (スコープ外) に保存されているので、そちらの確認が要る。
- **FINGERPRINT V2**: ゴールデンテスト (tests/test_r16_ip13_successor_policy_v3.py `V2_GOLDEN`) が「IP-8b と同一」を固定している。V2 は現在書かれていないので、反転せず旧タグに凍結するのが自然。
  凍結する場合はテストの意図と合うが、その方針でよいかを決める必要がある。
- **COMMITTED-DECISION / COMMITTED-DECISION-ID と連鎖 (C 系 24 件)**:
  オブジェクトがダイジェストを毎回再計算するため、デュアルリード検証だけでは足りない。
  レコードごとのスキーム保持 (例: JSON に `digest_scheme` を足す、または一致したタグをオブジェクトに保持) を設計する必要がある。
  JSON に足す場合は `closed()` のフィールド集合と canonical bytes が変わるので、正準形の互換性を決めること。
  R16 contracts の `_domain` は ClassVar なので、インスタンスごとに変えるにはデータクラスの構造変更が要る。
- **APPROVAL-EXPIRATION (R18 タグが r16 にある)** と **FORECAST 系**: R18 の承認チャレンジが `expectation_digest` と `expiry ref` を人間表示や ledger で束縛する。
  r18 側の分析と合わせて決める必要がある (本調査のスコープ外)。
- **CONTEXT-FRAME-REF / CLEARED-RECORD-REF**: A ではなく X にした。
  fingerprint 全体を比較するため、旧 ID を単独で別名にしても足りず、head のスキームで比較用入力を組み直す必要があるため。
- **GoalEvidenceRef.goal_digest / ValueEvidenceRef.value_digest**: R13 側のダイジェスト (r16 の外) を保存するだけ。R13 のタグが反転すると、ここの値の意味が混ざる。R13 の分析と整合を取ること。
- **確認できなかったこと**:
  - R19 / R18 側 (スコープ外) が `decision_id` / `hold_id` / `result_digest` / `content_digest` を再計算して引いているか。
  - HOLD-ASSESSMENT と EXPLANATION-PROJECTION を HTTP API で返す経路があるか (hiori/ 内の grep では見つからなかった)。
  - `history_migration.py` が過去スキーマの再ハッシュを行うか (タグのリテラルも digest 関数の呼び出しもなかった)。
