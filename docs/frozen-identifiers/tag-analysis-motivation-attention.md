# ハッシュドメインタグ分類: motivation / attention / metacognition

対象: `hiori/motivation/`, `hiori/attention/`, `hiori/metacognition/`（branch rebuild/develop）。
`git grep -nE "PROJECT-SUZKA:|\bSUZKA:R[0-9]"` はこの3ディレクトリで 52 行ヒット。R10 モデルキーが 2 行（79, 81）なので、タグは 51 種。
内訳は attention 19、metacognition 6、motivation 26（R13 の 25 と R10 モデルキー 1）。

凡例
- 分類: V=検証のみ / I=ID・キー・冪等トークン・dedup・ソートキー / C=他ダイジェストへ連鎖 / E=永続も再起動またぎの比較もなし
- 安全性: S=デュアルリード検証のみで安全 / A=ID エイリアス（旧タグでも計算して照合）が必要 / X=明示的なバージョニング・移行設計が必要 / N=不要

## 全タグに共通する前提 (P0)

ダイジェストの多くは `field(init=False)` で `__post_init__` が常に書込タグで再計算する。保存値は検証用に比較するだけの扱いである。

- R13: `hiori/runtime/r13_codec.py:230-240` が computed フィールドを再構築して保存値と比較する。不一致は "computed digest/size witness was tampered" で拒否される。
- Attention: `from_canonical_value` が再計算値と保存値を比較する（例 `attention/contracts.py:469, 851, 853`）。
- AgentState 書出し側（`runtime/agent_state.py:1583-1590`）は `validated_attention_continuity(value).canonical_value()` で再シリアライズする。旧タグ状態を読んで再保存すると、全ダイジェストが新タグに書き換わる。つまり「保存済みレコードは書き換えない」を満たさない。

したがって、S と判定したタグでも、実際にフリップするには次のどちらかが必要になる。
- (a) オブジェクトが「保存時のダイジェスト（またはタグ種別）」を保持して再計算でも維持する。
- (b) デコード時に旧タグで再構築する経路を持つ。

この表の S は「そのタグ単体では ID やチェーンの問題がない」という意味である。実装コストは別である。

また、R13 の `model_identity_key_aliases`（common.py:137）は定義だけで、どこからも呼ばれていない（grep で確認）。`MotivationModelIdentity.model_key` は `init=False` で書込定数から計算される（common.py:161）。デュアルリードは R13 のデコード経路に配線されていない。

## サマリ

| 範囲 | タグ数 | 分類（重複は主分類） | 安全性 |
|---|---|---|---|
| attention | 19 | I+C: 3（TARGET, WM-STATE, REFRESH-INPUT）。C: 5（STATE, PROJECTION, WM-ROW, R13-ROW, GLOBAL-EMOTION）。V+C: 4（SOURCE-WITNESS, CANDIDATE, REVISION, RECEIPT）。V: 3（REVISION-ANCHOR, RECEIPT-ANCHOR, AUTHORITY）。E: 4（policy 4種） | S 3 / A 6 / X 6 / N 4 |
| metacognition | 6 | E: 6 | N 6 |
| motivation | 26 | I+C: 13（R10 モデルキーを含む）。V+C: 9。V: 3（各 SYSTEM の authority_digest）。E: 1（R13_REFERENCE、未使用） | S 4 / A 3 / X 18 / N 1 |
| 合計 | 51 | I+C 16 / V+C 13 / V 6 / C 5 / E 11 | S 7 / A 9 / X 24 / N 11 |

S の 7 種: ATTENTION-REVISION-ANCHOR, ATTENTION-RECEIPT-ANCHOR, ATTENTION-AUTHORITY, MOTIVATION-SYSTEM, GOAL-SYSTEM, COMMITMENT-SYSTEM, MOTIVATION-TYPED-EVIDENCE-WITNESS。
A の 9 種: ATTENTION の WM-STATE, PROJECTION, WM-ROW, R13-ROW, GLOBAL-EMOTION, REFRESH-INPUT と、R13 の MOTIVATION-EVENT, GOAL-SYSTEM-EVENT, COMMITMENT-SYSTEM-EVENT。

要点
- 実際に永続され、冪等・ID・ソート・依存として参照されるタグが大半である。単純な「新タグへ書換え」で安全なのは 7 種（S）だけである。
- attention の policy 系 4 種と metacognition 全 6 種は永続されない（N）。
- ID 系ドメイン（GOAL-ID, COMMITMENT-ID, MOTIVATION, ATTENTION-TARGET）は、旧綴りのまま凍結する案を推奨する。変更すると goal_id / commitment_id / motivation_id / candidate_id が全部変わる。これらは R16/R18/R19 の永続レコードや Attention の target 参照、`wakeup_id`（r19/contracts.py:320）が参照している。

## 永続の経路（根拠）

- R13（motivation/goal/commitment）: 各システムのスナップショットは `runtime/r13_codec.py` の `R13StateSnapshot` に入る。`AgentStateSnapshotV8` 以降の `r13_state` フィールド（agent_state.py:1523, 1555）として保存される。システム本体は process-local（`goal_system.py` の `_records` は `RLock` 付きのメモリ上タプル）。SQLite 等は `hiori/motivation`・`attention`・`metacognition` には存在しない（grep 済み）。
- Attention: `AttentionContinuity` が `AgentStateSnapshotV9.attention_state` として保存される（agent_state.py:1556-1590, `attention_state_codec.py`）。
  - 保存されるもの: candidates（record_digest, candidate_id, source/witness_digest）、focused_ids / unfinished_ids、revision_history（record_digest, state_digest 連鎖）、receipts（input_digest, receipt_digest 連鎖）、両アンカー、state_digest, authority_digest。
  - 保存されないもの: AttentionCompetitionResult / AttentionPromptSelection（policy 系の digest）と projection_digest / rendered_digest。agent_state.py と attention_state_codec.py に competition / result_digest / projection_digest は出現しない。
- Metacognition: 外部から import されていない（`hiori/metacognition` を import するのは同ディレクトリ内のみ）。assessment.py の docstring に "deliberately ephemeral"、contracts.py:748 に "not a persisted AgentState capacity" とある。

## 分類表

行番号は定義行（複数行リテラルはタグ文字列の行）。「使用行」は主な digest 生成箇所。タグ文字列は末尾 `\0` を除く。

### attention

| タグ（定数名 / テキスト） | file:line | 何をハッシュするか | 永続先 | 分類 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_ATTENTION_TARGET_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-TARGET:V1 | attention/common.py:86（使用 152 `stable_target_id`） | `{kind, reference}` から `candidate_id` | `AttentionContinuity.candidates[].candidate_id`、`focused_ids` / `unfinished_ids`（AgentState.attention_state）。candidates は candidate_id 昇順が必須（contracts.py:1320）。候補の record_digest ペイロードにも入る | I+C | X | なし（リテラル・hex ピンなし） |
| `_ATTENTION_STATE_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-STATE:V1 | attention/contracts.py:51（使用 1224） | state_digest（candidates, focus, last_event 等） | revision_history[].state_digest/previous_state_digest、receipts[].result_state_digest、アンカー through_state_digest、authority_digest ペイロード。revision==0 の bootstrap の state_digest を履歴の根に使う（contracts.py:1427） | C（+V） | X | なし |
| (インライン) ATTENTION-SOURCE-WITNESS | attention/contracts.py:352 | `AttentionSourceWitness.witness_digest`（プロパティ） | candidates[].source.witness_digest（保存）。デコード時に検証（contracts.py:469）。候補 record_digest に連鎖 | V+C | X | なし |
| (インライン) ATTENTION-PROJECTION | attention/contracts.py:598 | `AttentionCandidateProjection.projection_digest` | 永続なし。毎ターン再計算。ただし REFRESH-INPUT のペイロードに入る | C（自身は E。REFRESH-INPUT 経由で I に波及） | A（REFRESH-INPUT と一蓮托生） | なし |
| (インライン) ATTENTION-CANDIDATE | attention/contracts.py:793 | `AttentionCandidateContinuity.record_digest` | candidates[].record_digest（保存）。デコード時に検証（contracts.py:853）。state_digest ペイロードに入る | V+C | X | なし |
| (インライン) ATTENTION-REVISION-ANCHOR | attention/contracts.py:893 | `AttentionRevisionAnchor.anchor_digest` | revision_anchor.anchor_digest（保存）。デコード時に検証。authority ペイロードにのみ入る | V | S | なし |
| (インライン) ATTENTION-RECEIPT-ANCHOR | attention/contracts.py:968 | `AttentionReceiptAnchor.anchor_digest` | receipt_anchor.anchor_digest（保存）。同上 | V | S | なし |
| (インライン) ATTENTION-REVISION | attention/contracts.py:1062 | `AttentionRevisionEvidence.record_digest` | revision_history[].record_digest（保存）。`previous_revision_digest` 連鎖とアンカー through_revision_digest に入る（contracts.py:1432-1455） | V+C | X | なし |
| (インライン) ATTENTION-RECEIPT | attention/contracts.py:1151 | `AttentionEventReceipt.receipt_digest` | receipts[].receipt_digest（保存）。`previous_receipt_digest` 連鎖とアンカー through_receipt_digest に入る | V+C | X | なし |
| (インライン) ATTENTION-AUTHORITY | attention/contracts.py:1374 | `AttentionContinuity.authority_digest`（プロパティ） | attention_state.authority_digest（保存）。デコード時に検証。メモリ上では main_loop.py:381 と persona/attention_prompt.py:341 が比較 | V | S | なし |
| `_WM_STATE_PROJECTION_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-WM-STATE:V1 | attention/adapters.py:98（使用 400 `_wm_state_digest`） | WM アイテムの状態 digest。WM 候補の source.digest（digest_kind=ATTENTION_PROJECTION） | candidates[].source.digest（保存）。次ターンに再計算して比較する（system.py:395: 同一 revision で digest が違うと AttentionSourceConflict）。metacognition も同関数を使う（evidence.py:590） | I+C | A | なし |
| `_WM_RENDERED_ROW_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-WM-ROW:V1 | attention/adapters.py:99（使用 464） | WM 行の rendered_digest | 永続なし（continuity に rendered_digest なし）。projection_digest 経由で REFRESH-INPUT に入る | C（自身は E） | A（REFRESH-INPUT と一蓮托生） | **test_attention_adapters.py:286（リテラルタグ）**、test_attention_prompt.py:296（定数 import） |
| `_R13_RENDERED_ROW_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-R13-ROW:V1 | attention/adapters.py:100（使用 583） | R13 行の rendered_digest | 同上 | C（自身は E） | A（同上） | test_attention_prompt.py:337（定数 import） |
| `_GLOBAL_EMOTION_PROJECTION_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-GLOBAL-EMOTION:V1 | attention/adapters.py:102（使用 1051） | GlobalEmotionProjection.projection_digest | 永続なし。system.py:295 で REFRESH-INPUT、policy.py の POLICY-INPUT に入る | C（自身は E） | A（同上） | なし |
| `_ATTENTION_INPUT_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-POLICY-INPUT:V1 | attention/policy.py:146（使用 792） | 競争の入力 digest（event, projections, prior_authority_digest 等） | 永続なし。`AttentionCompetitionResult.input_digest` はプロセス内のみ | E | N | なし |
| `_ATTENTION_RESULT_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-POLICY-RESULT:V1 | attention/policy.py:147（使用 707） | 競争結果 result_digest | 永続なし。自己検証のみ（policy.py:707）と prompt.competition_digest との照合（system.py:113） | E | N | なし |
| `_ATTENTION_PROMPT_INPUT_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-PROMPT-INPUT:V1 | attention/policy.py:148（使用 1146。persona/attention_prompt.py:417 が同定数で再計算して検証） | プロンプト選択の入力 digest | 永続なし | E | N | なし |
| `_ATTENTION_PROMPT_RESULT_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-PROMPT-RESULT:V1 | attention/policy.py:149（使用 1057） | プロンプト選択結果 result_digest | 永続なし。persona のレンダー digest（別タグ ATTENTION-PROMPT-RENDER, スコープ外）がこれを含む | E | N | なし |
| `_REFRESH_INPUT_DOMAIN` / PROJECT-SUZKA:R14:ATTENTION-REFRESH-INPUT:V1 | attention/system.py:56（使用 298） | refresh リクエスト digest（event, projections の canonical_value, global_emotion） | receipts[].input_digest（保存）。再試行時に再計算して比較する（system.py:344: 不一致は AttentionReplayConflict） | I+C | A | なし |

### metacognition（すべて永続なし）

| タグ | file:line | 何をハッシュするか | 永続先 | 分類 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `_ASSESSMENT_ID_DOMAIN` / PROJECT-SUZKA:R14:METACOGNITION-ID:V1 | metacognition/contracts.py:41（使用 545） | `assessment_id`（event から） | 永続なし。import 元なし。r17 の assessment_id は別実装・別ドメイン（r17/contracts.py:596） | E | N | なし |
| `_ASSESSMENT_DIGEST_DOMAIN` / PROJECT-SUZKA:R14:METACOGNITION-ASSESSMENT:V1 | metacognition/contracts.py:43（使用 541） | `assessment_digest` | 永続なし | E | N | なし |
| `_EVIDENCE_WITNESS_DOMAIN` / PROJECT-SUZKA:R14:METACOGNITION-EVIDENCE-WITNESS:V1 | metacognition/contracts.py:46（使用 306） | `witness_digest`（ソートキーにも使用 evidence.py:2083） | 永続なし。インメモリのソートと検証のみ | E | N | なし |
| `_OBSERVATION_DOMAIN` / PROJECT-SUZKA:R14:METACOGNITION-OBSERVATION:V1 | metacognition/evidence.py:143（使用 1628） | `observation_digest` | 永続なし | E | N | なし |
| `_WORKING_MEMORY_OBSERVATION_DOMAIN` / PROJECT-SUZKA:R14:METACOGNITION-WORKING-MEMORY:V1 | metacognition/evidence.py:146（使用 590） | WM 観測 digest | 永続なし。attention の `_wm_state_digest`（WM-STATE タグ）に依存 | E | N | なし |
| `_EMOTION_OBSERVATION_DOMAIN` / PROJECT-SUZKA:R14:METACOGNITION-EMOTION:V1 | metacognition/evidence.py:149（使用 632） | Emotion 観測 digest | 永続なし | E | N | なし |

### motivation（R13）

R13 は共通して `r13_state`（R13StateSnapshot）に保存され、デコード時に computed フィールドが再計算・比較される。
`canonical_*_payload`（先頭にドメインを付けたバイト列）は `goal_system.py:448`, `commitment_system.py:415`, `system.py:911, 921` で先頭を `len(DOMAIN)` 分だけ剥がして JSON を読む用途にのみ使う。永続バイト列にタグ文字列そのものは書かれない。
`PROJECT-SUZKA` と `PROJECT-HIORI` は同じ13文字なので、`len()` でのスライスは長さ変更の影響を受けない。

| タグ | file:line | 何をハッシュするか | 永続先 | 分類 | 安全性 | ゴールデン |
|---|---|---|---|---|---|---|
| `MOTIVATION_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION:V1 | motivation/motivation.py:39（使用 184 id、443 record_digest） | (1) `motivation_id_for_target`（kind+target から ID）、(2) `motivation_record_digest`（record_digest） | R13 codec の MotivationRecord.motivation_id / record_digest。ID は Goal の origin/target 参照、attention の target 参照、r16 台帳（driver.py:1699 `ledger.get(record.motivation_id)`）に出る。record_digest は attention の source.digest（UPSTREAM_AUTHORITY）と r16 の authority_witness に入る | I+C | X。同一定数が ID と record_digest の二役。分離しないと片方だけ凍結できない | なし |
| `MOTIVATION_STATE_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-STATE:V1 | motivation/motivation.py:40（使用 253） | `motivation_state_digest`（状態 digest） | revision の `state_digest`（保存）。revision_digest ペイロードに入る | V+C | X | なし |
| `MOTIVATION_REVISION_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-REVISION:V1 | motivation/motivation.py:41（使用 301） | `motivation_revision_digest`（リビジョン record_digest） | revision_history[].record_digest（保存）。`previous_revision_digest` 連鎖と圧縮アンカー through_digest。検証は common.py `validate_revision_suffix` | V+C | X | なし |
| `MOTIVATION_CANDIDATE_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-INTERPRETATION-CANDIDATE:V1 | motivation/motivation.py:43（使用 761, 818） | `candidate_digest`（提案候補。model_key を含む） | MotivationSystemSnapshot.candidates（candidate_digest 昇順必須: system.py:968）。dedup と検索キー（system.py:1496, 1769）。receipt.candidate_digest と input_digest に入る | I+C | X | なし |
| `MOTIVATION_SYSTEM_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-SYSTEM:V1 | motivation/system.py:72（使用 1319） | `MotivationSystemSnapshot.authority_digest` | R13 codec の computed フィールド（保存）。範囲内で他 digest に入る箇所は見つからず | V | S | なし |
| `MOTIVATION_EVIDENCE_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-EVIDENCE:V1 | motivation/system.py:73（使用 338） | `MotivationEvidence.evidence_digest` | evidence_ledger / receipt.evidence_digest（保存）。EVENT の input_digest に入る（system.py:1575-1580, 1080）。デコード時に再計算比較（1068） | I+C | X | **test_r16_u2a_source_owner.py:177（リテラルタグで独立再計算）** |
| `MOTIVATION_EVENT_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-EVENT:V1 | motivation/system.py:74（使用 775 receipt_digest、1339 input_digest） | 二役: (1) `_event_input_digest`（冪等トークン）、(2) `receipt_digest` | event_receipts[].input_digest / receipt_digest（保存）。同一 event_id の再試行で再計算比較（`_matching_event` 2123-2143: 不一致は MotivationEvidenceConflict）。デコード時も再検証（1012-1050） | I+C（input_digest）／V（receipt_digest） | A。input_digest は EVIDENCE / CANDIDATE の digest を含むので、それらのタグとの整合が必要 | なし |
| `MOTIVATION_TYPED_EVIDENCE_WITNESS_DOMAIN` / PROJECT-SUZKA:R13:MOTIVATION-TYPED-EVIDENCE-WITNESS:V1 | motivation/system.py:76（使用 253 `motivation_evidence_witness`） | 型付き参照ごとの revision witness | revision.evidence_refs（保存）。全履歴について台帳から再計算して比較（system.py:1233, 1281）。witness の辞書順ソートに使う | V+C | S（リビジョン単位で新旧両方を許容し、リスト全体を1つのタグで整合させる） | test_r13_contract_bounds.py:130-134（定数 import で独立再計算） |
| `GOAL_DOMAIN` / PROJECT-SUZKA:R13:GOAL:V1 | motivation/goal.py:42（使用 796） | `goal_record_digest`（record_digest） | GoalRecord.record_digest（保存）。GoalSystemEventReceipt.proposal_record_digest に入る（goal_system.py:796）。attention の source.digest と r18 intent_issuer の source 三つ組（goal_digest）に入る | V+C | X | なし |
| `GOAL_ID_DOMAIN` / PROJECT-SUZKA:R13:GOAL-ID:V1 | motivation/goal.py:43（使用 152） | `goal_id_for_target`（target から goal_id） | GoalRecord.goal_id（保存）。**デコード時に再計算比較**（goal.py:824）。**検索キー**: `loop._goal_system.get(goal_id_for_target(target))`（r16/goal_owner.py:856, 896）。r16 contracts / r18 / r19 の永続レコード、attention target.reference、r19 `wakeup_id` に入る | I+C | X（凍結推奨） | なし |
| `GOAL_PROPOSAL_DOMAIN` / PROJECT-SUZKA:R13:GOAL-PROPOSAL:V1 | motivation/goal.py:44（使用 237） | `goal_proposal_digest` | GoalRecord.proposal_digest、receipt.proposal_digest、admission / transition ペイロード。再提案の冪等判定に使う（goal_system.py:830-832）。MotivationGoalProposalWitness も再計算して保持（system.py:843-856） | I+C | X | なし |
| `GOAL_ADMISSION_DOMAIN` / PROJECT-SUZKA:R13:GOAL-ADMISSION:V1 | motivation/goal.py:45（使用 287） | `GoalSubjectAdmission.admission_digest` | record.subject_admission（保存）。revision.evidence_refs と receipt.admission_digest に入る（goal_system.py:908）。EVENT の input_digest にも入る | V+C | X | なし |
| `GOAL_SUBJECT_TRANSITION_DOMAIN` / PROJECT-SUZKA:R13:GOAL-SUBJECT-TRANSITION:V1 | motivation/goal.py:47（使用 386） | `GoalSubjectTransitionProof.transition_digest` | record.subject_transition_proofs（保存）。**dedup**: 受信 proof の transition_digest が保存済み集合に含まれるかで重複判定（goal_system.py:1030-1033）。revision.evidence_refs と input_digest に入る | I+C | X | なし |
| `GOAL_REVISION_DOMAIN` / PROJECT-SUZKA:R13:GOAL-REVISION:V1 | motivation/goal.py:49（使用 445） | `goal_revision_digest` | revision_history[].record_digest（保存）。`previous_revision_digest` 連鎖とアンカー through_digest | V+C | X | なし |
| `GOAL_SYSTEM_DOMAIN` / PROJECT-SUZKA:R13:GOAL-SYSTEM:V1 | motivation/goal_system.py:52（使用 713） | `GoalSystemSnapshot.authority_digest` | R13 codec の computed フィールド（保存）。他 digest に入る箇所は見つからず | V | S | なし |
| `GOAL_SYSTEM_EVENT_DOMAIN` / PROJECT-SUZKA:R13:GOAL-SYSTEM-EVENT:V1 | motivation/goal_system.py:53（使用 116 input_digest、366 receipt_digest） | 二役: `_goal_event_input_digest`（冪等）と receipt_digest | event_receipts[]（保存）。再試行時に再計算比較（`_matching_event` 1199-1223）。デコード時も検証（goal_system.py:352-361） | I+C（input_digest）／V（receipt_digest） | A。input_digest は admission / transition / proposal_record の digest を含む | なし |
| `COMMITMENT_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT:V1 | motivation/commitment.py:44（使用 867） | `commitment_record_digest` | CommitmentRecord.record_digest（保存）。attention の source.digest、r18 intent_issuer（commitment_digest）、receipt.proposal_record_digest | V+C | X | なし |
| `COMMITMENT_ID_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-ID:V1 | motivation/commitment.py:45（使用 246） | `commitment_id_for_proposal(proposal_digest)` | CommitmentRecord.commitment_id（保存）。デコード時に再計算比較（commitment.py:294, 364）。r16/commitment_owner が `commitment_id_for_fields` で生成して参照（653）。r18 approval_owner、r19 などの永続レコード、attention target.reference にも出る | I+C | X（凍結推奨）。ID は COMMITMENT-PROPOSAL の digest から派生するので、PROPOSAL を変えても ID が変わる | なし |
| `COMMITMENT_PROPOSAL_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-PROPOSAL:V1 | motivation/commitment.py:47（使用 230） | `commitment_proposal_digest` | record.proposal_digest（保存）。**commitment_id の入力**（246）。admission / transition ペイロード | I+C | X。ID の入力なので ID を凍結するなら一緒に凍結が必要 | なし |
| `COMMITMENT_ADMISSION_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-ADMISSION:V1 | motivation/commitment.py:50（使用 324） | `CommitmentSubjectAdmission.admission_digest` | record.subject_admission（保存）。revision.evidence_refs と EVENT input_digest に入る | V+C | X | なし |
| `COMMITMENT_SUBJECT_TRANSITION_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-SUBJECT-TRANSITION:V1 | motivation/commitment.py:53（使用 418） | `CommitmentSubjectTransitionProof.transition_digest` | record.subject_transition_proofs（保存）。**dedup**: 保存済み集合と照合（commitment_system.py:1096-1100） | I+C | X | なし |
| `COMMITMENT_REVISION_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-REVISION:V1 | motivation/commitment.py:56（使用 484） | `commitment_revision_digest` | revision_history[].record_digest（保存）。連鎖とアンカー | V+C | X | なし |
| `COMMITMENT_SYSTEM_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-SYSTEM:V1 | motivation/commitment_system.py:53（使用 760） | `CommitmentSystemSnapshot.authority_digest` | R13 codec の computed フィールド（保存）。他 digest に入る箇所は見つからず | V | S | なし |
| `COMMITMENT_SYSTEM_EVENT_DOMAIN` / PROJECT-SUZKA:R13:COMMITMENT-SYSTEM-EVENT:V1 | motivation/commitment_system.py:55（使用 135 input_digest、374 receipt_digest） | 二役: `_event_input_digest`（冪等）と receipt_digest | event_receipts[]（保存）。再試行時に `_matching_event`（1265-1285）。デコード時も検証（369） | I+C（input_digest）／V（receipt_digest） | A | なし |
| `R13_REFERENCE_DOMAIN` / PROJECT-SUZKA:R13:REFERENCE:V1 | motivation/common.py:74 | 定義と `__all__` 登録のみ。リポジトリ全体（tests 含む）で使用箇所なし | なし（未使用の死んだ定数） | E | N（削除またはそのまま新綴りに置換してよい） | なし |
| `R13_MODEL_KEY_DOMAIN` / PROJECT-SUZKA:R10:CALIBRATION-MODEL:V1（common.py:79、`R13_MODEL_KEY_DOMAINS` の 81 行目に同文字列。新綴り PROJECT-HIORI:R10:... が 82 行目に既にある） | motivation/common.py:79-83（使用 133-134, 161） | `model_identity_key`（"model." + sha256(domain+[provider,model])） | `MotivationModelIdentity.model_key`（`init=False`、R13 codec に保存）。`candidate_digest` に入る（motivation.py:745-748）。コメント（common.py:75-78）も「persisted domain marker なしにフリップ不可」と明記 | I+C | X（デュアルリードの定数と alias 関数はあるが R13 のデコードに未配線。「既にデュアルリード済み」とは言えない） | test_hiori_namespace.py:48（旧綴りの存在確認）、test_identity_dual_domain.py:424 |

## 人間の判断が必要 / リスク

1. **P0（オブジェクトモデル）**: 上記の前提のとおり、`init=False` の digest が `__post_init__` で書込タグに再計算される。デコードも AgentState 再保存も、旧レコードを旧タグのまま扱えない。タグ単位の議論の前に、旧ダイジェストを保持する方式（レコードごとのタグ種別マーカー、または旧タグ再構築）を決める必要がある。決めずに書込定数を切り替えると、R13 と Attention の復元が全面的に失敗する。
2. **ID 系ドメイン（GOAL-ID, COMMITMENT-ID, COMMITMENT-PROPOSAL, MOTIVATION, ATTENTION-TARGET）**: 凍結を推奨する。変更すると goal_id / commitment_id / motivation_id / candidate_id がすべて変わる。変更範囲は R16/R18/R19 の永続参照、`wakeup_id`（r19/contracts.py:320）、Attention の target と ID ソート順に及ぶ。COMMITMENT-ID は PROPOSAL の digest から派生するため、PROPOSAL の変更でも ID が変わる。MOTIVATION_DOMAIN は ID と record_digest の二役なので、フリップするなら先に定数を二つに分ける。
3. **R13 record_digest の旧タグ → Attention の同一 revision 比較**: Attention の `system.py:395` は、同一 source revision で `source.digest` が違うと AttentionSourceConflict を出す。R13 の record_digest（GOAL / COMMITMENT / MOTIVATION）が新タグで再計算されると、既存の Attention 候補と食い違う。WM-STATE も同じ。
4. **ATTENTION-STATE の連鎖**: 新しいリビジョンの `previous_state_digest` は直前状態の state_digest（再計算値）から作る。旧タグで保存された履歴の最終 state_digest とタグが違うと、リンク切れ（contracts.py:1445）になる。bootstrap の `AttentionContinuity.bootstrap().state_digest` を連鎖の根に使っているので、旧タグの値も受理する必要がある。
5. **REFRESH-INPUT の再試行（冪等）**: 保存済み receipt.input_digest と、再試行時に新タグで作る request_digest が一致しない。クラッシュ後の同一 event 再実行で AttentionReplayConflict になる可能性がある。旧 request_digest を作るには、PROJECTION / WM-ROW / R13-ROW / SOURCE-WITNESS / GLOBAL-EMOTION を含む旧タグ一式での再計算が要る。Attention 全タグを「ファミリー単位」で旧新切替する設計が必要。
6. **MOTIVATION / GOAL / COMMITMENT の EVENT input_digest（冪等）**: 同一 event_id の再送は保存済み input_digest と再計算値を比較する。EVIDENCE / CANDIDATE / ADMISSION / TRANSITION の digest を内包するので、それらのタグを先にフリップすると再送が衝突になる。EVENT だけ先にフリップしても、内包 digest が旧タグなら一致する。順序は内側から外側へ。
7. **ATTENTION-PROMPT-RENDER**（`hiori/persona/attention_prompt.py:65`）はスコープ外だが、policy 系 4 タグと WM-ROW / R13-ROW / PROMPT-INPUT を import して再計算・検証する（persona/attention_prompt.py:15, 16, 41, 417, 464, 507）。N のタグを先に新綴りにすると persona 側と食い違うので、同時に切替える。
8. **ゴールデン**: hex ダイジェストのゴールデンはない。固定されているのは次の 3 件のみ。
   - test_attention_adapters.py:286（WM-ROW のリテラルタグ）
   - test_r16_u2a_source_owner.py:177（MOTIVATION-EVIDENCE のリテラルタグ）
   - test_r13_contract_bounds.py:130-134（TYPED-EVIDENCE-WITNESS を定数 import で再計算）
   他の多くのテストは定数経由で再計算するため、フリップで通る。ただし 2 件のリテラルを更新しないと落ちる。tests/test_hiori_namespace.py:44-49 は R12 / R10 の旧タグ存在を確認している（本スコープの R13 / R14 はなし）。
9. **未確認事項**:
   - `r18` の `SourceRole.GOAL/COMMITMENT` の三つ組（goal_digest 等）が永続 DB に入り、現在値と比較されるかは未確認（intent_issuer.py:561-568 の参照のみ）。
   - r16 / r19 の永続スキーマ内で goal_id / commitment_id が主キーになっているかは追っていない（スコープ外）。
   - AgentState 全体の外側ハッシュ（journal after_digest 等）が `r13_state` / `attention_state` の JSON を含むかは未確認。含む場合、旧状態を再保存しない限りは影響しない。
