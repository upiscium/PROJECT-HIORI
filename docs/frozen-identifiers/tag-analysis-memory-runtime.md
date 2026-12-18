# ハッシュドメインタグ分類: memory / runtime / belief / experience / cognition / persona / working_memory_contracts

対象: `hiori/` のうち上記範囲 (r15-r19, motivation, attention, metacognition は対象外)。ブランチ rebuild/develop。コードを読んで判定した (実行はしていない)。

## サマリ

異なるタグ(定数)の数: **29**

| 区分 | 件数 | 内訳 |
|---|---|---|
| I (identity/key) | 3 | BELIEF_ID, MODEL_KEY, CHAT_SESSION |
| I+C | 2 | BELIEF_PROPOSITION, WM item id |
| V (検証のみ) | 1 | BELIEF_SYSTEM |
| V+C | 22 | belief 3, experience 2, episodic 3, experience-participant 1, semantic 4, session-turn 1, event-journal 8 |
| E (一時) | 1 | ATTENTION-PROMPT-RENDER |

| 反転の安全性 | 件数 | 内訳 |
|---|---|---|
| S (両タグ検証のみで可) | 16 | belief 4, experience 2, episodic 3, exp-participant 1, semantic 4, session-turn 1, startup-aggregate 1 |
| A (旧ID併算/エイリアス要) | 3 | BELIEF_ID, MODEL_KEY, CHAT_SESSION |
| X (明示的バージョニング/移行設計要) | 9 | event-journal 8のうち startup-aggregate 以外の7 (V1-V4, ARCHIVE_ROOT, HISTORY_R07, HISTORY_ATTESTATION)、BELIEF_PROPOSITION、WM item id |
| N (不要) | 1 | ATTENTION-PROMPT-RENDER |

(合計 16+3+9+1 = 29。event-journal は 8 定数: V1-V4, ARCHIVE_ROOT, HISTORY_R07, HISTORY_ATTESTATION は X、STARTUP_AGGREGATE は S。)

重要な共通注意:
- 「S」と書いたものも、現状コードは多くが `__post_init__` / コンストラクタで自分の(現行)ドメインでダイジェストを再計算し保存値と比較している。両タグ許容にするには「保存値を信じて、旧/新のどちらかで再計算一致を確認し、保存値をそのまま保持する」コード変更が必要 (単に定数を足すだけでは不可)。特に episodic / experience / semantic / belief は、再構築したオブジェクトの `operation_digest` / `record_digest` が新タグで再計算された値に置き換わると、後続の episode_id (uuid5 入力)・journal の operation_digest・次リビジョンの previous_revision_digest とずれる。
- 書込タグを反転した後は旧バイナリで新レコードを検証できない (journal は record hash 不一致 -> 整合性エラーで起動拒否)。ロールバック不可になる点は全タグ共通。
- `tests/test_hiori_namespace.py::test_authoritative_domain_constants_use_hiori_namespace` が (名前に反して) 旧綴りの定数テキストを全面的にピン留めしている。反転のたびに更新が必要 (ARCHIVE_ROOT / HISTORY_* / V4 / BELIEF_ID / BELIEF_SYSTEM / ATTENTION-PROMPT は未ピン)。
- 参考: `identity/origin.py`, `identity/value_system.py` (`suzka.identity.*/v1`) と `cognition/surprisal_calculator.py` は既にデュアルドメイン機構を持つ (grep 正規表現の対象外のため表には MODEL_KEY のみ載せた)。`runtime/degraded_continuation.py:543` の `suzka.dc.manifest.v1` も正規表現対象外。

## 表

凡例: ダイジェスト行 = 該当ハッシュ計算箇所。テストは `tests/` 配下。「NS」= test_hiori_namespace.py (タグ文字列ピン)。

| tag (定数名 : タグ文字列) | file:line | 何をハッシュするか | 永続化先 | 区分 | 安全性 | golden テスト |
|---|---|---|---|---|---|---|
| BELIEF_PROPOSITION_DOMAIN : `PROJECT-SUZKA:R12:BELIEF-PROPOSITION:V1` | belief/records.py:99 (使用 245, 286) | 命題の canonical_text -> `proposition_digest` | AgentState スナップショット(JSON/WAL) `proposition_digest`。さらに belief_id・admission/record digest の入力 | I+C | X | test_belief_contract.py:33 (リテラルgolden)、NS |
| BELIEF_ADMISSION_DOMAIN : `PROJECT-SUZKA:R12:BELIEF-ADMISSION:V1` | belief/records.py:100 (使用 374) | admission payload -> `admission_digest` | AgentState スナップショット `subject_admission.admission_digest`。record digest に入る | V+C | S | test_belief_contract.py:86、NS |
| BELIEF_REVISION_DOMAIN : `PROJECT-SUZKA:R12:BELIEF-REVISION:V1` | belief/records.py:101 (使用 558,562) | revision レコード -> revision `record_digest` | AgentState `revision_history[].record_digest`。次 revision の previous_revision_digest として連鎖、record digest にも入る | V+C | S | リテラルgoldenなし、NS |
| BELIEF_RECORD_DOMAIN : `PROJECT-SUZKA:R12:BELIEF-RECORD:V1` | belief/records.py:102 (使用 776,780) | BeliefRecord 全体 -> `record_digest` | AgentState `record_digest`。system authority_digest の入力 | V+C | S | リテラルgoldenなし、NS |
| BELIEF_ID_DOMAIN : `PROJECT-SUZKA:R12:BELIEF-ID:V1` | belief/system.py:41 (使用 80) | proposition_digest -> `belief-<sha256>` | AgentState のレコードID/ソートキー。`_require_new_identity` (system.py:725,813) と propose (332) が入力から再計算して比較/生成 | I | A | NS にも未ピン。リテラルgoldenなし |
| BELIEF_SYSTEM_DOMAIN : `PROJECT-SUZKA:R12:BELIEF-SYSTEM:V1` | belief/system.py:42 (使用 129) | 全 record_digest 列 -> `authority_digest` | AgentState `authority_digest`。復元時 agent_state.py:2768 で再計算比較 | V | S | NS にも未ピン。リテラルgoldenなし |
| MODEL_KEY_DOMAIN : `PROJECT-SUZKA:R10:CALIBRATION-MODEL:V1` (MODEL_KEY_DOMAINS は旧+`PROJECT-HIORI:...` の2要素を既に保持) | cognition/surprisal_calculator.py:21,23 | [provider, model_id] -> `model.<sha256>` (較正キー) | AgentState の較正エントリ `model_key`。体験レコード model_key にも | I | A | test_identity_dual_domain.py:196,424,444、NS |
| _EXPERIENCE_DOMAIN : `PROJECT-SUZKA:R12:EXPERIENCE:V1` | experience/records.py:33 (使用 652,656) | ExperienceRecord 全体 -> `experience_record_digest` | Experience ストア(私設ファイル) record_digest / previous_record_digest / anchor_record_digest、compaction ファイル、pending operation の expected_record_digest | V+C | S | リテラルgoldenなし、NS |
| _EXPERIENCE_REVISION_DOMAIN : `PROJECT-SUZKA:R12:EXPERIENCE-REVISION:V1` | experience/records.py:34 (使用 493,497,550) | リビジョン -> revision `record_digest` | リビジョンJSON(`N.json`)の `record_digest`。次リビジョンの previous_revision_digest・record digest に連鎖。store 読込時 experience_store.py:182 で再計算比較 | V+C | S | リテラルgoldenなし、NS |
| _OPERATION_HASH_DOMAINS[1] : `PROJECT-SUZKA:R07:MEMORY-EPISODIC:V1` | memory/episodic_participant.py:49 (使用 132) | EpisodicWrite(schema 1) -> `operation_digest` | EventJournal レコード `required_participants[].operation_digest`、pending ファイル `.r07-episodic-pending/<tx>.json`。episode_id (uuid5) の入力 | V+C | S | test_episodic_provenance.py:49 (LEGACY_V1_DIGEST/EPISODE_ID)、NS |
| _OPERATION_HASH_DOMAINS[2] : `PROJECT-SUZKA:R07:MEMORY-EPISODIC:V2` | 同 :50 | 同(schema 2, provenance付き) | 同上 | V+C | S | test_episodic_provenance.py:64、NS |
| _OPERATION_HASH_DOMAINS[3] : `PROJECT-SUZKA:R07:MEMORY-EPISODIC:V3` | 同 :51 | 同(schema 3, loss None 許容) | 同上 | V+C | S | NS のみ |
| _OPERATION_DOMAIN (experience) : `PROJECT-SUZKA:R12:EXPERIENCE-PARTICIPANT:V1` | memory/experience_participant.py:61 (使用 197) | ExperienceOperation -> `operation_digest` | Journal required_participants、Experience ストア entry `operation_digest`、pending/receipt ファイル。再計算比較 273,302,420,447 | V+C | S | NS のみ |
| SEMANTIC_CONTENT_DOMAIN : `PROJECT-SUZKA:R12:SEMANTIC-CONTENT:V1` | memory/semantic_lifecycle.py:82 (使用 194) | semantic_content -> `content_digest` | Semantic ストアのリビジョンJSON、Chroma db2 メタデータ `semantic_content_digest`。revision_digest の入力。構築時 446 で再計算比較 | V+C | S | test_semantic_lifecycle_contract.py:48 (リテラルgolden)、NS |
| SEMANTIC_PROVENANCE_DOMAIN : `PROJECT-SUZKA:R12:SEMANTIC-PROVENANCE:V1` | 同 :83 (使用 362,384) | provenance -> `provenance.digest` | リビジョンJSON、Chroma メタデータ `semantic_provenance_digest`。revision_digest に入る | V+C | S | NS のみ |
| SEMANTIC_REVISION_DOMAIN : `PROJECT-SUZKA:R12:SEMANTIC-REVISION:V1` | 同 :84 (使用 531,535) | リビジョン -> `revision_digest` | リビジョンJSON、Chroma メタデータ `semantic_revision_digest`。次リビジョンの previous_revision_digest、participant の expected_revision_digest | V+C | S | NS のみ |
| _OPERATION_DOMAIN (semantic) : `PROJECT-SUZKA:R12:SEMANTIC-PARTICIPANT:V1` | memory/semantic_participant.py:59 (使用 209) | SemanticBatchOperation -> `operation_digest` | Journal required_participants、pending/receipt ファイル | V+C | S | NS のみ |
| _ATTENTION_PROMPT_RENDER_DOMAIN : `PROJECT-SUZKA:R14:ATTENTION-PROMPT-RENDER:V1` | persona/attention_prompt.py:66 (使用 88,175) | プロンプト描画 payload -> `rendered_digest` | なし。docstring に "ephemeral"、payload は main_loop/prompt_builder 内で使うのみ。persona 外で `rendered_digest` を参照する箇所なし (attention 側は別ドメインの evidence) | E | N | NS 未ピン。test_attention_prompt.py にリテラルgoldenなし |
| _CHAT_SESSION_DOMAIN : `PROJECT-SUZKA:R09:CHAT-SESSION:V1` | runtime/chat_context.py:22 (使用 134) | client_session_id -> context_id `conversation.session.<sha256>` | AgentState の ContextFrame ID。リクエスト毎に再計算して registry を引く(解決キー) | I | A | test_chat_context.py:77 (タグをリテラルで再計算)、NS |
| _HASH_DOMAIN_V1 : `PROJECT-SUZKA:event-journal:v1` | runtime/event_journal.py:40 (選択 3897-3903) | schema_version==1 の journal 行 -> `record_hash` | Journal JSONL の `record_hash`。`previous_record_hash` が次行の被ハッシュ内容に入る | V+C | X | test_event_journal.py:1336 (v1/v2 の record_hash リテラルgolden)、NS |
| _HASH_DOMAIN_V2 : `...:event-journal:v2` | 同 :41 | schema 2 行 | 同上 | V+C | X | test_event_journal.py:1336、NS |
| _HASH_DOMAIN_V3 : `...:event-journal:v3` | 同 :43 | schema 3 行 | 同上 | V+C | X | NS のみ |
| _HASH_DOMAIN_V4 : `...:event-journal:v4` | 同 :44 | schema 4 行(現行) | 同上 | V+C | X | test_event_journal_v4_rollover.py:578 (タグをリテラルで再計算)。NS 未ピン |
| _ARCHIVE_ROOT_DOMAIN : `SUZKA:R07:JOURNAL-ARCHIVE:V1` (PROJECT- 接頭辞なし) | 同 :45 (使用 6009) | アーカイブ範囲の全 record_hash を連結 -> `archived_root` | COMPACTION レコードの `compaction.archived_root`(=journal レコード自身の被ハッシュ内容)。検証 6282 | V+C | X | なし。NS 未ピン |
| _HISTORY_R07_DOMAIN : `PROJECT-SUZKA:R07:SUBJECT-HISTORY-R07-LAYER:V1` | 同 :52 (使用 6250) | [previous_digest, タプル列] -> `history_r07_digest` (層連鎖) | COMPACTION レコード `compaction.history_r07_digest`。次の compaction が previous として入力に使う(層ごとの連鎖)。検証 6327 | V+C | X | なし。NS 未ピン |
| _HISTORY_ATTESTATION_DOMAIN : `PROJECT-SUZKA:R07:SUBJECT-HISTORY-ATTESTATION:V1` | 同 :53 (使用 291) | attestation モデル -> `attestation_hash` | COMPACTION レコード内 `history_attestation`。次の attestation の `previous_attestation_hash` として連鎖 (event_journal 2541, 6352。r16/history_attestation.py:147 も参照) | V+C | X | なし。NS 未ピン |
| _STARTUP_AGGREGATE_DOMAIN : `PROJECT-SUZKA:R07:STARTUP-PARTICIPANT-AGGREGATE:V1` | 同 :65 (使用 1461) | 参加者のトランザクション集合 -> 起動時 `operation_digest` | Journal の recovery レコード required_participants。state_recovery.py:565 と startup_reconciliation.py:911 で再計算し比較 | V+C | S | NS のみ |
| _SESSION_HASH_DOMAIN : `PROJECT-SUZKA:R07:SESSION-TURN:V1` | runtime/session_participant.py:25 (使用 53) | SessionTurnOperation -> `operation_digest` | Journal required_participants のみ。同一プロセス内の prepare/finalize で binding と比較 (138)。再起動後は旧ターンを再構築しない (inspect_reset_session_operation) | V+C | S | NS のみ |
| _ITEM_ID_DOMAIN : `suzka-working-memory-item-v1` (`PROJECT-` 接頭辞なし・小文字) | working_memory_contracts.py:20 (使用 204-209) | (source_kind, source_id) -> `wm-<sha256>` | AgentState スナップショット `working_memory.items[].item_id` (agent_state.py:293-323 は再計算と厳密一致を要求)。WM 復元 (runtime/working_memory.py:94)、admit の dict キー (147)、forget、attention の candidate_id (attention/adapters.py:158, main_loop.py:2477,2523) | I+C | X | test_agent_state_context.py:141,166; test_r14_source_contract_imports.py:51,120,187; test_working_memory.py:616、NS |

## 人間の判断が必要 / リスク

1. **EventJournal (最大リスク)**。hash 連鎖は被験者の全履歴。
   - リーダがどのドメインを使うかの決め方: `EventJournal._record_hash` (event_journal.py:3834-3903) は、レコード自身の `schema_version` (1/2/3/4。被ハッシュ内容に含まれ、`Literal[1,2,3,4]`) だけで V1-V4 を選ぶ。旧/新を示すマーカーは行内に存在しない。schema は単調非減少 (downgrade は 4640 付近で拒否)、v1->v2->v3->v4 は明示的な migration レコード(CHECKPOINT)で進む。
   - 検証箇所: セグメント検証 4329 (`_record_hash(record) != record.record_hash`)、compaction の `carried_records` 5993 と 4746、`_make_record` 3823 (書込)。アーカイブ `*.jsonl.gz` (chmod 0400) には旧タグで検証すべき旧レコードが永久に残り、再書換不可。
   - 選択肢は (a) schema 5 を新設し v4->v5 の migration レコード(v4 と同じ手順)で新タグへ切替、または (b) schema 4 のまま「行ごとに新旧両方で再計算」。(b) は schema がタグ種別を示さないので任意の行で両方許容となり、ドメイン分離が弱まり、かつ旧バイナリが以後のレコードを読めない。いずれも設計が必要 (X)。実装はグローバルに散らばる `_record_hash` 呼び出し (carried records、compaction 検証、検証キャッシュ `_segment_cache`/`_verifier_state`) の全てを両タグ対応にすることが必要。
   - 連鎖: `previous_record_hash` は保存値を使うため、新タグで書き始めても過去の行は書き換わらない (C は「保存値を入力とする」意味)。ただし schema 4 の hash は `model_dump` 全体を含み、v4 migration anchor 等も保存値参照。
   - `_ARCHIVE_ROOT_DOMAIN` は compaction レコードに `archived_root` として保存され (レコード自身のハッシュに入る)、`_verify_declared_compaction` (6282) が再計算比較。`_HISTORY_R07_DOMAIN` は層ごとに previous digest を入力にして連鎖 (6327)、`_HISTORY_ATTESTATION_DOMAIN` の `attestation_hash` も previous に連鎖し、r16 側 (範囲外) も参照。旧 compaction の再検証には旧タグ、新 compaction には新タグが必要 (行にタグ種別なし)。3 つとも journal の方式と同時に決める。
   - `ARCHIVE_ROOT` は `PROJECT-` 接頭辞がない独自綴り (`SUZKA:R07:...`)、WM は `suzka-working-memory-item-v1` と綴りも異なる。新綴りへの対応表を別途決める必要あり。
2. **STARTUP_AGGREGATE** (journal 内、S と判定): recovery レコードに保存した aggregate digest を state_recovery.py:565 で再計算比較する。旧タグで書かれた未完了 recovery を新タグのコードが検証すると "startup transaction coverage changed" で停止するので両タグ許容が必須。この digest が participant 側の永続キーとして使われるかは、`from_pending` 経路 (startup_reconciliation.py:911-975) を追ったが確認しきれていない(不明)。
3. **WM item id (`wm-...`)**: 永続 AgentState スナップショットが再計算との厳密一致を要求 (agent_state.py:320-323, working_memory.py:94)、admit が再計算した ID で dict を引くため、反転すると同じソースが別 ID の重複項目になる。さらに attention の candidate_id (範囲外) に連鎖し、attention の digest も変わる。推奨は「WM id のタグは反転せず保持」か、全箇所で旧 ID を併算・エイリアス化する設計 (X)。
4. **BELIEF_PROPOSITION / BELIEF_ID**: `proposition_digest` は frozen dataclass の `__post_init__` で固定計算され外から指定できない。反転すると同一命題が別 digest -> 別 belief_id (belief_id は digest から導出) となり、重複 Belief ができる。モデル全体(admission/revision/record/system digest も連鎖)の設計変更が要る。BELIEF_ID だけ反転しても既存 ID と不一致になる (A)。
5. **MODEL_KEY**: 復元は旧キー(エイリアス)を既に受理する (`restorable_keys`, main_loop.py:478-479) が、書込/承認キーは新キーのみで `sample()` は承認キーのみ。反転すると旧キー配下の較正統計 (count/mean/m2) は更新されず、新キーは count 0 から再開する (較正の連続性が失われる)。旧エントリの引き継ぎ(マージ)方針が必要。
6. **S と判定した V+C 群 (episodic/experience/semantic/belief 3種/session)**: 両タグ検証だけで足りるのは、保存済みダイジェストを再計算せず保持する場合に限る。現状は `MemoryEpisodicParticipant.__init__` (episodic_participant.py:149) などがコンストラクタで現行ドメインで再計算するので、旧 journal の digest で `from_pending` / `_operation_from_record` (757) を再構築するコード変更が必須。episode_id は `uuid5([tx, participant_id, operation_digest])` なので、保存された旧 digest を保持しないと episode_id がずれ、Chroma の既存レコードと食い違う。
7. **golden/ピン留めテスト**: NS は全ドメインの旧綴りを固定しているため、段階移行の各ステップで期待値の更新方針 (旧+新の両方を表明) が必要。リテラル golden が旧タグ依存: test_belief_contract.py (33,86)、test_semantic_lifecycle_contract.py:48、test_episodic_provenance.py (49,64)、test_event_journal.py:1336 (v1/v2)、test_agent_state_context.py:141,166、test_r14_source_contract_imports.py、test_working_memory.py:616、test_event_journal_v4_rollover.py:578、test_chat_context.py:77、test_identity_dual_domain.py。ダイジェスト値自体は「旧タグ読取互換」の回帰として残すのが望ましい。
8. 本調査の限界: ランタイム実行・テスト実行はしていない。範囲外 (r15-r19, attention, motivation, metacognition) への連鎖 (attention candidate_id、r16 history attestation、r13 model-key domain `R13_MODEL_KEY_DOMAINS`) は存在を確認したのみで、深掘りしていない。
