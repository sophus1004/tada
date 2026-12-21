// 평가 모듈 API의 모양. 이름은 백엔드(modules/evaluation/schemas.py)와 같다.
import type { SourceCreate } from '@/system/types'

// 검사 이름 (backend rules.CheckKey). 1 시험지 · 2 채점
export type CheckKey =
  | 'contaminated'
  | 'duplicate'
  | 'tool_format'
  | 'gold_suspect'
  | 'unjudged'
  | 'failure_skew'
  | 'too_easy'
  | 'agreement'
  | 'order_flip'
  | 'length_bias'
  | 'rater_agreement'
  | 'unlabeled_hard'
  | 'failure_examples'

// 등급
export type Grade = 'good' | 'warn' | 'bad'

// 등급 매기는 방식: any 하나라도 심각 · warn_any 하나라도 주의 · rate 비율 · share 몫(넘으면 주의) · floor 지표(아래로 떨어지면 주의 · 심각)
export type GradeKind = 'any' | 'warn_any' | 'rate' | 'share' | 'floor'

// 고치는 쪽
export type Who = 'rule' | 'decision_model' | 'llm' | 'human'

// 단계 질문 (backend models.Question). outcome은 과제 성공
export type Question =
  | 'outcome'
  | 'right_tool'
  | 'args_grounded'
  | 'confirm'
  | 'read_result'
  | 'answer_grounded'
  | 'format'
  | 'other'

// 검사 · 검토 큐의 단위: 과제 · 실행 · 실패 유형
export type Unit = 'task' | 'run' | 'type'

// 가져올 것: 실행 기록 · 대조할 학습 데이터
export type ImportKind = 'runs' | 'reference'

// 지표를 잰 채점기: 분석의 판정 모델 판정 · 가져온 점수
export type JudgeName = 'decision_model' | 'import'

export interface DatasetSummaryRead {
  id: number
  name: string
  description: string | null
  // 평가에 쓰는 과제 · 원본 실행 · 사람 정답이 있는 실행
  task_count: number
  run_count: number
  judged_count: number
  // 문제(형식 · 판정 전)가 남은 실행 수 · 평가에서 뺀 과제 수
  problem_count: number
  trash_count: number
  // 채점기 ↔ 사람 일치 · 순서 뒤집힘 (분석이 있을 때, 0~1)
  agreement: number | null
  order_flip: number | null
  importing: boolean
  created_at: string
  updated_at: string
}

// 데이터셋 설정: 사람에게 넘길 확률 범위
export interface SettingsRead {
  handoff_low: number
  handoff_high: number
}

export type SettingsUpdate = SettingsRead

export interface DatasetRead extends DatasetSummaryRead {
  settings: SettingsRead
  // 대조할 학습 데이터 글 수 · 만든 실패 수
  reference_count: number
  synthetic_count: number
}

// ---------- 필드 맞춤 · 가져오기 ----------

export interface FieldMapping {
  kind: ImportKind
  messages: string | null
  tools: string | null
  task: string | null
  task_key: string | null
  run_key: string | null
  outcome: string | null
  failed_step: string | null
  failure: string | null
  rater: string | null
  reason: string | null
  judge_score: string | null
  text: string | null
}

export interface MappingSuggestCreate {
  columns: string[]
}

export interface ImportCreate extends SourceCreate {
  dataset_id: number | null
  new_dataset_name: string | null
  mapping: FieldMapping
}

// ---------- 진단 ----------

export interface CheckRead {
  key: CheckKey
  // 흐름 단계: 1 시험지 · 2 채점
  stage: number
  unit: Unit
  // 문제가 남은 수 (지표면 그 지표가 걸린 수)
  count: number
  // 비율의 분모
  total: number
  // 비율 · 몫 · 지표 값 (0~1)
  rate: number
  // 그대로 둔 수
  kept: number
  // 덧붙인 낱말 (가장 큰 실패 유형 · 모자란 유형들)
  detail: string
  grade: Grade
  kind: GradeKind
  good_max: number
  warn_max: number
  who: Who[]
  // 과제 결정 (exclude · merge · keep). 실행 검사는 비어 있다(사람 판정을 적는다).
  actions: string[]
  // 채점기를 재는 지표인지 (지금 단계를 붙잡지 않고 내보내기를 막지 않는다)
  metric: boolean
}

export interface WaitingRead {
  key: CheckKey
  stage: number
  reason: string
}

export interface OverviewRead {
  dataset_id: number
  tasks: number
  runs: number
  judged: number
  synthetic: number
  references: number
  trashed: number
  judge: JudgeName | null
  judge_name: string | null
  raters: number
  checks: CheckRead[]
  waiting: WaitingRead[]
  // 흐름의 지금 단계: 1 시험지 · 2 채점 · 3 내보내기
  now_stage: number
  computed_at: string
}

// ---------- 과제 · 실행 ----------

export interface ToolCall {
  id?: string
  type?: string
  function?: { name?: string; arguments?: unknown }
}

export interface MessageRead {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string
  tool_calls: ToolCall[] | null
  tool_call_id: string | null
}

export interface VerdictRead {
  id: number
  // human · rule · import · decision_model · llm
  judge: string
  rater: string | null
  question: Question
  // 메시지 자리 (0부터). 과제 성공이면 실패한 단계(없으면 null)
  step: number | null
  choice: string
  // 순서를 바꿔 물은 답 (판정 모델 · LLM)
  flipped: string | null
  probability: number | null
  reason: string | null
  created_at: string
}

// 사람 정답
export interface GoldRead {
  outcome: 'success' | 'fail'
  step: number | null
  failure: Question | null
  rater: string | null
  reason: string | null
  at: string
}

// 채점기 · LLM이 본 결과
export interface SuggestRead {
  outcome: 'success' | 'fail' | null
  probability: number | null
  flipped: boolean
  step: number | null
  failure: Question | null
  judge: string | null
}

export interface StepProblemRead {
  turn: number | null
  text: string
}

export interface RunRead {
  id: number
  dataset_id: number
  task_id: number
  task_text: string
  task_key: string | null
  run_key: string | null
  messages: MessageRead[]
  tools: Record<string, unknown>[] | null
  // original · synthetic
  source: string
  synthetic_of: number | null
  problems: CheckKey[]
  step_problems: StepProblemRead[]
  verdicts: VerdictRead[]
  gold: GoldRead | null
  raters: GoldRead[]
  suggest: SuggestRead | null
  llm: SuggestRead | null
  trashed: boolean
  extra: Record<string, unknown>
  created_at: string
}

export interface RunListItemRead {
  id: number
  task_id: number
  task_text: string
  steps: number
  answer_length: number
  source: string
  gold: 'success' | 'fail' | null
  gold_step: number | null
  judge: 'success' | 'fail' | null
  judge_probability: number | null
  problems: CheckKey[]
  trashed: boolean
}

export interface RunPageRead {
  items: RunListItemRead[]
  total: number
  limit: number
  offset: number
}

export interface RunQuery {
  status?: 'active' | 'trash'
  problem?: CheckKey | 'any' | 'none' | null
  source?: 'original' | 'synthetic' | 'all'
  q?: string | null
  limit?: number
  offset?: number
}

export interface TaskRunRead {
  id: number
  source: string
  gold: string | null
  judge: string | null
}

export interface ContaminationRead {
  reference_id: number
  text: string
  // ngram · paraphrase · similar
  method: string
  coverage: number | null
  similarity: number | null
}

export interface PartnerRead {
  task_id: number
  text: string
  similarity: number | null
  trashed: boolean
}

export interface TaskRead {
  id: number
  dataset_id: number
  text: string
  task_key: string | null
  source: string
  trashed: boolean
  kept: CheckKey[]
  problems: CheckKey[]
  runs: TaskRunRead[]
  contamination: ContaminationRead | null
  partners: PartnerRead[]
}

export interface ReviewQueueRead {
  check: CheckKey
  unit: 'task' | 'run'
  ids: number[]
  total: number
}

export interface VerdictCreate {
  outcome: 'success' | 'fail'
  step?: number | null
  failure?: Question | null
  reason?: string | null
  check?: CheckKey | null
}

export type TaskAction = 'exclude' | 'merge' | 'keep'

export interface TaskDecisionCreate {
  check: CheckKey
  action: TaskAction
}

export interface TaskBulkUpdate {
  ids: number[]
  action: 'exclude' | 'restore'
}

export interface ChangeRead {
  id: number
  task_id: number | null
  run_id: number | null
  check_key: CheckKey | null
  // exclude · merge · keep · verdict · fail · synth
  action: string
  created_at: string
  undone_at: string | null
}

export interface ChangedRead {
  changed: number
}

export interface RunDecisionRead {
  run: RunRead
  change: ChangeRead
}

export interface TaskDecisionRead {
  task: TaskRead
  change: ChangeRead
}

// ---------- 분석 ----------

export interface AnalysisChecks {
  embedding?: { status: 'done' | 'not_connected' | 'failed'; model?: string; detail?: string }
  near?: { pairs: number }
  contamination?: { done: boolean; by?: 'ngram' | 'embedding' | 'llm'; ngram?: number; semantic?: number }
  decision_model?: { status: 'judged' | 'not_connected' | 'failed'; model?: string; detail?: string; sampled?: boolean }
}

export interface AnalysisRead {
  id: number
  dataset_id: number
  status: 'queued' | 'running' | 'done' | 'failed' | 'canceled'
  task_count: number
  run_count: number
  checks: AnalysisChecks
  job_id: number | null
  error: string | null
  created_at: string
  finished_at: string | null
}

export interface AnalysisStateRead {
  done: AnalysisRead | null
  run: AnalysisRead | null
  outdated: boolean
}

// ---------- 채점기 검증 ----------

export interface QuestionStatRead {
  question: Question
  judged: number
  compared: number
  agreement: number | null
  flip_rate: number | null
  top_tool: string | null
  top_tool_count: number
}

export interface ConfusionRead {
  judge_success_human_success: number
  judge_success_human_fail: number
  judge_fail_human_success: number
  judge_fail_human_fail: number
}

export interface CalibrationBinRead {
  low: number
  high: number
  count: number
  predicted: number
  actual: number
}

export interface CurvePointRead {
  handoff: number
  error: number
}

export interface BandRead {
  low: number
  high: number
  handoff: number
  error: number
  count: number
}

export interface ValidationRead {
  judge: JudgeName | null
  judge_name: string | null
  compared: number
  agreement: number | null
  flip_rate: number | null
  calibration_error: number | null
  rater_agreement: number | null
  questions: QuestionStatRead[]
  confusion: ConfusionRead
  calibration: CalibrationBinRead[]
  curve: CurvePointRead[]
  band: BandRead | null
}

// ---------- 내보내기 ----------

// 평가셋 · 단계 판정 · 판정기 SFT · 에이전트 SFT · 단계 쌍 DPO · 신뢰도 보고
export type ExportFormat =
  | 'eval_jsonl'
  | 'steps_jsonl'
  | 'judge_sft_jsonl'
  | 'agent_sft_jsonl'
  | 'agent_dpo_jsonl'
  | 'report_md'

export interface ExportCreate {
  formats: ExportFormat[]
}

export interface ExportFileRead {
  format: ExportFormat
  file_name: string
  rows: number
  unit: 'run' | 'step' | 'pair' | 'report'
  blocked: boolean
}

export interface ExportCheckRead {
  key: CheckKey
  count: number
  grade: Grade
}

export interface ExportPreviewRead {
  line: string
  files: ExportFileRead[]
  checks: ExportCheckRead[]
  blocked: boolean
}

// ---------- LLM 에이전트 ----------

export type { HelperStateRead } from '@/system/types'

// 되돌린 결과
export interface HelperUndoRead {
  reverted: number
  skipped: number
}
