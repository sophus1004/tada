// 검색 모듈 API의 입출력 모양. 백엔드(src/tada/modules/retrieval/schemas.py)와 이름·모양이 같다.
// JSON 이름은 snake_case 그대로 쓴다. 시각은 ISO 문자열이다.
// 올린 파일·허깅페이스 미리 보기·데이터셋 목록·가져오기 기록·에이전트 실행의 모양은 system/types.ts에 있다.
import type { Grade } from '@/system/diagnosis/grades'
import type { BaseModelRead, HelperRunRead, SourceCreate, TrainingSplitRead } from '@/system/types'

// ---------- 공통 값 ----------

// 원본의 모양: 문서만 · 쌍 · MRC · 세 쌍 · 점수. 모양이 흐름의 입구 단계를 정한다.
export type Shape = 'documents' | 'pair' | 'mrc' | 'triplet' | 'scored'

// 질의 출처
export type QuerySource = 'original' | 'synthetic' | 'human' | 'helper'

// 판정 출처
export type JudgmentSource = 'original' | 'mined' | 'synthetic' | 'helper' | 'human'

// 질의를 학습에서 뺀 이유
export type ExcludeReason = 'manual' | 'duplicate' | 'helper'

// 제안 종류: 거짓 오답 · 빠진 정답 · 정답 의심
export type SuggestionKind = 'false_negative' | 'missing_positive' | 'suspect_positive'

// 제안 판단
export type SuggestionDecision = 'accepted' | 'kept'

// 뜻 분석 상태
export type AnalysisStatus = 'queued' | 'running' | 'done' | 'failed' | 'canceled'

// 목록의 상태 거르기: 휴지통 밖 전체 · 학습에 씀 · 학습에서 뺌 · 휴지통
export type StatusFilter = 'active' | 'included' | 'excluded' | 'trash'

// 질의 문제 거르기 (진단 검사 이름)
export type QueryProblem =
  | 'no_positive'
  | 'short_long'
  | 'conflict'
  | 'duplicate'
  | 'context'
  | 'easy_pair'
  | 'suspect'
  | 'false_negative'
  | 'missing'
  | 'no_negative'
  | 'same_negative'
  | 'easy_negative'
  | 'split_leak'

// 질의의 학습 · 평가 분할

// 질의의 정답 모양: 하나 · 한 원문 · 같은 글 반복 · 여러 원문
export type AnswerShape = 'single' | 'one_origin' | 'repeated' | 'scattered'

// 문서 문제 거르기 (repeat = 고르지 않은 반복 구간이 든 문서)
export type DocumentProblem = 'broken' | 'repeat' | 'long' | 'duplicate' | 'near' | 'pick'

// 문서 쓰임 거르기
export type DocumentUse = 'positive' | 'negative' | 'unused'

// 여러 줄을 바꾼 수
export interface ChangedRead {
  changed: number
}

// ---------- 필드 맞춤 · 가져오기 ----------

// 필드 맞춤: 모양과 어느 열이 무엇인지. 못 고른 칸은 null
export interface FieldMapping {
  shape: Shape
  text: string | null
  query: string | null
  positive: string | null
  negatives: string[]
  document: string | null
  score: string | null
  answer: string | null
  title: string | null
  doc_key: string | null
  // 머리말 칸들 (학습 글 머리말에 붙는 값) · 원문 칸 (같은 값이면 한 원문의 조각)
  header_columns: string[]
  group_column: string | null
  // 원문 속성 칸들 (값을 문서에 두고 코퍼스 내보내기에 싣는다)
  attribute_columns: string[]
  // 분할 칸 (질의가 있는 모양만, 값마다 분할 하나 · 넣을 분할은 가져오기 입력의 split_plan)
  split: string | null
}

// POST /retrieval/mapping/suggest
export interface MappingSuggestCreate {
  columns: string[]
}

// POST /retrieval/imports (분할 칸 · 허깅페이스 분할 이름으로 질의의 학습 · 평가를 정한다)
export interface ImportCreate extends SourceCreate {
  dataset_id: number | null
  new_dataset_name: string | null
  mapping: FieldMapping
}

// ---------- 데이터셋 · 설정 ----------

export interface SettingsRead {
  shape: Shape
  // 뜻 분석과 오답 찾기에 쓸 모델명. null이면 기본 임베딩 모델
  target_model: string | null
  query_max_tokens: number
  doc_max_tokens: number
  negatives: number
  mine_rank_from: number
  mine_rank_to: number
  mine_margin: number
  // 질의마다 모아 두는 오답 풀
  negative_pool: number
  // 학습 글 머리말에 구획 경로 · 질의 만들기 되찾기 거르기 · 쉬운 쌍 상한(몫)
  section_header: boolean
  round_trip: boolean
  easy_pair_cap: number
  // 가장 최근 오답 훑기 결과 (없으면 빈 객체) · 반복 구간을 살핀 시각
  negative_scan: NegativeScanRead | Record<string, never>
  scanned_at: string | null
  // 에이전트 실행 설정: 문서 나누기 오버랩(토큰, 0 = 없음) · 청크마다 질의 수 · 질문형 몫(%)
  chunk_overlap: number
  queries_per_chunk: number
  question_share: number
}

// GET /datasets/{id}/helper/estimate: 실행 설정 카드의 어림
export interface HelperEstimateRead {
  // 청크 크기를 넘는 문서 수 · 그 문서들이 나뉠 청크 수 · 나누면 코퍼스의 청크 수
  long_documents: number
  long_chunks: number
  chunks: number
  // 질의를 만들 청크 수 · 남을 질의 수 · LLM 토큰 어림
  targets: number
  queries: number
  tokens: number
}

export type SettingsUpdate = Partial<
  Omit<SettingsRead, 'shape' | 'negative_scan' | 'scanned_at'>
>

// 오답 훑기 표의 한 칸: 순위 묶음 × 정답 대비 문턱
export interface NegativeScanCellRead {
  rank_from: number
  rank_to: number
  margin: number
  // 문턱을 통과하는 후보 · 그 가운데 판정 모델 예(거짓 오답) · 남는 오답
  asked: number
  false_negatives: number
  kept: number
}

export interface NegativeScanRead {
  queries: number
  cells: NegativeScanCellRead[]
  measured_at: string | null
}

// ---------- 반복 구간 ----------

export type RepeatKind = 'sentence' | 'meta'
export type RepeatDecision = 'remove' | 'keep'

export interface RepeatRead {
  id: number
  kind: RepeatKind
  text: string
  samples: string[]
  document_count: number
  head_count: number
  tail_count: number
  suggestion: RepeatDecision
  reason: string | null
  decision: RepeatDecision | null
}

// POST /retrieval/datasets/{id}/repeats/bulk
export interface RepeatBulkUpdate {
  repeat_ids: number[]
  decision?: RepeatDecision | null
  // 틀마다 제안대로 (decision은 보지 않는다)
  follow_suggestion?: boolean
}

// 반복 구간이 든 보기 문서 하나: 구간 앞 글 · 구간 · 뒤 글
export interface RepeatSampleRead {
  document_id: number
  title: string
  before: string
  span: string
  after: string
}

export interface RepeatListRead {
  items: RepeatRead[]
  // remove · keep · undecided
  counts: Record<string, number>
  documents: number
  scanned_at: string | null
}

export interface DatasetSummaryRead {
  id: number
  name: string
  description: string
  query_count: number
  document_count: number
  // 분할 수
  split_count: number
  judgment_count: number
  positive_count: number
  negative_count: number
  trash_count: number
  importing: boolean
  shape: Shape | null
  entry_stage: number | null
  created_at: string
  updated_at: string
}

export interface DatasetRead extends DatasetSummaryRead {
  settings: SettingsRead | null
}

// ---------- 질의 · 문서 · 판정 ----------

export interface DocumentBriefRead {
  id: number
  title: string
  snippet: string
  token_count: number
}

export interface QueryRead {
  id: number
  dataset_id: number
  text: string
  source: QuerySource
  source_document_id: number | null
  answer: string | null
  exclude_reason: ExcludeReason | null
  // 분할 번호 · 이름 (비면 분할 없음)
  split_id: number | null
  split_name: string | null
  is_trashed: boolean
  trashed_at: string | null
  row_version: number
  extra: Record<string, unknown>
  import_id: number | null
  created_at: string
  updated_at: string
  positive_count: number
  negative_count: number
  positives: DocumentBriefRead[]
  marks: string[]
}

export interface QueryPageRead {
  items: QueryRead[]
  total: number
  limit: number
  offset: number
}

// GET /retrieval/datasets/{id}/queries 의 거르기
export interface QueryListQuery {
  q?: string | null
  source?: QuerySource | null
  status?: StatusFilter
  problem?: QueryProblem | null
  // 분할 번호 · 'none'
  split?: string | null
  answer?: AnswerShape | null
  limit?: number
  offset?: number
}

export interface QueryUpdate {
  text?: string
  excluded?: boolean
  trashed?: boolean
  // 다른 분할로 옮기기 (묶음째, 분할 번호)
  split_id?: number
  row_version: number
}

// move_split은 묶음째 split_id의 분할로 옮긴다
export type QueryBulkAction = 'exclude' | 'include' | 'trash' | 'restore' | 'move_split'

// 진단의 분할 줄: 분할 수 · 분할 없음 · 누수 · AI가 만든 질의
export interface SplitSummaryRead {
  splits: number
  unassigned: number
  // 분할 둘 이상에 걸친 묶음 수 · 그 질의 수
  leak_groups: number
  leak_queries: number
  // AI가 만든 질의 수 (원본 질의가 있으면 학습할 때 평가에 쓰지 않는다)
  synthetic: number
  grade: 'good' | 'warn' | 'bad'
}

export interface QueryBulkUpdate {
  query_ids: number[]
  action: QueryBulkAction
  // move_split일 때 받을 분할 번호
  split_id?: number
}

export interface DocumentRead {
  id: number
  dataset_id: number
  doc_key: string | null
  title: string
  text: string
  // 머리말 칸 값 · 구획 경로 · 원문 칸 값 · 원문 속성
  header: string
  section: string
  group_key: string | null
  attributes: Record<string, string>
  // 학습 글 (머리말 + 떼기로 고른 구간을 뺀 본문). 임베딩 · 내보내기가 쓰는 글
  training_text: string
  token_count: number
  source_document_id: number | null
  chunk_index: number | null
  skip_generation: boolean
  is_trashed: boolean
  is_replaced: boolean
  row_version: number
  extra: Record<string, unknown>
  import_id: number | null
  created_at: string
  updated_at: string
  positive_count: number
  negative_count: number
  synthetic_count: number
  marks: string[]
}

export interface DocumentPageRead {
  items: DocumentRead[]
  total: number
  limit: number
  offset: number
}

// GET /retrieval/datasets/{id}/documents 의 거르기
export interface DocumentListQuery {
  q?: string | null
  use?: DocumentUse | null
  status?: StatusFilter
  problem?: DocumentProblem | null
  limit?: number
  offset?: number
}

export interface DocumentUpdate {
  title?: string
  text?: string
  skip_generation?: boolean
  trashed?: boolean
  row_version: number
}

export type DocumentBulkAction = 'trash' | 'restore' | 'skip_generation' | 'allow_generation'

export interface DocumentBulkUpdate {
  document_ids: number[]
  action: DocumentBulkAction
}

export interface JudgmentRead {
  query_id: number
  document_id: number
  grade: number
  source: JudgmentSource
  conflict: boolean
  teacher_score: number | null
}

export interface RankedDocumentRead {
  document: DocumentBriefRead
  grade: number | null
  source: JudgmentSource | null
  conflict: boolean
  rank: number | null
  similarity: number | null
  flag: SuggestionKind | null
  decision_model_probability: number | null
}

export interface DocumentSplitPreviewRead {
  starts: number[] | null
  preview_key: string
  limit: number
  overlap: number
  tokenizer: string | null
  pieces: { section: string; snippet: string; tokens: number; positives: number }[]
}

export interface QueryDetailRead {
  query: QueryRead
  first_positive_rank: number | null
  ranked: RankedDocumentRead[]
  outside: RankedDocumentRead[]
  has_ranking: boolean
}

export interface JudgedQueryRead {
  query_id: number
  text: string
  grade: number | null
  rank: number | null
  similarity: number | null
  decision_model_probability: number | null
}

// 원문을 정한 방법: 원문 칸 · 나누기 · 문서 하나
export type OriginBy = 'group' | 'split' | 'single'

// 문서 패널의 세 층: 원문 번호 · 원문 안 차례(0부터) · 조각 수 · 원문을 정한 방법 · 본문이 같은 다른 문서
export interface DocumentLayersRead {
  origin: number
  order: number
  parts: number
  origin_by: OriginBy
  same_body: DocumentBriefRead[]
}

// ---------- 코퍼스 탭 ----------

// 코퍼스 탭 머리: 원문 · 문서 · 같은 글 · 원문 속성
export interface OriginSummaryRead {
  origins: number
  by_group: number
  by_split: number
  by_single: number
  documents: number
  max_parts: number
  // 같은 글 묶음(본문이 같은 코퍼스 문서 2개 이상) 수 · 묶음에 든 문서 수
  same_groups: number
  same_documents: number
  attribute_columns: string[]
  with_attributes: number
  // 정답 모양별 학습에 쓰는 질의 수 (정답이 있는 질의만)
  answer_shapes: Partial<Record<AnswerShape, number>>
}

// 원문 목록의 정렬: 조각 많은 순 · 정답 질의 많은 순 · 번호 순
export type OriginSort = 'parts' | 'queries' | 'number'

// 원문 목록의 한 줄 (id = 원문 번호)
export interface OriginRead {
  id: number
  title: string
  snippet: string
  origin_by: OriginBy
  group_key: string | null
  parts: number
  // 같은 글이 다른 코퍼스 문서에도 있는 조각 수
  same_body: number
  // 이 원문의 조각을 정답으로 둔 학습에 쓰는 질의 수
  queries: number
  attributes: Record<string, string>
}

export interface OriginPageRead {
  items: OriginRead[]
  total: number
  limit: number
  offset: number
}

export interface CorpusListQuery {
  q?: string | null
  by?: OriginBy | null
  sort?: OriginSort
  limit?: number
  offset?: number
}

// 정답이 있는 질의 한 건: 정답 모양 · 조각 수 · 조각을 가진 원문 수
export interface AnswerQueryRead {
  id: number
  text: string
  shape: AnswerShape | null
  pieces: number
  origins: number
}

export interface AnswerQueryPageRead {
  items: AnswerQueryRead[]
  total: number
  limit: number
  offset: number
  // 정답 모양별 수 (검색어만 걸러 셈)
  counts: Partial<Record<AnswerShape, number>>
}

export interface AnswerQueryListQuery {
  q?: string | null
  shape?: AnswerShape | null
  limit?: number
  offset?: number
}

// 그림의 원문 한 칸
export interface GraphOriginRead {
  id: number
  title: string
  snippet: string
  origin_by: OriginBy
  group_key: string | null
  parts: number
  attributes: Record<string, string>
  // 고른 원문인지 (원문 그림)
  selected: boolean
  // 그리지 않은 조각 수
  hidden: number
}

// 그림의 조각(코퍼스 문서) 한 칸
export interface GraphChunkRead {
  document: DocumentBriefRead
  origin: number
  order: number
  // 같은 글 대표 번호
  body: number
  // 질의 그림: 판정한 정답 · 정답과 같은 글(판정 없음)
  mark: 'positive' | 'same' | null
  // 질의 그림: 조각 번호 (정답 본문마다 1부터)
  piece: number | null
  // 이 문서를 정답으로 둔 학습에 쓰는 질의 수
  positives: number
}

// 그림의 같은 글 한 칸 (본문 하나)
export interface GraphBodyRead {
  id: number
  // 이 본문을 가진 코퍼스 문서 수 (그리지 않은 것 포함)
  documents: number
  piece: number | null
}

// 코퍼스 탭의 그림: 고른 원문 · 질의 둘레의 원문 → 조각 → 같은 글
export interface OriginGraphRead {
  origins: GraphOriginRead[]
  chunks: GraphChunkRead[]
  bodies: GraphBodyRead[]
  // 같은 글인데 그리지 않은 문서 수
  hidden_documents: number
  // 원문 그림: 이 원문의 조각을 정답으로 둔 질의 (앞의 일부) · 모두의 수
  queries: AnswerQueryRead[]
  query_total: number
  // 질의 그림: 고른 질의
  query: AnswerQueryRead | null
}

export interface SourcePositionRead {
  import_id: number
  name: string
  line: number
  field: string
  key: string | null
  split: string | null
  title: string
  group: string | null
  attributes: Record<string, string>
  matches: boolean
}

// 원문 읽기에서 표시할 실제 본문과 같은 묶음의 앞뒤 조각
export interface DocumentOriginalRead {
  root_id: number
  positions: SourcePositionRead[]
  title: string
  doc_key: string | null
  group_key: string | null
  attributes: Record<string, string>
  header: string
  text: string
  document_id: number
  row_version: number
  section: string
  passage: string | null
  is_trashed: boolean
  order: number | null
  parts: number
  previous_id: number | null
  next_id: number | null
}

export interface DocumentDetailRead {
  semantic_requests: number
  document: DocumentRead
  uses: JudgedQueryRead[]
  nearby: JudgedQueryRead[]
  synthetic: JudgedQueryRead[]
  // 같은 원문의 다른 조각 (차례대로)
  siblings: DocumentBriefRead[]
  // 코퍼스 문서가 아니면(휴지통 · 나누기로 대신함) null
  layers: DocumentLayersRead | null
}

// ---------- 진단 ----------

export interface LadderStepRead {
  grade: Grade
  text: string
}

// 볼 데이터의 대상
export type ViewTarget = 'queries' | 'documents' | 'suggestions'

export interface CheckRead {
  key: string
  stage: number
  item: string | null
  grade: Grade
  value: string
  unit: string
  sub: string
  ladder: LadderStepRead[]
  view_target: ViewTarget | null
  view_problem: string | null
  view_count: number
}

// 흐름 칸의 상태: 끝 · 심각 · 주의 · 할 차례 · 허락 기다림 · 필요 없음 · 앞 단계 뒤 · 잠김
export type FlowState = 'done' | 'bad' | 'warn' | 'todo' | 'ask' | 'skip' | 'wait' | 'lock'

export interface FlowItemRead {
  key: string
  state: FlowState
  text: string
}

export interface FlowStageRead {
  no: number
  name: string
  count: number
  state: FlowState
  open_count: number
  items: FlowItemRead[]
}

export type FlowMoveKey = 'generate' | 'mine' | 'export'

export interface FlowMoveRead {
  key: FlowMoveKey
  state: FlowState
  text: string
}

export interface FlowRead {
  stages: FlowStageRead[]
  moves: FlowMoveRead[]
  entry: number | null
  current: number | FlowMoveKey | null
}

// 기준 검색 점수 (학습에 쓰는 질의 전부)
export interface KpiRead {
  recall_at_10: number
  mrr_at_10: number
  // 판정 등급을 이득으로 본 nDCG@10 (이 값을 재기 전에 만든 분석이면 null)
  ndcg_at_10: number | null
  // 잰 질의 수
  evaluated: number
  baseline_recall_at_10: number | null
  baseline_mrr_at_10: number | null
  baseline_ndcg_at_10: number | null
}

export interface BinRead {
  label: string
  count: number
  // 보통 · 주의 · 심각 · 흐림(아직 모르는 것. 예: 분석에 없는 질의)
  tone: 'normal' | 'warn' | 'bad' | 'muted'
  // 누르면 거를 값 (정답 모양 칸만)
  key?: string | null
}

export interface OverviewRead {
  dataset_id: number
  query_count: number
  document_count: number
  positive_count: number
  negative_count: number
  unmined_documents: number
  flow: FlowRead
  checks: CheckRead[]
  kpi: KpiRead | null
  // 질의의 분할 (분할 수 · 누수)
  split: SplitSummaryRead
  first_rank: BinRead[]
  negatives_per_query: BinRead[]
  query_types: BinRead[]
  document_lengths: BinRead[]
  judgment_sources: BinRead[]
  // 정답 모양 (정답이 있는 학습에 쓰는 질의, 칸의 key = AnswerShape)
  answer_shapes: BinRead[]
  computed_at: string
}

// ---------- 뜻 분석 ----------

export interface AnalysisRead {
  id: number
  dataset_id: number
  status: AnalysisStatus
  query_count: number
  document_count: number
  job_id: number | null
  error: string | null
  created_at: string
  finished_at: string | null
}

export interface AnalysisStateRead {
  done: AnalysisRead | null
  run: AnalysisRead | null
  outdated: boolean
  model: string | null
}

export interface MapPointsRead {
  analysis_id: number
  kinds: ('query' | 'document')[]
  ids: number[]
  x: number[]
  y: number[]
  clusters: number[]
  sources: (string | null)[]
  flags: number[]
  flag_names: string[]
  empty_clusters: number[]
}

// ---------- 제안 ----------

export interface SuggestionRead {
  id: number
  kind: SuggestionKind
  query_id: number
  query_text: string
  document: DocumentBriefRead
  grade: number | null
  rank: number
  similarity: number
  decision_model_probability: number | null
  is_confirmed: boolean
  decision: SuggestionDecision | null
}

export interface SuggestionPageRead {
  items: SuggestionRead[]
  total: number
  limit: number
  offset: number
  pending_counts: Record<string, number>
  confirmed_pending: number
}

export interface SuggestionListQuery {
  kind?: SuggestionKind | null
  decided?: boolean
  limit?: number
  offset?: number
}

// ---------- 에이전트 ----------

export type { HelperStateRead } from '@/system/types'

export interface HelperUndoRead {
  reverted: number
  skipped: number
}

// ---------- 내보내기 ----------

export type ExportFormat = 'train_jsonl' | 'train_table' | 'beir' | 'corpus'

export interface ExportCreate {
  formats: ExportFormat[]
  sources: JudgmentSource[]
  negatives: number
  teacher_scores: boolean
  // 학습 표에 출처 · 묶음 칸(source: original · synthetic · human, group)을 넣을지. jsonl · BEIR에는 늘 넣는다
  source_column: boolean
  // 평가 BEIR 정답에 정답 문서의 중복 묶음도 넣을지 (끄면 판정한 문서만)
  qrels_groups: boolean
}

// 내보낼 파일 하나의 수 (학습에 쓰는 질의 모두)
export interface ExportFileRead {
  format: ExportFormat
  file_name: string
  queries: number
  positives: number
  negatives: number
  documents: number
}

export interface ExportPreviewRead {
  // 학습 jsonl의 첫 줄 (고른 대로, 글은 줄여서)
  line: string
  files: ExportFileRead[]
  // 출처마다 판정 수 (넣을 출처 칸)
  source_counts: Record<string, number>
  // 오답이 목표보다 적은 학습 질의 수 · 학습 질의 평균 오답 수(풀 전체)
  lacking: number
  average_negatives: number
  // 교사 점수가 없어 판정 모델에 물을 판정 수
  teacher_missing: number
  // 그 판정을 판정 모델에 묻는 데 걸릴 어림 시간(초). 가장 최근에 잰 속도로 센다. 잰 적이 없으면 null
  teacher_seconds: number | null
  // 남은 주의 (검사 이름: 수)
  warnings: Record<string, number>
  // 남은 심각 (검사 이름들). 있으면 내보낼 수 없다.
  blocked: string[]
}

// ---------- 학습 (검색 임베딩, 백엔드 schemas.py의 '학습' 절) ----------

// 사람이 직접 정하는 학습 칸: 학습률 · 에폭 · 배치(질의 수) · 질의마다 오답 수
export type TrainingSettingKey = 'lr' | 'epochs' | 'batch' | 'negatives'

// 한 버전을 학습하는 설정(질의 · 문서 최대 길이는 가장 긴 글로 정해 칸이 없다)
export interface TrainingSettings {
  lr: number
  epochs: number
  batch: number
  negatives: number
  query_max_len: number
  doc_max_len: number
}

// 학습에 쓸 수 있는 장치 하나와 맞음
export interface DeviceFitRead {
  key: string
  label: string
  name: string
  // fits(들어감) · tight(빠듯) · no(안 들어감) · slow(CPU라 느림)
  fit: 'fits' | 'tight' | 'no' | 'slow'
  need_bytes: number
  free_bytes: number | null
  // 버전 하나 학습의 어림(초)
  seconds: number
  recommended: boolean
}

// 학습 에이전트의 계획 (학습 준비 카드)
export interface TrainingPlanRead {
  base_model: string
  base_ready: boolean
  bases: BaseModelRead[]
  missing_packages: string[]
  // 학습 · 검증 · 평가 질의 · 문서 수 · 평가 묶음이라 학습에서 뺀 AI가 만든 질의 수
  train_queries: number
  fact_queries: number
  dev_queries: number
  eval_queries: number
  documents: number
  dropped: number
  // 판정 오답 수 · 오답이 모자라 무작위로 채울 학습 질의 수
  negatives: number
  short_negatives: number
  // 평가에 든 AI가 만든 질의 수(합성 평가) · 분할 누수 묶음 수
  synthetic_eval: number
  split_leaks: number
  // 분할마다 이번 학습의 자리(학습 · 검증 · 평가 · 안 씀)와 정답이 있는 학습에 쓰는 질의 수
  splits: TrainingSplitRead[]
  settings: TrainingSettings
  auto: TrainingSettings
  manual: TrainingSettingKey[]
  device_auto: Record<string, TrainingSettings>
  // 빠른 고르기(학습률) · 범위
  choices: Partial<Record<TrainingSettingKey, number[]>>
  ranges: Record<TrainingSettingKey, [number, number]>
  // 가장 긴 질의 · 문서 토큰과 잰 방법(tokenizer · chars)
  longest_query: number
  longest_doc: number
  length_check: { queries_cut: number; documents_cut: number; estimated: boolean }
  tokens_by: 'tokenizer' | 'chars'
  devices: DeviceFitRead[]
  // 베이스 점수가 이미 있는지 · 베이스 재기 어림(장치 종류마다 초) · 지금 데이터 지문
  has_base_score: boolean
  base_seconds: Record<string, number>
  data_key: string
  blocked: string | null
  keep_files: number
  keep_files_range: [number, number]
}

// 학습 시작 입력(한 번 학습)
export interface TrainingCreate {
  method?: 'standard' | 'fact_lora_v1'
  device: string
  settings?: Partial<Record<TrainingSettingKey, number>> | null
  base?: string | null
  keep_files?: number | null
  // 분할마다 자리 '분할 번호:자리'(0은 분할 없는 질의). 없으면 분할 이름으로 짐작
  splits?: string[] | null
}

// 정답 순위 칸(1 · 2-3 · 4-10 · 11-100 · 100+)마다 평가 질의 수
export type RankBuckets = Record<string, number>

// 검색 버전의 잰 것 (metrics)
export interface TrainedMetrics {
  comparison?: { verified: boolean; reasons: string[]; paired: number; lower: number | null; wins: number; losses: number }
  ndcg_at_10?: number
  recall_at_10?: number
  mrr_at_10?: number
  rank_buckets?: RankBuckets
  evaluated?: number
  board?: { name: string; value: number }[]
  // 에폭마다 학습 · 검증 손실 · 검증 nDCG@10(처음 값 + 에폭마다) · 가장 좋은 에폭
  curve?: { train?: number[]; valid?: (number | null)[] }
  ndcg_curve?: (number | null)[]
  best_epochs?: number[]
  seconds?: number
  peak_bytes?: number
  pooling?: string
  synthetic_eval?: number
  // 같은 데이터 · 같은 베이스 모델을 학습 없이 잰 점수
  base?: { ndcg_at_10?: number; recall_at_10?: number; mrr_at_10?: number; rank_buckets?: RankBuckets }
}

// 학습한 검색 버전 하나
export interface TrainedModelRead {
  number: number
  status: 'queued' | 'running' | 'done' | 'failed' | 'stopped'
  // 평가 질의 nDCG@10. 끝나기 전이면 null
  score: number | null
  kept: boolean | null
  base_model: string
  device: string
  settings: Record<string, unknown>
  metrics: TrainedMetrics
  train_count: number
  eval_count: number
  has_files: boolean
  error: string | null
  data_key: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

// 베이스 모델을 학습 없이 잰 점수(리더보드의 '베이스' 줄)
export interface BaseScoreRead {
  base_model: string
  data_key: string
  metrics: TrainedMetrics
  created_at: string
}

// 도는 학습의 작업 진행
export interface TrainingProgressRead {
  status: string
  phase: string | null
  phase_started_at: string | null
  done: number | null
  total: number | null
  params: Record<string, unknown>
  started_at: string | null
}

// 학습 · 모델 모드의 상태 (GET …/training)
export interface TrainingStateRead {
  plan: TrainingPlanRead
  models: TrainedModelRead[]
  best: number | null
  run: HelperRunRead | null
  progress: TrainingProgressRead | null
  bases: BaseScoreRead[]
  // 가장 좋은 버전 뒤 데이터가 바뀌었는지
  data_changed: boolean
}

// 평가 결과 거르기: 모두 · 1위 아님 · 위 10 밖(놓침)
export type ResultFilter = 'all' | 'not_first' | 'miss'

// 평가 질의 하나의 결과
export interface ResultRowRead {
  query_id: number
  text: string
  rank: number
  base_rank: number | null
  ndcg: number
  top_id: number | null
  top_text: string
  // 위 1 문서의 판정 등급(없으면 null, 0 오답)
  top_grade: number | null
  top_score: number | null
}

export interface ResultPageRead {
  rows: ResultRowRead[]
  total: number
  counts: Record<ResultFilter, number>
}

// 위 문서 하나
export interface ResultDocumentRead {
  rank: number
  document_id: number
  score: number
  text: string
  grade: number | null
  near_duplicate: boolean
}

// 정답 문서 하나와 그 순위
export interface ResultPositiveRead {
  document_id: number
  grade: number
  rank: number
  text: string
}

// 평가 질의 하나 자세히
export interface ResultDetailRead {
  query_id: number
  text: string
  rank: number
  base_rank: number | null
  ndcg: number
  top: ResultDocumentRead[]
  positives: ResultPositiveRead[]
}

// 묶음별 점수: length(short · mid · long) · cluster(무리 번호)
export type ResultGroupBy = 'length' | 'cluster'
export interface ResultGroupRead {
  key: string
  queries: number
  ndcg: number
  recall: number
  misses: number
}

// 써 보기 결과
export interface SearchHitRead {
  rank: number
  document_id: number
  score: number
  text: string
  grade: number | null
}

export interface SearchPreviewCreate {
  text: string
  parts: string[]
  mode: 'literal' | 'semantic' | 'hybrid'
  top: number
  trained_version?: number
  auto_split?: boolean
  organize?: boolean
  rerank?: boolean
  agent_key?: string
  run_id?: number
  version?: number
  query_id?: number
  query_version?: number
}

export interface SearchOptions {
  reranker?: { name: string; ready: boolean; window: number }
  trained: {number: number; model: string}[]
  runs: { id: number; version: number; approved: number; created_at: string }[]
  agent: { key: string; host: string; model: string; provider: string } | null
}

export interface SearchPassage {
  root_id: number
  root_version: number
  document_id: number
  title: string
  quote: string
  start: number
  end: number
  fact: number
  revision: number
}

export interface SearchEvidence extends SearchPassage {
  part: number
  fact_score: number
  passage_score: number
  score: number
  alternatives: SearchPassage[]
}

export interface SearchPreviewHitRead {
  previous_rank?: number | null
  rerank_score?: number | null
  rank: number
  document_id: number
  origin: number
  title: string
  section: string
  text: string
  score: number | null
  parts: number[]
  row_version: number
  evidence: SearchEvidence[]
  conflicts: SearchPassage[]
  original_rank: number | null
  fact_rank: number | null
  paired_with?: number | null
  period?: string
  related?: { document_id: number; row_version: number; title: string }[]
  editions?: { document_id: number; row_version: number; title: string }[]
  judgment: number | null
}

export interface SearchPreviewRead extends Pick<SearchPreviewCreate, 'text' | 'mode' | 'parts'> {
  model: string | null
  documents: number
  ms: number
  organized?: boolean
  before_rerank?: SearchPreviewHitRead[]
  rerank?: {
    status: 'applied' | 'unavailable' | 'failed' | 'skipped'
    model: string
    ms: number
    candidates: number
    truncated: number
  } | null
  hits: SearchPreviewHitRead[]
  baseline: SearchPreviewHitRead[]
  unsplit: SearchPreviewHitRead[]
  split_originals: SearchPreviewHitRead[]
  snapshot: string
  positives: number | null
  warnings: string[]
  split: {
    method: 'original' | 'manual' | 'agent'
    status: 'original' | 'split' | 'failed' | 'partial' | 'unavailable' | 'overflow'
    model: string | null
    tokens: number
    ms: number
    failed_parts: number[]
    restored?: number[]
  }
  index: { available: boolean; run_id: number; version: number; facts: number; passages: number; excluded: number; fingerprint: string; cached: boolean } | null
}

export interface SearchAnswerRead {
  text: string
  hits: SearchHitRead[]
  tokens: number
  cut: number
  ms: number
  max_len: number
  // 찾은 문서 풀(학습 때) · 지금 문서 수
  documents: number
  documents_now: number
  // 같은 질의가 데이터에 있으면 그 번호 · 분할 이름
  query_id: number | null
  split: string | null
}
