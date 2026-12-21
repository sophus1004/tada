// 시스템 API의 입출력 모양. 백엔드(src/tada/system/schemas.py)와 이름·모양이 같다.
// 데이터셋 목록 · 올린 파일 · 허깅페이스 미리 보기 · 가져오기 · 작업 · 외부 모델 연결.
// JSON 이름은 snake_case 그대로 쓴다. 시각은 ISO 문자열이다.

// ---------- 데이터셋 목록 ----------

// GET /api/v1/datasets 의 한 줄. 모든 모듈의 데이터셋이 들어 있다.
export interface DatasetRead {
  id: number
  // 이 데이터셋을 가진 모듈. 예: 'classification'
  module: string
  name: string
  description: string
  created_at: string
  updated_at: string
}

// ---------- 올린 파일 · 허깅페이스 미리 보기 ----------

// 미리 보기의 한 줄. 열 이름 → 값
export type PreviewRow = Record<string, string | number | null>

// POST /api/v1/uploads, GET /api/v1/uploads/{upload_id}/preview
export interface FilePreviewRead {
  // 올린 파일의 번호(uuid4 hex). 가져오기를 만들 때 넘긴다.
  upload_id: string
  file_name: string
  format: 'csv' | 'xlsx' | 'jsonl'
  size_bytes: number
  // CSV의 글자 인코딩. XLSX면 null
  encoding: 'utf-8' | 'cp949' | null
  // CSV의 칸 구분자. XLSX면 null
  delimiter: ',' | '\t' | ';' | null
  // XLSX 시트 이름들. CSV면 []
  sheets: string[]
  // 미리 본 시트. CSV면 null
  sheet: string | null
  columns: string[]
  // 처음 20줄
  rows: PreviewRow[]
  // rows 각 줄의 줄 번호. CSV는 파일의 줄(칸 이름 줄이 1), XLSX는 시트의 행 번호.
  // 가져오기가 건너뛴 줄을 알릴 때와 같은 번호다.
  lines: number[]
  // 전체 줄 수. 모르면 null
  row_count: number | null
}

// 허깅페이스 데이터셋의 분할 하나
export interface HuggingFaceSplit {
  name: string
  num_rows: number | null
}

// POST /api/v1/huggingface/preview 의 요청
export interface HuggingFacePreviewRequest {
  // 예: 'klue/klue'
  repo: string
  config?: string | null
  split?: string | null
}

// POST /api/v1/huggingface/preview 의 답
export interface HuggingFacePreviewRead {
  repo: string
  configs: string[]
  config: string
  splits: HuggingFaceSplit[]
  // 미리 본 분할
  split: string
  columns: string[]
  // ClassLabel 칸의 라벨 이름들. 칸 이름 → 이름 목록
  label_names: Record<string, string[]>
  // 처음 20줄. ClassLabel 숫자는 이름으로 바뀌어 있다.
  rows: PreviewRow[]
}

// ---------- 가져오기 ----------

export type ImportSource = 'file' | 'huggingface'

export type ImportStatus = 'queued' | 'running' | 'done' | 'failed'

// 가져올 곳. 모듈의 가져오기 입력이 이것을 이어 받는다.
export interface SourceCreate {
  source: ImportSource
  // 파일일 때
  upload_id?: string | null
  sheet?: string | null
  // 허깅페이스일 때
  repo?: string | null
  config?: string | null
  // 가져올 분할들. null이면 모두
  splits?: string[] | null
  // 분할 계획 (비면 원본 분할 그대로 · 이미 있는 묶음을 따름)
  split_plan?: SplitPlanCreate | null
}

// 건너뛴 줄 하나
export interface SkippedLine {
  // CSV는 파일의 줄 번호(머리줄이 1), XLSX는 시트의 행 번호, 허깅페이스는 가져온 순서(1부터)
  line: number
  // 예: '빈 문장', '너무 긴 문장', '라벨 없음'
  reason: string
}

// GET /api/v1/imports/{import_id}, GET /api/v1/datasets/{dataset_id}/imports 의 한 줄
// 내장 예시 데이터에 일부러 심은 문제 하나 (진단에 그 수만큼 보인다)
export interface ExamplePlantedRead {
  name: string
  count: number
  // 건 · 무리 · 쌍 · 문서 · 배 …
  unit: string
}

// GET /api/v1/<모듈>/examples: 모듈의 내장 예시 데이터셋 하나
export interface ExampleRead {
  key: string
  // 넣을 때 만드는 데이터셋 이름 · 설명
  name: string
  description: string
  file_name: string
  rows: number
  // 심은 문제 (없으면 깨끗한 대조군)
  planted: ExamplePlantedRead[]
  // 이미 넣었으면 그 데이터셋 번호
  dataset_id: number | null
}

export interface ImportRead {
  id: number
  dataset_id: number
  source: ImportSource
  // 파일 이름, 또는 'repo · config'
  source_name: string
  status: ImportStatus
  // 작업(system_jobs) 번호. 진행률은 jobs.ts의 useJob으로 본다.
  job_id: number | null
  rows_total: number | null
  rows_added: number
  rows_skipped: number
  // 앞쪽 100줄까지만 남긴다.
  skipped_lines: SkippedLine[]
  // 모듈만의 결과. 예: 분류는 { new_labels: ['환불', …] }
  result: Record<string, unknown>
  // 실패했을 때의 한국어 문장
  error: string | null
  created_at: string
  finished_at: string | null
}

// ---------- 작업 ----------

export type JobStatus = 'queued' | 'running' | 'done' | 'failed' | 'canceled'

// GET /api/v1/jobs/{job_id}의 답
export interface JobRead {
  id: number
  // 작업을 낸 모듈. 예: 'classification'
  module: string
  // 작업 종류. 예: 'import'
  kind: string
  // 작업이 다루는 데이터셋 번호. 없거나 지운 데이터셋이면 null
  dataset_id: number | null
  // 넣을 때의 데이터셋 이름. 지운 데이터셋이면 이름만 남는다.
  dataset_name: string | null
  status: JobStatus
  // 처리한 양
  progress_done: number
  // 전체 양. 아직 모르면 null
  progress_total: number | null
  // 끝났을 때 작업이 남긴 결과
  result: Record<string, unknown> | null
  // 실패했을 때의 한국어 문장
  error: string | null
  // 끊겨서 다시 시작한 횟수
  attempts: number
  // 사용자가 멈추라고 했는지
  cancel_requested: boolean
  // 이 작업을 꺼낸 작업 실행기 번호. 꺼내기 전이면 null
  worker: number | null
  // 대기 중인 까닭: dataset 같은 데이터셋의 앞 작업을 기다림 · worker 빈 작업 실행기를 기다림. 대기가 아니면 null
  waiting: JobWaiting | null
  // 일어난 일. 시각 순
  events: JobEvent[]
  created_at: string
  started_at: string | null
  finished_at: string | null
}

// 대기 중인 작업이 기다리는 까닭
export type JobWaiting = 'dataset' | 'worker'

// 작업의 사건 한 줄. type마다 붙는 값이 다르다.
export type JobEvent =
  // 작업 실행기가 꺼냄. attempt는 몇 번째 시작인지(끊겨서 다시 꺼내면 2부터)
  | { type: 'start'; at: string; attempt: number }
  // 단계 시작. total은 그 단계의 전체 양(모르면 null)
  | { type: 'phase'; at: string; phase: string; total: number | null }
  // 외부 서버에 다시 보냄. attempt번째 실패, reason은 까닭 한 마디(예: '시간 초과')
  | { type: 'retry'; at: string; role: string; attempt: number; reason: string }
  // 이번에 쓴 외부 서버
  | { type: 'connection'; at: string; role: string; base_url: string; model: string | null }

// 상태별 작업 수
export type JobCounts = Record<JobStatus, number>

// GET /api/v1/jobs
export interface JobPageRead {
  // 최근에 넣은 것부터
  items: JobRead[]
  // 거르기에 맞는 전체 수
  total: number
  // 상태 거르기만 뺀 같은 조건의 상태별 수
  counts: JobCounts
}

// GET /api/v1/jobs의 거르기
export interface JobQuery {
  status?: JobStatus[]
  module?: string
  kind?: string
  dataset_id?: number
  // 최근 n시간에 넣은 것
  hours?: number
  // 이 시각 뒤에 끝난 것 (ISO)
  finished_after?: string
  limit?: number
  offset?: number
}

// ---------- 작업 실행기 ----------

// 작업 실행기 번호 하나의 상태: 실행 중 · 띄우는 중 · 끝나면 종료(수를 줄임) · 다시 띄우는 중 · 멈춤(너무 자주 멈춰 두었다) · 실행 중 아님
export type WorkerSlotState = 'running' | 'starting' | 'draining' | 'restarting' | 'failed' | 'stopped'

// GET /api/v1/workers의 번호 하나
export interface WorkerSlotRead {
  slot: number
  state: WorkerSlotState
  // 이 번호가 도는 작업. 없으면 null
  job: JobRead | null
}

// GET · PUT /api/v1/workers의 답
// GET · PUT /api/v1/models/settings: 지난번에 정한 남길 체크포인트 수(점수 높은 버전부터, 아직 정하지 않은 데이터셋이 씀) · 범위
export interface ModelSettingsRead {
  keep_files: number
  min_keep_files: number
  max_keep_files: number
}

export interface WorkersRead {
  // 정한 실행기 수
  count: number
  min_count: number
  max_count: number
  // 관리 프로세스가 지켜보는지. false면 수를 바꿔도 저장만 한다(실행기를 손으로 띄운 개발 실행)
  managed: boolean
  // 자리를 잡고 실행 중인 실행기 수
  running: number
  // 도는 작업 수
  busy: number
  // 대기 작업 수
  queued: number
  slots: WorkerSlotRead[]
}

// ---------- 시스템 모델 ----------

// 시스템 모델의 역할: 임베딩 서버 · 판정 모델 서버 · LLM. 역할마다 여러 개를 등록하고 하나를 기본으로 둔다.
export type ConnectionRole = 'embedding' | 'decision_model' | 'llm'

// LLM 공급자. 부르는 방식(키 헤더 · 주소)이 공급자마다 다르다.
export type LlmProvider = 'chatgpt' | 'openai' | 'vllm' | 'anthropic' | 'google' | 'xai'

// PUT /api/v1/connections/{id} 의 요청
export interface ConnectionUpdate {
  // 목록에 보일 이름. 비우면 모델 이름(없으면 역할 이름)
  name?: string | null
  // http:// 또는 https://로 시작한다. 끝의 /는 서버가 뗀다.
  base_url: string
  // 비우면 서버가 고른다(판정 모델은 자동). 임베딩은 꼭, LLM은 등록할 때 꼭 있어야 한다.
  model: string | null
  // LLM이면 꼭 준다. 다른 역할이면 서버가 버린다.
  provider?: LlmProvider | null
  // 서버 API 키. 비우면 그 줄에 저장된 키를 그대로 쓴다(같은 공급자 · 주소일 때만).
  api_key?: string | null
}

// POST /api/v1/connections 의 요청
export interface ConnectionCreate extends ConnectionUpdate {
  role: ConnectionRole
}

// POST /api/v1/connections/check 의 요청. 키를 비우면 connection_id 줄의 키를 쓴다.
export interface ConnectionCheckCreate extends ConnectionCreate {
  connection_id?: number | null
}

// 확인하며 알아낸 값 하나
export type ConnectionFact = string | number | string[] | null

// POST /api/v1/connections/check 의 답
export interface ConnectionCheckRead {
  ok: boolean
  // 되면 사실(예: '1024차원 · 42ms'), 안 되면 까닭(예: '연결 거부'). 앞에 '연결됨' · '실패'를 붙여 보인다.
  detail: string
  // 임베딩: dim · latency_ms, 판정 모델: device · loaded · latency_ms · model, LLM: models
  facts: Record<string, ConnectionFact>
}

// GET /api/v1/connections 의 한 줄, 등록 · 고치기의 답
export interface ConnectionRead {
  // 등록 번호. 로드해 둔 내장 모델은 null(받기 · 로드는 EmbeddedRowRead)
  id: number | null
  role: ConnectionRole
  // 목록에 보일 이름. 예: '사내 GPU · Qwen3-32B', 내장이면 'bge-m3'
  name: string
  // 로드해 둔 내장 모델 이름(bge-m3 · d1-2B). 아니면 null
  embedded: string | null
  // 그 역할의 기본인지(따로 고르지 않은 곳이 모두 쓴다)
  is_default: boolean
  base_url: string | null
  model: string | null
  // LLM 공급자. LLM이 아니면 null
  provider: LlmProvider | null
  // 저장된 API 키의 앞뒤 몇 글자(예: 'sk-p…rCoA'). 키 자체는 오지 않는다. 없으면 null
  api_key_hint: string | null
  updated_at: string | null
  // 마지막 확인 결과
  check: ConnectionCheckRead | null
}

// GET /api/v1/models/builtin 의 한 줄: 설정 › 시스템 모델의 내장 모델
export interface EmbeddedRowRead {
  // 열쇠(bge-m3 · d1-2b) · 보일 이름 · 역할 · 받을 크기(바이트)
  key: string
  name: string
  role: ConnectionRole
  total_bytes: number
  // 라이선스의 제한 태그 · 그 내용. 제한이 없으면 ''
  license_tag: string
  license_note: string
  // none · downloading · ready, 로드했으면 starting · loading · ok · failed · stopped · no_supervisor
  state: string
  // 까닭 (실패 까닭 · 로그 파일). 없으면 ''
  detail: string
  // 로드한 장치 글자(mps · cuda:0 · cpu). 로드하지 않았으면 null
  device: string | null
  // 받는 중: 단계(packages · downloading) · 받은 바이트
  phase: string | null
  done_bytes: number
  // 파일은 있는데 패키지가 없는지
  needs_packages: boolean
}

// ---------- LLM 에이전트 ----------

// 에이전트 실행의 상태: 도는 중 · 새 문장 허락 기다림 · 끝남 · 멈춤 · 실패
export type HelperRunStatus = 'running' | 'asking' | 'done' | 'stopped' | 'failed'

// 에이전트 사건의 종류 (에이전트 창이 종류마다 다른 카드로 그린다)
export type HelperEventKind = 'say' | 'decision_model' | 'llm' | 'change' | 'result' | 'hold' | 'permission' | 'notice' | 'report'

// 단계 줄 하나 (모듈이 채운다)
export interface HelperStep {
  key: string
  no: number
  title: string
  // todo · running · done · skipped · ask · locked · blocked(문에 걸림: 앞 단계에 심각이 남음)
  status: string
  // 바꿈 · 보류 · 유지 · rule · decision_model · llm · time
  facts?: Record<string, number | string>
  // [처음 값, 지금 값, 등급]
  delta?: [string, string, string]
  // 아직 안 한 단계의 한 줄 (예: '5건', '허락 필요')
  plan?: string
  // 단계 무리 번호와 이름 (검색: 1 문서 · 2 질의 · 3 하드 네거티브). 있으면 에이전트 창이 무리 머리 줄을 넣고,
  // 무리 안 단계가 모두 끝나면 한 줄로 접는다.
  stage?: number
  stage_title?: string
  // 무리 머리에 번호 대신 보일 아이콘 (AI로 고치기: sparkles)
  stage_icon?: string
  // AI로 고치기 몇 번째인지와 그 단계가 고치는 검사 열쇠
  fix_round?: number
  check?: string
}

// GET /api/v1/helper/runs/{id}
export interface AgentProgress {
  id: number
  dataset_id: number
  kind: 'data' | 'training'
  status: HelperRunStatus
  changed: number
  held: number
  created_at: string
}

export interface HelperRunRead {
  id: number
  module: string
  dataset_id: number
  job_id: number | null
  status: HelperRunStatus
  // 종류: data(데이터 에이전트) · training(학습 에이전트)
  kind: string
  steps: HelperStep[]
  // 지금 단계 번호 (0 = 계획)
  step_now: number
  model: string | null
  llm_tokens: number
  decision_model_calls: number
  changed: number
  held: number
  stop_requested: boolean
  // 허락을 묻는 새 문장 계획 (asking일 때)
  permission: Record<string, unknown> | null
  error: string | null
  created_at: string
  finished_at: string | null
}

// GET /api/v1/helper/runs/{id}/events 의 한 줄
export interface HelperEventRead {
  id: number
  step: number
  kind: HelperEventKind
  payload: Record<string, unknown>
  created_at: string
}

// 모듈의 에이전트 상태 (GET /{모듈}/datasets/{id}/helper 의 답)
export interface HelperStateRead {
  // 가장 최근 실행. 없으면 null
  run: HelperRunRead | null
  // 모든 줄을 되돌린 바꾼 카드 번호들
  undone_events: number[]
}

// 에이전트가 끝난 뒤 남은 것 한 줄 (GET /api/v1/<모듈>/datasets/{id}/helper/left). 지금 진단으로 센다.
// 남은 것 줄에서 사람이 고칠 수 있는 더할 수 한 칸 (예: 라벨마다 새 문장 수)
export interface HelperLeftAdd {
  // 칸 열쇠 (AI로 고치기의 adds에 보낸다)
  key: string
  name: string
  // 지금 수 · 계획한 더할 수 · 상한
  now: number
  add: number
  max: number
}

export interface HelperLeftItem {
  // 검사 열쇠 (AI로 고치기에 보낸다)
  key: string
  name: string
  value: string
  unit: string
  sub: string
  grade: 'warn' | 'bad'
  // ai(AI로 고칠 수 있음) · direct(직접 권장, 고를 수는 있다) · blocked(AI로 못 고침)
  group: 'ai' | 'direct' | 'blocked'
  // AI로 고치면 하는 일 · 어림 비용
  how: string
  tokens: number
  decision_model: number
  // AI로 못 고칠 때 할 일
  action: string
  // → 로 갈 곳을 모듈이 정하는 대상 · 문제 거르기 (없으면 빈 글)
  view_target: string
  view_problem: string
  // 사람이 고칠 수 있는 더할 수 칸들과 그 표의 작은 글 (없으면 빈 목록)
  adds: HelperLeftAdd[]
  adds_note: string
}

export interface HelperLeftRead {
  items: HelperLeftItem[]
}

// ---------- 내보낸 파일 ----------

// 내보내기 상태
export type ExportStatus = 'queued' | 'running' | 'done' | 'failed'

// GET /api/v1/exports/{id} (내려받기는 /api/v1/exports/{id}/file)
export interface ExportRead {
  id: number
  module: string
  dataset_id: number
  // 모듈이 정한 형식 이름
  format: string
  options: Record<string, unknown>
  status: ExportStatus
  file_name: string
  // 파일 크기(바이트). 만들기 전에는 null
  size_bytes: number | null
  // 모듈만의 결과 (질의 · 판정 수 …)
  result: Record<string, unknown>
  job_id: number | null
  error: string | null
  created_at: string
  finished_at: string | null
  // 파일을 지운 시각 (보관 기간이 지남)
  deleted_at: string | null
}

// ---------- 모델 목록 (/api/v1/models) ----------

// 모델을 쓰는 곳 하나. module이 null이면 모든 모듈이 같이 쓰는 연결
export interface ModelUseRead {
  module: string | null
  // 학습한 버전 · 학습 베이스 · 길이 세기
  role: string
}

// 목록의 한 줄: 모델 하나(학습한 모델은 데이터셋 하나)
export interface ModelEntryRead {
  // trained:<데이터셋> · base:<저장소> · tokenizer:<폴더>
  key: string
  // 학습한 모델 · 학습 베이스 모델 · 토크나이저 (시스템 모델은 설정 › 시스템 모델에서 본다)
  source: 'trained' | 'base' | 'tokenizer'
  // 데이터셋 이름 · 허깅페이스 저장소
  name: string
  module: string | null
  dataset_id: number | null
  uses: ModelUseRead[]
  // 이 PC(storage)에서 차지하는 크기
  size_bytes: number
  last_at: string | null
  // 학습한 모델: 버전 수 · 가장 좋은 버전 · 그 점수 · 학습 중
  versions: number
  best_number: number | null
  best_score: number | null
  running: boolean
  // 베이스 모델 · 토크나이저: ready(받아 둠)
  state: string
  repo: string | null
  revision: string | null
  folder: string | null
  file_count: number
  // 베이스 모델의 크기
  total_bytes: number
}

// GET /api/v1/models
export interface ModelCatalogRead {
  entries: ModelEntryRead[]
  total_bytes: number
  free_bytes: number
  // 정리하면 비울 수 있는 크기
  cleanable_bytes: number
}

// 학습한 모델의 버전 하나
// 학습 베이스 모델 하나(기본 kcbert-large · 허깅페이스에서 받은 모델). GET /api/v1/base-models
export interface BaseModelRead {
  name: string
  // default(기본, 받지 않았으면 ready false) · hub
  source: 'default' | 'hub'
  // 이 PC에 파일이 있는지 · 받은 커밋
  ready: boolean
  revision: string
  weight_bytes: number
  model_type: string
  layers: number
  hidden: number
  // 받는 가장 긴 입력(토큰)
  max_tokens: number
}

// 받기 전에 본 저장소. POST /api/v1/base-models/inspect
export interface RepoPlanRead {
  name: string
  revision: string
  model_type: string
  layers: number
  hidden: number
  max_tokens: number
  files: { path: string; size: number }[]
  total_bytes: number
}

// 넣은 받기 작업. POST /api/v1/base-models
export interface BaseDownloadRead {
  name: string
  job_id: number
}

// 리더보드 지표 하나(모듈이 정한 이름 · 값)
export interface BoardValueRead {
  name: string
  value: number
}

// 에폭마다 손실(첫 폴드): 학습 · 검증, 검증 손실이 가장 낮았던 에폭
export interface LossCurveRead {
  train: number[]
  valid: number[]
  best_epoch: number | null
}

export interface TrainedVersionRead {
  number: number
  status: string
  base_model: string
  device: string
  // 평가셋 점수(모듈의 주 지표)
  score: number | null
  is_best: boolean
  // 학습 에이전트의 결정: 유지 · 되돌림 · 아직
  kept: boolean | null
  train_count: number
  eval_count: number
  // 학습 설정(lr · epochs · batch · max_len · folds …)
  settings: Record<string, unknown>
  seconds: number | null
  // 장치의 최대 메모리(바이트)
  peak_bytes: number | null
  // 리더보드 지표(모듈이 정한 차례). 다 학습하지 못했으면 빈 목록
  board: BoardValueRead[]
  // 에폭마다 손실(리더보드의 그림). 모듈이 적지 않았으면 null
  curve: LossCurveRead | null
  // 학습 · 평가 데이터 지문. 같으면 같은 데이터로 학습한 버전
  data_key: string | null
  size_bytes: number
  has_files: boolean
  run_id: number | null
  created_at: string
  finished_at: string | null
}

// 버전 견주기(데이터셋 화면의 리더보드). 학습이 있는 모듈이 잰다.
// 두 버전이 갈렸거나 함께 틀린 평가셋 항목 하나
export interface CompareItemRead {
  record_id: number
  text: string
  // 학습할 때의 정답 · 앞 버전이 고른 답 · 뒤 버전이 고른 답
  label: string | null
  a_label: string | null
  b_label: string | null
}

// 두 버전 견주기: 평가셋 네 칸 · 엇갈린 항목의 부호 검정 · 칸마다 항목
export interface VersionCompareRead {
  a: number
  b: number
  eval_count: number
  both_right: number
  a_only: number
  b_only: number
  both_wrong: number
  // 둘 다 틀렸는데 같은 다른 답을 고른 수
  same_wrong: number
  // 한쪽 부호 검정 p · 우연과 가를 수 없는지(모듈의 문턱)
  p: number
  same: boolean
  // 칸(a_only · b_only · both_wrong)마다 항목
  items: Record<string, CompareItemRead[]>
}

// 기준 버전(1위)과 견준 버전 하나
export interface VersionAgreementRead {
  number: number
  // 이 버전만 맞힘 · 기준 버전만 맞힘 · 둘 다 틀림
  won: number
  lost: number
  both_wrong: number
  p: number
  same: boolean
}

// 문장으로 보기(버전 N개가 항목마다 맞혔는지): 항목 하나와 버전마다 고른 답
export interface VersionItemRead {
  record_id: number
  text: string
  // 학습할 때의 정답 · 지금 정답(그 뒤 고쳤으면 다름)
  label: string | null
  current_label: string | null
  // 칸: all_right · split · suspect(모두 같은 다른 답) · mixed(모두 틀렸는데 제각각) · 같은 설정의 버전끼리 갈렸는지
  kind: string
  shaky: boolean
  // 버전마다(요청한 차례) 고른 답 · 확률
  picks: (string | null)[]
  probs: number[]
}

export interface VersionItemsRead {
  numbers: number[]
  eval: boolean
  // 모든 버전이 예측한 항목 수 · 칸마다 수(all_right · split · suspect · mixed · shaky)
  total: number
  counts: Record<string, number>
  filtered_total: number
  items: VersionItemRead[]
  // 고를 수 있는 답(번호 · 이름)
  labels: { id: number; name: string }[]
}

// GET /api/v1/models/trained/{dataset_id}
export interface TrainedLineRead {
  dataset_id: number
  dataset_name: string
  module: string
  // 새것부터
  versions: TrainedVersionRead[]
  // 체크포인트를 남길 버전 수(이 데이터셋에 정한 수, 없으면 지난번 값) · 고를 수 있는 범위
  keep_files: number
  keep_files_range: [number, number]
}

// 남길 수를 바꿀 때 보이는 버전 하나
export interface KeepVersionRead {
  number: number
  score: number | null
  is_best: boolean
  size_bytes: number
}

// 남길 체크포인트 수를 count로 두면 남는 것 · 지우는 것
export interface KeepPlanRead {
  dataset_id: number
  count: number
  // 지금 정해 둔 수
  saved: number
  keep_files_range: [number, number]
  // 남는 버전(남기는 차례) · 수 밖이지만 로드되어 남기는 버전 · 지우는 버전
  keep: KeepVersionRead[]
  held: KeepVersionRead[]
  remove: KeepVersionRead[]
  freed_bytes: number
  // 학습 중이라 끝날 때 지우는지
  deferred: boolean
}

// 남길 체크포인트 수를 바꾼 결과
export interface KeepResultRead {
  count: number
  removed: number[]
  freed_bytes: number
  deferred: boolean
}

// 정리할 수 있는 것 하나
export interface CleanupItemRead {
  // version:<모델 번호> · folder:<경로> · part:<경로>
  key: string
  name: string
  why: string
  size_bytes: number
}

// 까닭이 같은 정리 묶음: versions · folders · parts
export interface CleanupGroupRead {
  key: string
  title: string
  items: CleanupItemRead[]
}

// GET /api/v1/models/cleanup
export interface CleanupPlanRead {
  groups: CleanupGroupRead[]
  // 지우지 않는 것
  protected: { name: string; why: string }[]
  total_bytes: number
}

// POST /api/v1/models/cleanup의 답
export interface CleanupResultRead {
  removed: number
  freed_bytes: number
  skipped: number
}

/** 모델 하나를 지운 결과. */
export interface ModelRemovedRead {
  freed_bytes: number
}

/** 이 PC의 장치 하나(버전을 로드할 곳). */
export interface DeviceRead {
  // 장치 글자(cuda:0 · mps · cpu) · 사람이 읽는 이름 · 자세한 이름
  key: string
  label: string
  name: string
  is_gpu: boolean
  // 전체 · 여유 메모리(바이트). 모르면 null
  total_bytes: number | null
  free_bytes: number | null
}

// 로드한 버전의 단계: 띄우는 중 · 불러오는 중 · 로드됨 · 실패 · 멈춤 · 관리 프로세스 없음
export type LoadPhase = 'starting' | 'loading' | 'ok' | 'failed' | 'stopped' | 'no_supervisor'

/** 로드한 버전 하나와 지금 단계. */
export interface LoadedRead {
  // 버전 기록 번호(모든 데이터셋에서 하나) · 데이터셋 · 버전 번호 · 모듈 · 베이스 모델 · 점수
  model_id: number
  dataset_id: number
  dataset_name: string
  number: number
  module: string
  base_model: string
  score: number | null
  device: string
  port: number
  created_at: string
  phase: LoadPhase
  // 단계의 화면 글 · 까닭이나 장치 글
  phase_text: string
  detail: string
  // 장치 메모리(바이트) · 불러온 초. 모르면 null
  memory_bytes: number | null
  load_seconds: number | null
}

/** 로드한 버전 목록(로드한 순서). */
export interface LoadedListRead {
  items: LoadedRead[]
  max_loaded: number
}

/** 라벨 하나의 logit · 확률. */
export interface PredictLabelRead {
  name: string
  logit: number
  prob: number
}

/** 문장 하나의 예측: 토큰(잘린 뒤) · 잘린 토큰 수 · 라벨마다(확률이 높은 것부터, 맨 앞이 예측). */
export interface PredictRowRead {
  text: string
  tokens: string[]
  cut: number
  labels: PredictLabelRead[]
}

/** 예측 한 번의 결과. */
export interface PredictRead {
  rows: PredictRowRead[]
  ms: number
  max_len: number
}

/** 그래프의 버전 하나: 버전 자세히에 버전 번호 · 부모(이어 학습한 버전) · 데이터셋을 더한 것. */
export interface GraphVersionRead extends TrainedVersionRead {
  id: number
  parent_id: number | null
  dataset_id: number
  dataset_name: string
  module: string
}

/** 베이스 모델(나무) 하나: 버전들의 바탕 모델. */
export interface GraphRootRead {
  name: string
  // 기본 kcbert-large · 허깅페이스에서 받은 모델
  source: 'default' | 'other'
}

/** 버전 그래프. */
export interface GraphRead {
  roots: GraphRootRead[]
  versions: GraphVersionRead[]
  busy_dataset_ids: number[]
}


// ---------- 분할 (분류 · 검색이 같은 모양을 쓴다) ----------

// 학습 한 번에서 분할이 쓰이는 자리: 학습 · 검증 · 평가 · 안 씀 (분할에는 두지 않고 학습할 때 고른다)
export type TrainingRole = 'train' | 'dev' | 'eval' | 'none'

// 나누기 방법: random 라벨 상관없이 · label_share 라벨별 비율 · label_count 라벨별 개수 (화면은 [비율 | 개수] + 라벨별 체크)
export type SplitMethod = 'random' | 'label_share' | 'label_count'

// 분할을 바꾼 일의 종류
export type SplitLogKind = 'import' | 'split' | 'fix' | 'move' | 'merge' | 'delete'

// 분할 하나와 그 항목 수
export interface SplitRead {
  id: number
  name: string
  position: number
  note: string
  count: number
  share: number
}

// 나눠 보기 표의 한 줄: 분할 열쇠('s<번호>' · 'n<차례>' · 'none')마다 수
export interface SplitBreakdownRowRead {
  name: string
  counts: Record<string, number>
  after?: Record<string, number> | null
}

export interface SplitBreakdownRead {
  // 줄의 뜻 (라벨 · 출처)
  title: string
  rows: SplitBreakdownRowRead[]
}

// 분할 기록의 요약
export interface SplitLogSummary {
  title?: string
  detail?: string
  counts?: { name: string; before: number; after: number }[]
  moved?: number
}

export interface SplitLogRead {
  id: number
  kind: SplitLogKind
  summary: SplitLogSummary
  moved: number
  undoable: boolean
  undone_at: string | null
  created_at: string
}

export interface SplitUnitRead {
  key: string
  name: string
  hint: string
}

// GET <모듈>/datasets/{id}/splits: 분할 탭
export interface SplitsRead {
  total: number
  unassigned: number
  splits: SplitRead[]
  leak_groups: number
  leak_items: number
  grade: 'good' | 'warn'
  breakdown: SplitBreakdownRead
  logs: SplitLogRead[]
  units: SplitUnitRead[]
  default_unit: string
  methods: SplitMethod[]
  synthetic: number
  // 규칙으로 새 항목의 분할을 정할 때 test 비율(%, 나머지는 train)
  eval_share: number
}

// 나누기에서 항목을 받을 분할: 있는 분할 또는 새 이름, 비율(%) 또는 수
export interface SplitOutputCreate {
  split_id?: number | null
  name?: string | null
  share?: number | null
  count?: number | null
}

// 나누기 입력 (미리 보기 · 적용이 같은 입력)
export interface SplitRequestCreate {
  target: 'all' | 'from' | 'unassigned'
  source_split_id?: number | null
  outputs: SplitOutputCreate[]
  unit: string
  method: SplitMethod
  // 랜덤 시드 (같은 시드 = 같은 결과)
  seed: number
  // AI가 만든 항목: 그대로 둠 · 함께 나눔
  synthetic: 'keep' | 'split'
}

export interface SplitPreviewColumnRead {
  key: string
  name: string
  is_new: boolean
  before: number
  after: number
}

export interface SplitPreviewRead {
  columns: SplitPreviewColumnRead[]
  moved: number
  units: number
  leaks_before: number
  leaks_after: number
  unit_leaks: Record<string, number>
  breakdown: SplitBreakdownRead
}

// 가져오기의 분할 계획
export interface SplitPlanValueCreate {
  value: string
  name: string
}

export interface SplitPlanCreate {
  mode: 'source' | 'existing' | 'new' | 'rule'
  values: SplitPlanValueCreate[]
  split_id?: number | null
  name?: string | null
  follow_groups: boolean
}

// 모듈이 분할 부품에 넘기는 API (모듈의 /datasets/{id}/splits…)
export interface SplitApi {
  get(datasetId: number, signal?: AbortSignal): Promise<SplitsRead>
  create(datasetId: number, body: { name: string }): Promise<SplitRead>
  update(datasetId: number, splitId: number, body: { name: string }): Promise<SplitsRead>
  remove(datasetId: number, splitId: number, mergeInto?: number | null): Promise<SplitsRead>
  preview(datasetId: number, body: SplitRequestCreate, signal?: AbortSignal): Promise<SplitPreviewRead>
  apply(datasetId: number, body: SplitRequestCreate): Promise<SplitsRead>
  previewFix?(datasetId: number, protectEval: boolean): Promise<SplitPreviewRead>
  fixLeaks(datasetId: number, protectEval?: boolean): Promise<SplitsRead>
  undo(datasetId: number, logId: number): Promise<SplitsRead>
}

// 학습 준비 카드의 분할 줄: 분할마다 이번 학습의 자리 (system/schemas.TrainingSplitRead)
export interface TrainingSplitRead {
  // 분할 번호(분할 없는 항목은 null) · 이름
  id: number | null
  name: string
  // 학습에 쓸 수 있는 항목 수(분류 라벨 있는 문장 · 검색 정답이 있는 질의)
  count: number
  // 이번 학습의 자리: 학습 · 검증(검색만) · 평가 · 안 씀
  role: TrainingRole
}

// ---------- 모델 평가 (모델 모드 평가 탭: 줄 = 버전 · 베이스, 열 = 대상) ----------

// 평가 표에서 고를 지표 하나 (검색 nDCG@10 · Recall@10 · MRR@10 · 1위, 분류 Accuracy · Precision · Recall · F1)
export interface ModelEvalMetricRead {
  key: string
  name: string
}

// 평가 표의 줄 하나: 버전 'v<번호>' · 베이스 모델을 학습 없이 'base:<이름>'
export interface ModelEvalRowRead {
  key: string
  // 버전 번호(베이스 줄은 null)
  number: number | null
  base_model: string
  // 둘째 줄: 학습률 · 에폭 · 배치 · '학습 안 함'
  sub: string
  // 잴 수 있는지(파일 있음 · 라벨 이름 있음)와 못 재는 까닭
  ready: boolean
  blocked: string | null
  // 학습 때 평가 자리였던 분할 이름 · 그때 점수(지표 열쇠마다)
  trained_eval: string[]
  trained_metrics: Record<string, number>
}

// 평가 표의 열 하나: 데이터셋 안의 분할 'split:<번호>' · 다른 데이터셋의 분할 'data:<데이터셋>:split:<번호>'
export interface ModelEvalColumnRead {
  key: string
  name: string
  group: 'in' | 'out'
  dataset_id: number | null
  dataset_name: string | null
  split_id: number | null
  // 잴 항목 수(검색 정답 있는 질의 · 분류 라벨 있는 문장) · 문서 풀(검색만)
  items: number
  documents: number | null
  // 밖 열이라 뺄 수 있음 · 그 데이터셋 · 분할이 없어짐
  removable: boolean
  missing: boolean
}

// 평가 표의 칸 하나 (줄 × 열): 가장 최근 점수 또는 기다림 · 도는 중
export interface ModelEvalCellRead {
  row: string
  column: string
  status: 'done' | 'skipped' | 'queued' | 'running' | 'failed' | 'stopped'
  metrics: Record<string, number>
  score_id: number | null
  eval_id: number | null
  error: string | null
  phase?: string | null
  done?: number | null
  total?: number | null
}

// 기다리거나 도는 평가 한 번 (버전 하나 · 로드할 곳 하나 · 대상 여럿)
export interface ModelEvalRunRead {
  id: number
  row: string
  device: string
  status: 'queued' | 'running' | 'done' | 'failed' | 'stopped'
  targets: string[]
  current: string | null
  phase: string | null
  done: number | null
  total: number | null
  error: string | null
  created_at: string
}

// 평가 탭 전체
export interface ModelEvalBoardRead {
  metrics: ModelEvalMetricRead[]
  rows: ModelEvalRowRead[]
  columns: ModelEvalColumnRead[]
  cells: ModelEvalCellRead[]
  runs: ModelEvalRunRead[]
  // 다른 데이터셋 열을 더할 수 있는지(검색만)
  can_add_out: boolean
}

// 잴 칸 하나
export interface ModelEvalCellCreate {
  row: string
  column: string
}

// 고른 칸의 어림: 평가 수(줄마다 한 번) · 대상 수 · 잴 항목 수 · 장치마다 맞음 · 막힘
export interface ModelEvalPlanRead {
  evals: number
  targets: number
  items: number
  devices: DeviceFitRead[]
  blocked: string | null
}

// 로드할 곳 하나와 맞음 (seconds는 고른 평가 모두의 어림)
export interface DeviceFitRead {
  key: string
  label: string
  name: string
  fit: 'fits' | 'tight' | 'no' | 'slow'
  need_bytes: number
  free_bytes: number | null
  seconds: number
  recommended: boolean
}

// 데이터셋 밖 열 후보: 같은 모듈의 다른 데이터셋과 그 분할들
export interface ModelEvalDatasetOptionRead {
  dataset_id: number
  name: string
  documents: number
  splits: { target: string; name: string; items: number; added: boolean }[]
}

// 칸 자세히의 이름: 값 한 줄 (지표는 베이스와 견줌)
export interface ModelEvalValueRead {
  name: string
  value: string
  base?: string | null
}

// 칸 자세히의 항목 하나 (틀린 것 먼저)
export interface ModelEvalItemRead {
  text: string
  ok: boolean
  main: string
  sub?: string | null
}

// 칸 자세히 (곁 패널)
export interface ModelEvalScoreRead {
  score_id: number
  row: string
  column: string
  title: string
  status: 'done' | 'skipped'
  error: string | null
  metrics: ModelEvalValueRead[]
  facts: ModelEvalValueRead[]
  buckets: ModelEvalValueRead[]
  items: ModelEvalItemRead[]
  total_items: number
}

// 모듈이 평가 탭에 주는 낱말: 항목 이름(질의 · 문장) · 곁 패널의 칸 이름 · 항목 칸 머리 · 밖 열을 못 더하는 까닭(분류 '라벨 고정')
export interface ModelEvalWords {
  item: string
  buckets: string
  itemHead: string
  outLocked: string | null
}

// 모듈이 평가 탭에 넘기는 API (모듈 앞머리만 다르고 경로 모양은 같다)
export interface ModelEvalApi {
  board: (datasetId: number, signal?: AbortSignal) => Promise<ModelEvalBoardRead>
  plan: (datasetId: number, cells: ModelEvalCellCreate[], signal?: AbortSignal) => Promise<ModelEvalPlanRead>
  start: (datasetId: number, cells: ModelEvalCellCreate[], device: string) => Promise<ModelEvalBoardRead>
  stop: (evalId: number) => Promise<ModelEvalBoardRead>
  score: (scoreId: number, signal?: AbortSignal) => Promise<ModelEvalScoreRead>
  options: (datasetId: number) => Promise<ModelEvalDatasetOptionRead[]>
  addColumn: (datasetId: number, target: string) => Promise<ModelEvalBoardRead>
  removeColumn: (datasetId: number, target: string) => Promise<ModelEvalBoardRead>
}
