// 스튜디오 API(/api/v1/studio)의 모양. 이름은 백엔드(src/tada/studio/schemas.py)와 같다.

// 버전의 상태: 짜는 중 · 답 기다림 · 다 짬(초안) · 실패
export type FlowStatus = 'building' | 'asking' | 'ready' | 'failed'

// 요청 종류: 새로 · 고치기 · 답
export type FlowRequestKind = 'create' | 'change' | 'answer'

// LLM과 규칙이 짠 단계 하나(그림의 칸). key는 그림의 자리(in · clean · cls · gate · map · out · review · out2)
export interface FlowStep {
  key: string
  kind: string
  title: string
  facts: string
  threshold?: number
  table?: Record<string, string>
  field?: string
  guessed?: boolean
  url?: string | null
}

// 워크플로우(spec): 이름 · 한 줄 계획 · 쓰는 버전 · 단계
export interface FlowSpec {
  name?: string
  summary?: string
  model?: {
    id: number
    dataset_id: number
    number: number
    name: string
    base_model: string
    score: number | null
    labels: string[]
  }
  steps?: FlowStep[]
}

// 스스로 묻고 답한 한 줄
export interface FlowSay {
  q: string
  a: string
}

// 만드는 단계 줄(계획 · 버전 고르기 · 단계 짜기 · 문턱 · 시험 · 물어볼 것 · 보고)
export interface FlowBuildStep {
  key: string
  title: string
  status: 'running' | 'done' | 'skipped' | 'ask'
  facts: string
  say: FlowSay[]
}

// 평가셋 문턱 표의 한 줄
export interface FlowThresholdRow {
  th: number
  auto: number
  correct: number
  share: number
  accuracy: number | null
}

// 시험 한 줄: 예시 입력이 워크플로우를 지난 길
export interface FlowTestRow {
  text: string
  cut: boolean
  label: string
  prob: number
  route: 'auto' | 'review'
  value: string | null
  path: string[]
}

// 보고(규칙이 잰 것 + LLM 두 줄)
export interface FlowReport {
  target?: number
  threshold?: number
  thresholds?: FlowThresholdRow[]
  tests?: { skipped: string | null; rows: FlowTestRow[]; ms?: number }
  questions?: { key: string; question: string }[]
  checks?: { name: string; ok: boolean }[]
  changed?: string[]
  say?: FlowSay[]
  seconds?: number
}

export interface FlowVersionRead {
  number: number
  kind: FlowRequestKind
  request: string
  status: FlowStatus
  spec: FlowSpec
  steps: FlowBuildStep[]
  report: FlowReport
  error: string | null
  tokens: number
  created_at: string
  finished_at: string | null
}

// LLM에 보이는 버전 후보(파일 · 라벨 이름이 있는 다 학습한 버전)
export interface CandidateRead {
  id: number
  dataset_id: number
  number: number
  name: string
  base_model: string
  score: number | null
  labels: string[]
  loaded: boolean
}

export interface FlowRead {
  id: number
  name: string
  status: FlowStatus
  versions: number
  model_name: string | null
  updated_at: string
}

export interface FlowDetailRead {
  id: number
  name: string
  created_at: string
  updated_at: string
  versions: FlowVersionRead[]
}
