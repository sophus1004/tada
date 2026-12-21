// 지식 정리의 실행 계획, 검토본 및 원문 근거. 확인한 계획과 결정 시점의 버전을 서버에 돌려준다.
import { request } from '@/system/http'
import type { SourcePositionRead } from '@/modules/retrieval/types'

export interface Scope {
  limit: number | null
  offset: number
  document_id: number | null
  document_ids?: number[] | null
  max_calls: number
}

export interface Plan {
  scope: Scope
  documents: number
  total: number
  units: number
  skipped: number
  sample?: {title: string; quote: string; attributes: Record<string,string>}[]
  characters: number
  model: string | null
  provider: string | null
  host: string | null
  estimated_calls: number
  max_calls: number
  fingerprint: string
  agent: number
}

export const statusName = { queued: '대기 중', running: '정리 중', done: '검토 가능', failed: '실패', canceled: '취소됨' }
export const phases = { extract: '핵심 사실 찾기', relate: '조건과 충돌 비교', compose: '업무별 안내 구성' }
export interface Run {
  id: number
  plan: Plan
  created_at: string
  calls: number
  tokens: number
  status: keyof typeof statusName
  phase: keyof typeof phases | null
  error: string | null
  cancel_requested: boolean
}
export const stateName = {
  all: '전체', conflict: '충돌', draft: '검토 전', blocked: '사실 확인 필요',
  held: '보류', stale: '근거 변경', approved: '확정', rejected: '제외',
}
export const actionName = {
  approve: '확정', reject: '제외', hold: '보류', edit: '수정', undo: '되돌리기',
  choose: '이 내용 채택', separate: '조건별로 분리',
}
export const relationName = { exception: '예외', condition: '조건 차이', revision: '개정', conflict: '내용 충돌' }
export type Kind = 'fact' | 'topic'
export type State = keyof typeof stateName
export type Action = keyof typeof actionName
type Relation = keyof typeof relationName

export interface Summary {
  kind: Kind
  state: State
  number: number
  text: string
  count: number
  conflicts: number[]
  relations: Relation[]
}
export interface Proof {
  document_id: number
  leaf_id: number | null
  version: number
  title: string
  quote: string
  start: number
  end: number
  migrated: boolean
  current: boolean
  row_version: number
  sources: SourcePositionRead[]
}
export interface Detail extends Summary {
  content: {
    condition?: string
    effective?: string
    links?: { number: number; kind: Relation; reason: string; older: boolean }[]
    merged?: string[]
    members?: number[]
  }
  proofs: Proof[]
}
export interface Review {
  version: number
  counts: Partial<Record<State, number>>
  kinds: Partial<Record<Kind, number>>
  total: number
  rows: Summary[]
  selected: (Detail & { related: Detail[]; topics: Summary[]
    questions: {id:number; text:string; grade:number; document_id:number; conflict:boolean}[] }) | null
  history: { action: Action; version: number; reason: string; at: string; number: number }[]
}
export interface Decision {
  action: Action
  number?: number
  reason?: string
  text?: string
  members?: number[]
}
export const knowledgeApi = (datasetId: number) => {
  const base = '/api/v1/retrieval/datasets/' + datasetId + '/knowledge'
  return {
    runs: (signal: AbortSignal) => request<Run[]>('GET', base, { signal }),
    plan: (body: Scope, signal: AbortSignal) => request<Plan>('POST', base + '/plan', { body, signal }),
    start: (plan: Plan) => request<{id: number}>('POST', base + '/preview', {
      body: { ...plan.scope, fingerprint: plan.fingerprint },
    }),
    stop: (id: number) => request('POST', base + '/' + id + '/cancel'),
    read: (id: number, query: {kind: Kind; state: State; q: string; offset: number; number?: number}, signal: AbortSignal) =>
      request<Review>('GET', base + '/' + id, {query, signal}),
    decide: (id: number, version: number, decision: Decision) =>
      request('POST', base + '/' + id + '/decisions', {body: { ...decision, version }}),
  }
}

export interface FactSource {
  document_id: number
  leaf_id: number
  row_version: number
  title: string
  quote: string
  start: number
}

export interface QuestionFact {
  number: number
  statement: string
  condition: string
  effective: string
  topic: string
  protected: boolean
  used: boolean
  sources: FactSource[]
}

export interface QuestionDraft {
  id: number
  text: string
  number: number
  model: string
  stale: boolean
}

export interface QuestionPlan {
  version: number
  fingerprint: string
  model: string | null
  host: string | null
  provider: string | null
  train: number
  dev: number
  evaluation: number
  leaks: number
  dropped: number
  facts: QuestionFact[]
  drafts: QuestionDraft[]
}

export function factQuestionApi(dataset: number, run: number) {
  const path = '/api/v1/retrieval/datasets/' + dataset + '/knowledge/' + run + '/questions/'
  return {
    plan: (signal: AbortSignal) => request<QuestionPlan>('GET', path + 'plan', { signal }),
    generate: (plan: QuestionPlan, numbers: number[], count: number) =>
      request<{ added: number; tokens: number }>('POST', path + 'generate', {
        body: { version: plan.version, fingerprint: plan.fingerprint, numbers, count },
      }),
    save: (version: number, choices: {id: number; text: string}[]) =>
      request<{ ids: number[] }>('POST', path + 'apply', { body: { version, choices } }),
    evaluate: (version: number, number: number, text: string) =>
      request('POST', path + 'evaluation', { body: { version, number, text } }),
    discard: (version: number, ids: number[]) =>
      request('POST', path + 'discard', { body: { version, ids } }),
  }
}
