// 평가 모듈 API를 부르는 함수. 주소 하나에 함수 하나이고, 이름은 백엔드 라우터 함수와 같다.
// 모두 /api/v1/evaluation 아래에 있다. 실패하면 system/http.ts의 ApiError(한국어 문장)를 던진다.
// 파일 올리기 · 허깅페이스 미리 보기 · 가져오기 기록 · 작업 · 내려받기는 system/api.ts에 있다.
import { request } from '@/system/http'
import type { ExampleRead, ExportRead, HelperLeftRead, HelperRunRead, ImportRead } from '@/system/types'
import type { FixAdds } from '@/system/helper/useHelper'

import type {
  AnalysisStateRead,
  ChangedRead,
  ChangeRead,
  CheckKey,
  DatasetRead,
  DatasetSummaryRead,
  ExportCreate,
  ExportPreviewRead,
  FieldMapping,
  HelperStateRead,
  HelperUndoRead,
  ImportCreate,
  MappingSuggestCreate,
  OverviewRead,
  ReviewQueueRead,
  RunDecisionRead,
  RunPageRead,
  RunQuery,
  RunRead,
  SettingsRead,
  SettingsUpdate,
  TaskBulkUpdate,
  TaskDecisionCreate,
  TaskDecisionRead,
  TaskRead,
  ValidationRead,
  VerdictCreate,
} from '@/modules/evaluation/types'

const BASE = '/api/v1/evaluation'

// ---------- 데이터셋 ----------

/** 평가 데이터셋 목록과 개수. 최근에 고친 것부터. */
export function listDatasets(signal?: AbortSignal): Promise<DatasetSummaryRead[]> {
  return request('GET', `${BASE}/datasets`, { signal })
}

/** 데이터셋 하나. 없으면 404. */
export function getDataset(datasetId: number, signal?: AbortSignal): Promise<DatasetRead> {
  return request('GET', `${BASE}/datasets/${datasetId}`, { signal })
}

/** 데이터셋 설정 고치기(사람에게 넘길 확률 범위). */
export function updateSettings(datasetId: number, data: SettingsUpdate): Promise<SettingsRead> {
  return request('PATCH', `${BASE}/datasets/${datasetId}/settings`, { body: data })
}

/** 데이터셋을 과제 · 실행 · 판정 · 가져오기 기록까지 지운다. 가져오는 중이면 409. */
export function deleteDataset(datasetId: number): Promise<void> {
  return request('DELETE', `${BASE}/datasets/${datasetId}`)
}

// ---------- 가져오기 ----------

/** 원본의 열 이름으로 가져올 것과 칸을 짐작한다. */
export function suggestMapping(data: MappingSuggestCreate): Promise<FieldMapping> {
  return request('POST', `${BASE}/mapping/suggest`, { body: data })
}

/** 내장 예시 데이터 목록 (심은 문제 · 이미 넣었으면 그 데이터셋 번호). */
export function listExamples(signal?: AbortSignal): Promise<ExampleRead[]> {
  return request('GET', `${BASE}/examples`, { signal })
}

/** 내장 예시를 새 데이터셋으로 가져오기 시작. 이미 넣었으면 409. */
export function installExample(key: string): Promise<ImportRead> {
  return request('POST', `${BASE}/examples/${key}`)
}

/** 가져오기 시작. 진행률은 system의 작업 API로 본다. */
export function createImport(data: ImportCreate): Promise<ImportRead> {
  return request('POST', `${BASE}/imports`, { body: data })
}

// ---------- 진단 · 분석 · 검증 ----------

/** 데이터셋 진단: 검사마다 수 · 등급과 흐름의 지금 단계. */
export function getOverview(datasetId: number, signal?: AbortSignal): Promise<OverviewRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/overview`, { signal })
}

/** 분석 상태: 다 만든 것 · 도는 것 · 분석 이후 바뀌었는지. */
export function getAnalysis(datasetId: number, signal?: AbortSignal): Promise<AnalysisStateRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/analysis`, { signal })
}

/** 분석 만들기(임베딩 · 학습 데이터 대조 · 판정 모델 두 순서 판정). 할 수 있는 일이 없으면 422, 만드는 중이면 409. */
export function startAnalysis(datasetId: number): Promise<AnalysisStateRead> {
  return request('POST', `${BASE}/datasets/${datasetId}/analysis`)
}

/** 만드는 중인 분석 멈추기. */
export function cancelAnalysis(datasetId: number): Promise<AnalysisStateRead> {
  return request('POST', `${BASE}/datasets/${datasetId}/analysis/cancel`)
}

/** 채점기 검증: 네 수 · 질문마다 · 혼동 표 · 보정 · 넘기기 곡선. */
export function getValidation(datasetId: number, signal?: AbortSignal): Promise<ValidationRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/validation`, { signal })
}

// ---------- 과제 · 실행 · 검토 ----------

/** 실행 목록. 상태 · 문제 · 출처 · 검색어(과제 글)로 거른다. */
export function listRuns(datasetId: number, query: RunQuery = {}, signal?: AbortSignal): Promise<RunPageRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/runs`, { query: { ...query }, signal })
}

/** 실행 한 건 (메시지 · 판정들 · 사람 정답 · 채점기 제안 · 남은 문제). */
export function getRun(runId: number, signal?: AbortSignal): Promise<RunRead> {
  return request('GET', `${BASE}/runs/${runId}`, { signal })
}

/** 과제 한 건 (글 · 실행들 · 겹친 학습 글 · 같은 과제 짝). */
export function getTask(taskId: number, signal?: AbortSignal): Promise<TaskRead> {
  return request('GET', `${BASE}/tasks/${taskId}`, { signal })
}

/** 검토 큐: 한 검사의 문제가 남은 번호들(과제 검사면 과제 번호). */
export function getReviewQueue(datasetId: number, check: CheckKey, signal?: AbortSignal): Promise<ReviewQueueRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/review`, { query: { check }, signal })
}

/** 사람 판정 하나(성공 · 실패와 틀린 단계 · 실패 유형). 만든 실패이거나 단계가 범위 밖이면 422. */
export function decideRun(runId: number, data: VerdictCreate): Promise<RunDecisionRead> {
  return request('POST', `${BASE}/runs/${runId}/verdict`, { body: data })
}

/** 과제 결정 하나(평가에서 빼기 · 같은 과제 합치기 · 그대로 두기). 합칠 짝이 없으면 409. */
export function decideTask(taskId: number, data: TaskDecisionCreate): Promise<TaskDecisionRead> {
  return request('POST', `${BASE}/tasks/${taskId}/decide`, { body: data })
}

/** 되돌리지 않은 결정 기록, 최근 것부터. */
export function listChanges(datasetId: number, signal?: AbortSignal): Promise<ChangeRead[]> {
  return request('GET', `${BASE}/datasets/${datasetId}/changes`, { signal })
}

/** 결정 하나 되돌리기. 이미 되돌렸거나 그 뒤에 바뀌었으면 409. */
export function undoChange(changeId: number): Promise<ChangeRead> {
  return request('POST', `${BASE}/changes/${changeId}/undo`)
}

/** 여러 과제를 평가에서 빼거나 되살린다. */
export function bulkUpdateTasks(datasetId: number, data: TaskBulkUpdate): Promise<ChangedRead> {
  return request('POST', `${BASE}/datasets/${datasetId}/tasks/bulk`, { body: data })
}

/** 휴지통 비우기: 평가에서 뺀 과제(와 실행 · 판정)를 영구히 지운다. */
export function emptyTrash(datasetId: number): Promise<ChangedRead> {
  return request('DELETE', `${BASE}/datasets/${datasetId}/trash`)
}

// ---------- LLM 에이전트 ----------

/** 데이터셋의 가장 최근 에이전트 실행과 되돌린 카드 번호들. */
export function getHelper(datasetId: number, signal?: AbortSignal): Promise<HelperStateRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/helper`, { signal })
}

/** 에이전트 시작. 분석이 없거나 오래됐으면 먼저 다시 만든다. LLM이 없으면 422, 이미 도는 중이면 409. */
export function startHelper(datasetId: number): Promise<HelperRunRead> {
  return request('POST', `${BASE}/datasets/${datasetId}/helper`)
}

/** 허락에 답한다 (실패 만들기). 기다리는 중이 아니면 409. */
export function answerHelperPermission(runId: number, approve: boolean): Promise<HelperRunRead> {
  return request('POST', `${BASE}/helper/${runId}/permission`, { body: { approve } })
}

/** 에이전트가 끝난 뒤 남은 것 (지금 진단으로 센다). */
export function getHelperLeft(datasetId: number, signal?: AbortSignal): Promise<HelperLeftRead> {
  return request('GET', `${BASE}/datasets/${datasetId}/helper/left`, { signal })
}

/** 고른 남은 것을 AI로 고치기. adds는 실패 예 부족의 유형마다 만들 수. */
export function fixHelper(datasetId: number, keys: string[], adds?: FixAdds): Promise<HelperRunRead> {
  return request('POST', `${BASE}/datasets/${datasetId}/helper/fix`, { body: { keys, adds: adds ?? {} } })
}

/** 에이전트가 바꾼 것을 되돌린다(eventId가 있으면 그 카드만). 도는 중이면 409. */
export function undoHelper(runId: number, eventId?: number): Promise<HelperUndoRead> {
  return request('POST', `${BASE}/helper/${runId}/undo`, { body: { event_id: eventId ?? null } })
}

// ---------- 내보내기 ----------

/** 내보내기 미리 보기: 첫 줄 · 파일마다 줄 수 · 남은 문제 · 막힘. */
export function previewExport(datasetId: number, data: ExportCreate): Promise<ExportPreviewRead> {
  return request('POST', `${BASE}/datasets/${datasetId}/exports/preview`, { body: data })
}

/** 내보내기 시작. 시험지에 심각이 남으면 409, 넣을 줄이 없으면 422. */
export function createExport(datasetId: number, data: ExportCreate): Promise<ExportRead[]> {
  return request('POST', `${BASE}/datasets/${datasetId}/exports`, { body: data })
}
