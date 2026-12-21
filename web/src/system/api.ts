// 시스템 API를 부르는 함수: 올린 파일, 허깅페이스 미리 보기, 데이터셋 목록, 가져오기 기록, 작업, 작업 실행기, 내보낸 파일,
// 외부 모델 연결, 모델 목록, 버전 로드 · 언로드 · 예측, 학습 베이스 모델.
// 주소 하나에 함수 하나이고, 이름은 백엔드 라우터 함수와 같다. 모두 /api/v1 아래에 있다.
// 실패하면 http.ts의 ApiError(한국어 문장)를 던진다. 모듈만의 API는 각 모듈의 api.ts에 있다.
import { request, upload, type UploadOptions } from '@/system/http'
import type {
  BaseDownloadRead,
  RepoPlanRead,
  CleanupPlanRead,
  CleanupResultRead,
  ConnectionCheckCreate,
  ConnectionCheckRead,
  ConnectionCreate,
  ConnectionRead,
  ConnectionRole,
  ConnectionUpdate,
  EmbeddedRowRead,
  DatasetRead,
  DeviceRead,
  ExportRead,
  FilePreviewRead,
  HelperEventRead,
  AgentProgress,
  HelperRunRead,
  HuggingFacePreviewRead,
  HuggingFacePreviewRequest,
  ImportRead,
  JobPageRead,
  JobQuery,
  JobRead,
  KeepPlanRead,
  KeepResultRead,
  GraphRead,
  LoadedListRead,
  LoadedRead,
  ModelCatalogRead,
  ModelRemovedRead,
  ModelSettingsRead,
  PredictRead,
  TrainedLineRead,
  WorkersRead,
} from '@/system/types'

const BASE = '/api/v1'

// ---------- 올린 파일 ----------

/** 파일(.csv·.tsv·.xlsx·.jsonl)을 올리고 처음 20줄을 미리 본다. 진행률은 options.onProgress로 받는다. */
export function uploadFile(file: File, options: UploadOptions = {}): Promise<FilePreviewRead> {
  const form = new FormData()
  form.append('file', file)
  return upload(`${BASE}/uploads`, form, options)
}

/** 올린 파일의 다른 시트를 미리 본다. 올린 파일이 없으면 404. */
export function previewUpload(
  uploadId: string,
  sheet: string | null,
  signal?: AbortSignal,
): Promise<FilePreviewRead> {
  return request('GET', `${BASE}/uploads/${uploadId}/preview`, { query: { sheet }, signal })
}

// ---------- 허깅페이스 ----------

/** 허깅페이스 데이터셋을 미리 본다. 없으면 404, 인터넷이 안 되면 502. */
export function previewHuggingFace(
  data: HuggingFacePreviewRequest,
  signal?: AbortSignal,
): Promise<HuggingFacePreviewRead> {
  return request('POST', `${BASE}/huggingface/preview`, { body: data, signal })
}

// ---------- 데이터셋 목록 ----------

/** 모든 모듈의 데이터셋 목록. 최근에 고친 것부터. */
export function listDatasets(signal?: AbortSignal): Promise<DatasetRead[]> {
  return request('GET', `${BASE}/datasets`, { signal })
}

/** 데이터셋의 가져오기 기록. 최근 것부터. */
export function listImports(datasetId: number, signal?: AbortSignal): Promise<ImportRead[]> {
  return request('GET', `${BASE}/datasets/${datasetId}/imports`, { signal })
}

// ---------- 가져오기 기록 · 작업 ----------

/** 가져오기 하나의 결과. */
export function getImport(importId: number, signal?: AbortSignal): Promise<ImportRead> {
  return request('GET', `${BASE}/imports/${importId}`, { signal })
}

/** 받기 전에 허깅페이스 저장소를 살핀다(버전 · 모양 · 받을 파일) */
export function inspectBaseModel(name: string, signal?: AbortSignal): Promise<RepoPlanRead> {
  return request('POST', `${BASE}/base-models/inspect`, { body: { name }, signal })
}

/** 베이스 모델 받기 작업을 넣는다 */
export function downloadBaseModel(name: string): Promise<BaseDownloadRead> {
  return request('POST', `${BASE}/base-models`, { body: { name } })
}

export function getJob(jobId: number, signal?: AbortSignal): Promise<JobRead> {
  return request('GET', `${BASE}/jobs/${jobId}`, { signal })
}

/** 작업 목록 한 쪽(최근에 넣은 것부터)과 상태별 수. status는 여러 개를 함께 거를 수 있다. */
export function listJobs(query: JobQuery, signal?: AbortSignal): Promise<JobPageRead> {
  // 같은 이름(status)을 여러 번 보내야 해서 주소 뒤를 직접 만든다.
  const params = new URLSearchParams()
  for (const status of query.status ?? []) params.append('status', status)
  for (const [key, value] of Object.entries(query)) {
    const isSimple = key !== 'status' && value !== undefined && value !== null && value !== ''
    if (isSimple) params.set(key, String(value))
  }
  const search = params.toString()
  return request('GET', `${BASE}/jobs${search ? `?${search}` : ''}`, { signal })
}

// ---------- 작업 실행기 ----------

/** 정한 작업 실행기 수 · 번호마다 상태와 도는 작업 · 도는 작업과 대기 작업 수. */
export function getWorkers(signal?: AbortSignal): Promise<WorkersRead> {
  return request('GET', `${BASE}/workers`, { signal })
}

/** 작업 실행기 수를 바꾼다. 관리 프로세스가 몇 초 안에 늘리거나 줄인다. */
export function updateWorkers(count: number): Promise<WorkersRead> {
  return request('PUT', `${BASE}/workers`, { body: { count } })
}

// ---------- 내보낸 파일 ----------

/** 데이터셋의 내보내기 기록(최근 것부터). */
export function listExports(datasetId: number, signal?: AbortSignal): Promise<ExportRead[]> {
  return request('GET', `${BASE}/exports`, { query: { dataset_id: datasetId }, signal })
}

/** 내보내기 한 번. 없으면 404. */
export function getExport(exportId: number, signal?: AbortSignal): Promise<ExportRead> {
  return request('GET', `${BASE}/exports/${exportId}`, { signal })
}

/** 내보낸 파일을 내려받는 주소. <a href download>로 쓴다. */
export function exportFileUrl(exportId: number): string {
  return `${BASE}/exports/${exportId}/file`
}

// ---------- 외부 모델 연결 ----------

/** 등록한 시스템 모델 모두(로드해 둔 내장 모델 포함)와 마지막 확인 결과 · 기본인지. 역할 차례. */
export function listConnections(signal?: AbortSignal): Promise<ConnectionRead[]> {
  return request('GET', `${BASE}/connections`, { signal })
}

/** 저장하지 않고 연결만 확인한다. 키를 비웠으면 connection_id 줄의 키를 쓴다. */
export function checkConnection(data: ConnectionCheckCreate): Promise<ConnectionCheckRead> {
  return request('POST', `${BASE}/connections/check`, { body: data })
}

/** 모델을 등록하고 바로 확인한다. 역할의 첫 모델이면 기본이 된다. */
export function createConnection(data: ConnectionCreate): Promise<ConnectionRead> {
  return request('POST', `${BASE}/connections`, { body: data })
}

/** 등록한 모델을 고치고 바로 확인한다. 키를 비우면 저장된 키를 그대로 둔다. */
export function updateConnection(id: number, data: ConnectionUpdate): Promise<ConnectionRead> {
  return request('PUT', `${BASE}/connections/${id}`, { body: data })
}

/** 등록한 모델을 지운다. 기본이었으면 다음 모델(내장 · 가장 먼저 등록한 것)이 기본이 된다. */
export function deleteConnection(id: number): Promise<void> {
  return request('DELETE', `${BASE}/connections/${id}`)
}

/** 역할의 기본을 고른다. null은 로드해 둔 내장 모델. */
export function setDefaultConnection(role: ConnectionRole, connectionId: number | null): Promise<void> {
  return request('PUT', `${BASE}/connections/defaults/${role}`, { body: { connection_id: connectionId } })
}

// ---------- LLM 에이전트 ----------

export function listAgentProgress(datasetId?: number, signal?: AbortSignal): Promise<AgentProgress[]> {
  return request('GET', BASE + '/helper/latest', { query: { dataset_id: datasetId }, signal })
}

/** 에이전트 실행 한 번의 상태 · 단계 줄 · 사용량. 없으면 404. */
export function getHelperRun(runId: number, signal?: AbortSignal): Promise<HelperRunRead> {
  return request('GET', `${BASE}/helper/runs/${runId}`, { signal })
}

/** after 번호 다음 사건들(번호 순서). 에이전트 창이 1초마다 이어 읽는다. */
export function listHelperEvents(runId: number, after: number, signal?: AbortSignal): Promise<HelperEventRead[]> {
  return request('GET', `${BASE}/helper/runs/${runId}/events`, { query: { after }, signal })
}

/** [멈추기]. 에이전트는 다음 도구를 부르기 전에 멈춘다. 도는 중이 아니면 409. */
export function stopHelperRun(runId: number): Promise<HelperRunRead> {
  return request('POST', `${BASE}/helper/runs/${runId}/stop`)
}

// ---------- 모델 목록 ----------

/** 이 PC의 모델 목록(학습한 모델 · 내장 모델 · 토크나이저)과 합계. */
export function getCatalog(signal?: AbortSignal): Promise<ModelCatalogRead> {
  return request('GET', `${BASE}/models`, { signal })
}

/** 데이터셋 하나의 버전 줄(새것부터). 데이터셋이 없으면 404. */
export function getTrainedLine(datasetId: number, signal?: AbortSignal): Promise<TrainedLineRead> {
  return request('GET', `${BASE}/models/trained/${datasetId}`, { signal })
}

/** 지난번에 정한 남길 체크포인트 수(아직 정하지 않은 데이터셋이 쓴다). */
export function getModelSettings(signal?: AbortSignal): Promise<ModelSettingsRead> {
  return request('GET', `${BASE}/models/settings`, { signal })
}

/** 남길 체크포인트 수를 count(없으면 지금 정한 수)로 두면 남는 버전 · 지우는 버전. 없으면 404, 범위 밖이면 422 */
export function getKeepPlan(datasetId: number, count?: number, signal?: AbortSignal): Promise<KeepPlanRead> {
  const query = count === undefined ? '' : `?count=${count}`
  return request('GET', `${BASE}/models/trained/${datasetId}/keep${query}`, { signal })
}

/** 남길 체크포인트 수를 바꾸고 수 밖의 체크포인트를 지운다(학습 중이면 끝날 때). 없으면 404, 범위 밖이면 422 */
export function updateKeepFiles(datasetId: number, keepFiles: number): Promise<KeepResultRead> {
  return request('PUT', `${BASE}/models/trained/${datasetId}/keep`, { body: { keep_files: keepFiles } })
}

/** 정리할 수 있는 것(까닭별 묶음)과 지우지 않는 것. */
export function getCleanup(signal?: AbortSignal): Promise<CleanupPlanRead> {
  return request('GET', `${BASE}/models/cleanup`, { signal })
}

/** 고른 것의 파일을 지운다(기록은 남는다). 그사이 정리할 것이 아니게 된 것은 건너뛴다. */
export function runCleanup(keys: string[]): Promise<CleanupResultRead> {
  return request('POST', `${BASE}/models/cleanup`, { body: { keys } })
}

/** 모델(데이터셋의 모든 버전)의 파일을 지운다(가장 좋은 버전도, 기록 · 점수 · 그래프는 남음). 학습 중 · 로드된 버전이 있으면 409. */
export function deleteModelFiles(datasetId: number): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/trained/${datasetId}/files`)
}

/** 모델(데이터셋의 모든 버전)을 기록까지 지운다. 학습 중 · 로드된 버전 · 다른 데이터셋의 자식 버전이 있으면 409. */
export function deleteModel(datasetId: number): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/trained/${datasetId}`)
}

/** 버전의 모델 파일만 지운다(기록 · 점수 · 그래프는 남음). 학습 중이거나 로드된 버전이면 409. */
export function deleteVersionFiles(datasetId: number, number: number): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/trained/${datasetId}/${number}/files`)
}

/** 버전 기록까지 지운다(점수 · 예측 · 파일). 그래프 화면만 쓴다. 학습 중 · 로드된 버전 · 자식 버전이 있으면 409. */
export function deleteVersion(datasetId: number, number: number): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/trained/${datasetId}/${number}`)
}

/** 버전 그래프: 베이스 모델 · 버전(부모 · 데이터셋 · 점수) · 학습 중인 데이터셋. */
export function getGraph(signal?: AbortSignal): Promise<GraphRead> {
  return request('GET', `${BASE}/models/graph`, { signal })
}

/** 이 PC의 장치(버전을 로드할 곳): GPU 다음에 CPU. */
export function getDevices(signal?: AbortSignal): Promise<DeviceRead[]> {
  return request('GET', `${BASE}/models/devices`, { signal })
}

/** 로드한 버전과 지금 단계(띄우는 중 · 불러오는 중 · 로드됨 · 실패 · 멈춤). */
export function getLoaded(signal?: AbortSignal): Promise<LoadedListRead> {
  return request('GET', `${BASE}/models/loaded`, { signal })
}

/** 버전을 로드한다(관리 프로세스가 몇 초 안에 띄움). 파일 · 라벨이 없거나 없는 장치면 422, 다른 장치 · 너무 많음 · 학습 중 GPU면 409. */
export function loadVersion(datasetId: number, number: number, device: string): Promise<LoadedRead> {
  return request('POST', `${BASE}/models/trained/${datasetId}/${number}/load`, { body: { device } })
}

/** 버전을 언로드한다. */
export function unloadVersion(datasetId: number, number: number): Promise<{ unloaded: boolean }> {
  return request('DELETE', `${BASE}/models/trained/${datasetId}/${number}/load`)
}

/** 로드한 버전으로 예측한다. 로드되어 있지 않거나 준비 전이면 409. */
export function predictVersion(datasetId: number, number: number, texts: string[]): Promise<PredictRead> {
  return request('POST', `${BASE}/models/trained/${datasetId}/${number}/predict`, { body: { texts } })
}

/** 내장 모델 모두와 지금 상태(설정 › 시스템 모델의 줄). */
export function listEmbeddedModels(signal?: AbortSignal): Promise<EmbeddedRowRead[]> {
  return request('GET', `${BASE}/models/builtin`, { signal })
}

/** 받기 작업을 넣는다(모델 패키지 · 파일). 이미 받았거나 받는 중이면 409. */
export function downloadEmbeddedModel(key: string): Promise<{ key: string; job_id: number }> {
  return request('POST', `${BASE}/models/builtin/${key}/download`)
}

/** 받기를 멈춘다. 받는 중이 아니면 409. */
export function stopEmbeddedDownload(key: string): Promise<void> {
  return request('DELETE', `${BASE}/models/builtin/${key}/download`)
}

/** 모델을 장치에 로드한다(관리 프로세스가 몇 초 안에 띄움). 같은 역할의 다른 모델은 언로드된다. */
export function loadEmbeddedModel(key: string, device: string): Promise<void> {
  return request('POST', `${BASE}/models/builtin/${key}/load`, { body: { device } })
}

/** 모델을 언로드한다. */
export function unloadEmbeddedModel(key: string): Promise<void> {
  return request('DELETE', `${BASE}/models/builtin/${key}/load`)
}

/** 받아 둔 시스템 모델 파일을 지운다. 로드되어 있으면 409. */
export function deleteBuiltin(key: string): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/builtin/${encodeURIComponent(key)}`)
}

/** 받은 학습 베이스 모델 파일을 지운다. 학습이 도는 중이면 409. 이름의 '/'는 주소에 그대로 둔다. */
export function deleteBaseModel(name: string): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/base/${name.split('/').map(encodeURIComponent).join('/')}`)
}

/** 받은 토크나이저를 지운다. */
export function deleteTokenizer(name: string): Promise<ModelRemovedRead> {
  return request('DELETE', `${BASE}/models/tokenizers/${encodeURIComponent(name)}`)
}
