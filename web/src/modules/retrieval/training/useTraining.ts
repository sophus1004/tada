// 검색 학습 · 모델 모드의 상태(GET /retrieval/datasets/{id}/training)를 데이터셋마다 한 벌만 읽어, 머리 줄의 모드 바꾸기 ·
// 학습 · 모델 모드 탭 · 데이터 모드 머리가 같은 값을 쓴다. 학습이 도는 동안은 2초마다, 아니면 15초마다 다시 읽는다.
// 쓰는 화면이 모두 사라지면 읽기를 멈춘다. 시작 · 끝내기 뒤에는 refresh로 바로 다시 읽는다.
// 학습 에이전트 창의 [시작]으로 시작해도(helperStarted) 바로 다시 읽는다.
import { computed, onBeforeUnmount, ref, watch, type Ref } from 'vue'

import { helperStarted } from '@/system/helper/helperSignals'
import { errorMessage, isAbortError } from '@/system/http'
import { splitChanges } from '@/system/splits/words'

import { getTraining } from '@/modules/retrieval/api'
import type { TrainedModelRead, TrainingStateRead } from '@/modules/retrieval/types'

// 다시 읽는 간격(밀리초): 도는 동안 · 쉬는 동안
const RUNNING_POLL_MS = 2_000
const IDLE_POLL_MS = 15_000

interface Entry {
  state: Ref<TrainingStateRead | null>
  error: Ref<string | null>
  users: number
  splitRevision: number
  timer: ReturnType<typeof setTimeout> | null
  controller: AbortController | null
}

const entries = new Map<number, Entry>()

function entryOf(datasetId: number): Entry {
  let entry = entries.get(datasetId)
  if (!entry) {
    entry = {
      state: ref(null),
      error: ref(null),
      users: 0,
      splitRevision: splitChanges(datasetId),
      timer: null,
      controller: null,
    }
    entries.set(datasetId, entry)
  }
  return entry
}

function isRunning(state: TrainingStateRead | null): boolean {
  return state?.run?.status === 'running'
}

async function load(datasetId: number): Promise<void> {
  const entry = entryOf(datasetId)
  if (entry.timer) clearTimeout(entry.timer)
  entry.timer = null
  entry.controller?.abort()
  const controller = new AbortController()
  entry.controller = controller
  try {
    const next = await getTraining(datasetId, controller.signal)
    if (controller.signal.aborted) return
    entry.state.value = next
    entry.error.value = null
  } catch (error) {
    if (isAbortError(error)) return
    entry.error.value = errorMessage(error)
  }
  if (entry.users > 0) {
    const wait = isRunning(entry.state.value) ? RUNNING_POLL_MS : IDLE_POLL_MS
    entry.timer = setTimeout(() => void load(datasetId), wait)
  }
}

function release(datasetId: number): void {
  const entry = entries.get(datasetId)
  if (!entry) return
  entry.users -= 1
  if (entry.users <= 0) {
    if (entry.timer) clearTimeout(entry.timer)
    entry.controller?.abort()
    entry.timer = null
    entry.users = 0
  }
}

/** 데이터셋의 학습 상태. datasetId가 바뀌면 그 데이터셋 것으로 옮겨 간다. */
export function useTraining(datasetId: () => number) {
  const current = ref<number | null>(null)

  function attach(id: number, revision: number): void {
    const entry = entryOf(id)
    const joining = current.value !== id
    if (joining) {
      if (current.value !== null) release(current.value)
      current.value = id
      entry.users += 1
    }
    // 분할을 바꾼 직후 이전 계획으로 시작하지 않도록, 같은 데이터셋의 모든 화면에서 한 번만 갱신한다.
    const changed = entry.splitRevision !== revision
    if (changed) {
      entry.splitRevision = revision
      entry.state.value = null
      entry.error.value = null
    }
    if (changed || (joining && entry.users === 1)) void load(id)
  }

  watch([datasetId, () => splitChanges(datasetId())], ([id, revision]) => attach(id, revision), { immediate: true })
  watch(helperStarted, () => {
    if (current.value !== null) void load(current.value)
  })
  onBeforeUnmount(() => {
    if (current.value !== null) release(current.value)
  })

  const state = computed(() => (current.value !== null ? entryOf(current.value).state.value : null))
  const error = computed(() => (current.value !== null ? entryOf(current.value).error.value : null))
  const running = computed(() => isRunning(state.value))
  const bestModel = computed<TrainedModelRead | null>(
    () => state.value?.models.find((model) => model.number === state.value?.best) ?? null,
  )
  const runModel = computed(() => latestTrainingModel(state.value))

  return {
    state,
    error,
    running,
    bestModel,
    runModel,
    refresh: () => (current.value !== null ? load(current.value) : Promise.resolve()),
  }
}

/** 서버는 모델을 만들기 직전 최신 실행에 train-버전번호 단계를 추가한다. 준비 중에는 이전 모델을 대신 쓰지 않는다. */
export function latestTrainingModel(state: TrainingStateRead | null): TrainedModelRead | null {
  if (!state?.run) return state?.models[0] ?? null
  const step = state.run.steps.find((item) => /^train-\d+$/.test(item.key))
  if (!step) return null
  return state.models.find((model) => step.key === `train-${model.number}`) ?? null
}

/** 지금 학습이 걸린 분: '12분'. 도는 학습이 없으면 null */
export function trainingClock(state: TrainingStateRead | null, now: number): string | null {
  const started = state?.progress?.started_at ?? state?.run?.created_at
  if (!isRunning(state) || !started) return null
  const minutes = Math.max(0, Math.floor((now - new Date(started).getTime()) / 60_000))
  return `${minutes}분`
}
