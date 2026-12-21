// 학습 모드의 상태(GET /classification/datasets/{id}/training)를 데이터셋마다 한 벌만 읽어, 머리 줄의 모드 바꾸기 ·
// 학습 모드 탭 · 데이터 모드의 '학습' 줄이 같은 값을 쓴다. 학습이 도는 동안은 2초마다, 아니면 15초마다 다시 읽는다.
// 쓰는 화면이 모두 사라지면 읽기를 멈춘다. 시작 · 끝내기 뒤에는 refresh로 바로 다시 읽는다.
// 학습 에이전트 창의 [시작]으로 시작해도(helperStarted) 바로 다시 읽는다.
import { computed, onBeforeUnmount, ref, watch, type Ref } from 'vue'

import { helperStarted } from '@/system/helper/helperSignals'
import { errorMessage, isAbortError } from '@/system/http'

import { getTraining } from '@/modules/classification/api'
import type { TrainedModelRead, TrainingStateRead } from '@/modules/classification/types'

// 다시 읽는 간격(밀리초): 도는 동안 · 쉬는 동안
const RUNNING_POLL_MS = 2_000
const IDLE_POLL_MS = 15_000

interface Entry {
  state: Ref<TrainingStateRead | null>
  error: Ref<string | null>
  users: number
  timer: ReturnType<typeof setTimeout> | null
  controller: AbortController | null
}

const entries = new Map<number, Entry>()

function entryOf(datasetId: number): Entry {
  let entry = entries.get(datasetId)
  if (!entry) {
    entry = { state: ref(null), error: ref(null), users: 0, timer: null, controller: null }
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
    entry.state.value = await getTraining(datasetId, controller.signal)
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

  function attach(id: number): void {
    if (current.value === id) return
    if (current.value !== null) release(current.value)
    current.value = id
    const entry = entryOf(id)
    entry.users += 1
    if (entry.users === 1 || entry.state.value === null) void load(id)
  }

  watch(datasetId, attach, { immediate: true })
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

  return {
    state,
    error,
    running,
    bestModel,
    refresh: () => (current.value !== null ? load(current.value) : Promise.resolve()),
  }
}

/** 지금 학습이 걸린 시간 · 상한으로 짧은 글: '12분' 또는 '12 / 30분'. 도는 학습이 없으면 null */
export function trainingClock(state: TrainingStateRead | null, now: number, withLimit = false): string | null {
  const started = state?.progress?.started_at ?? state?.run?.created_at
  if (!isRunning(state) || !started) return null
  const minutes = Math.max(0, Math.floor((now - new Date(started).getTime()) / 60_000))
  const limit = state?.progress?.params.minutes
  return withLimit && limit ? `${minutes} / ${limit}분` : `${minutes}분`
}
