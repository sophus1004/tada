<!--
  학습 모드 · 진행 탭 (#/classification/<id>/training):
    처음(버전이 없고 도는 학습도 없음) · [새 학습]  학습 준비 카드 (방식 · 장치 · 시간 · 계획 → 시작)
    그 밖                                          학습 상태(되풀이 학습 진행 · 가장 좋은 버전 · [지금 끝내기] · [멈추기])
                                                  → 왼쪽 모델 버전 목록 · 오른쪽 고른 버전(머리 · 틀린 것 세 칸)
  고른 버전은 주소의 ?model=(없으면 가장 좋은 버전 → 마지막 버전). 상태는 useTraining이 2초(도는 중) · 15초마다 읽는다.
  학습을 시작하면 학습 에이전트 창을 열어 회차마다 학습 에이전트 · 데이터 에이전트가 하는 일을 바로 보게 한다.
-->
<script setup lang="ts">
import { TriangleAlert } from '@lucide/vue'
import { useIntervalFn } from '@vueuse/core'
import { computed, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { stopHelperRun } from '@/system/api'
import { notifyHelperStarted, setHelperOpen } from '@/system/helper/helperSignals'
import { errorMessage, isAbortError } from '@/system/http'
import { Button } from '@/system/ui/button'
import { Skeleton } from '@/system/ui/skeleton'

import { finishTraining, getTrainedModel, startTraining } from '@/modules/classification/api'
import AutoCard from '@/modules/classification/training/AutoCard.vue'
import BlameCard from '@/modules/classification/training/BlameCard.vue'
import ModelHead from '@/modules/classification/training/ModelHead.vue'
import ModelList from '@/modules/classification/training/ModelList.vue'
import StartCard from '@/modules/classification/training/StartCard.vue'
import { useTraining } from '@/modules/classification/training/useTraining'
import type { DatasetRead, TrainedModelDetailRead, TrainingCreate } from '@/modules/classification/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 걸린 분을 다시 그리는 간격(밀리초)
const CLOCK_MS = 1_000

const route = useRoute()
const router = useRouter()
const { state, error, running, refresh } = useTraining(() => props.dataset.id)

const now = ref(Date.now())
useIntervalFn(() => (now.value = Date.now()), CLOCK_MS)

const showStart = ref(false)
const busy = ref(false)
const actionError = ref<string | null>(null)
const detail = ref<TrainedModelDetailRead | null>(null)
let controller: AbortController | null = null

const models = computed(() => state.value?.models ?? [])
const isFirst = computed(() => state.value !== null && !models.value.length && !running.value)
const selectedNumber = computed<number | null>(() => {
  const asked = Number(route.query.model)
  if (asked && models.value.some((model) => model.number === asked)) return asked
  return state.value?.best ?? models.value.find((model) => model.status === 'done')?.number ?? null
})
const selected = computed(() => models.value.find((model) => model.number === selectedNumber.value) ?? null)
const percent = computed(() => {
  const progress = state.value?.progress
  return progress?.total ? Math.min(99, Math.round(((progress.done ?? 0) * 100) / progress.total)) : null
})
// 고른 버전이 바뀌거나 끝났을 때만 자세히 다시 읽는다(2초마다 읽지 않게).
const detailKey = computed(() => (selected.value ? `${selected.value.number}:${selected.value.status}` : ''))

watch(detailKey, loadDetail, { immediate: true })

async function loadDetail(): Promise<void> {
  controller?.abort()
  const model = selected.value
  if (!model || model.status !== 'done') {
    detail.value = null
    return
  }
  const current = new AbortController()
  controller = current
  try {
    detail.value = await getTrainedModel(props.dataset.id, model.number, current.signal)
  } catch (failure) {
    if (!isAbortError(failure)) actionError.value = errorMessage(failure)
  }
}

function select(number: number): void {
  void router.replace({ query: { ...route.query, model: String(number) } })
}

async function act(action: () => Promise<unknown>): Promise<void> {
  busy.value = true
  actionError.value = null
  try {
    await action()
    await refresh()
  } catch (failure) {
    actionError.value = errorMessage(failure)
  } finally {
    busy.value = false
  }
}

async function start(data: TrainingCreate): Promise<void> {
  await act(() => startTraining(props.dataset.id, data))
  if (!actionError.value) {
    showStart.value = false
    // 학습 에이전트가 회차마다 하는 일을 바로 보게 창을 연다. 이미 열려 있으면 새 실행을 다시 읽게 알린다.
    setHelperOpen(true)
    notifyHelperStarted()
  }
}

function finish(): void {
  void act(() => finishTraining(props.dataset.id))
}

function stop(): void {
  const run = state.value?.run
  if (run) void act(() => stopHelperRun(run.id))
}
</script>

<template>
  <div class="max-w-[1320px] space-y-3 px-6 py-6 xl:px-8" data-training-run>
    <section v-if="error && !state" class="card flex h-28 items-center justify-center gap-3 text-ui" aria-label="학습 오류">
      <TriangleAlert class="size-4 text-danger" />
      <span class="text-danger-ink">{{ error }}</span>
      <Button variant="outline" size="sm" @click="refresh">다시 불러오기</Button>
    </section>

    <template v-else-if="!state">
      <Skeleton class="h-36 w-full rounded-xl" />
      <Skeleton class="h-72 w-full rounded-xl" />
    </template>

    <template v-else-if="isFirst || showStart">
      <StartCard
        :dataset-id="dataset.id"
        :plan="state.plan"
        :busy="busy"
        :error="actionError"
        :cancellable="!isFirst"
        @start="start"
        @cancel="showStart = false"
      />
    </template>

    <template v-else>
      <AutoCard :state="state" :now="now" :busy="busy" @finish="finish" @stop="stop" @restart="showStart = true" />
      <p v-if="actionError" class="text-ui text-danger-ink" data-training-error>{{ actionError }}</p>
      <div class="@container">
        <div class="grid items-start gap-3 @min-[56rem]:grid-cols-[290px_minmax(0,1fr)]">
          <ModelList :models="models" :selected="selectedNumber" :percent="percent" @select="select" />
          <div class="grid content-start gap-3">
            <ModelHead v-if="selected" :model="selected" :models="models" />
            <BlameCard v-if="detail" :dataset-id="dataset.id" :model="detail" :is-best="detail.number === state?.best" />
            <section v-if="selected && selected.status !== 'done'" class="card px-[18px] py-6 text-ui text-muted-foreground">
              #{{ selected.number }} {{ selected.status === 'running' ? `학습 중 · ${percent ?? 0}%` : selected.error || '끝나지 않음' }}
            </section>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>
