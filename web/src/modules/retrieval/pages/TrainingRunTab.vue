<!--
  검색 학습 모드 · 진행 탭 (#/retrieval/<id>/training):
    처음(버전이 없고 도는 학습도 없음) · [새 학습]  학습 준비 카드 (학습할 모델 · 베이스 모델 · 데이터 · 장치 · 설정 → 시작)
    그 밖                                          학습 상태(한 번 학습 · 가장 좋은 nDCG@10 · 베이스 · [멈추기] · [새 학습])
                                                  → 왼쪽 버전 목록 · 오른쪽 고른 버전 한 장(지표 셋 · 정답 순위 칸 · [버전 페이지])
  직접 고른 버전은 주소의 ?model=, 기본은 최근 실행의 버전. 상태는 useTraining이 2초(도는 중) · 15초마다 읽는다.
  학습을 시작하면 학습 에이전트 창을 열어 단계마다 하는 일을 바로 보게 한다. [분할]은 데이터의 분할 창을 연다.
-->
<script setup lang="ts">
import { TriangleAlert } from '@lucide/vue'
import { useIntervalFn } from '@vueuse/core'
import { computed, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { stopHelperRun } from '@/system/api'
import { notifyHelperStarted, setHelperOpen } from '@/system/helper/helperSignals'
import { errorMessage } from '@/system/http'
import { Button } from '@/system/ui/button'
import { Skeleton } from '@/system/ui/skeleton'

import { startTraining } from '@/modules/retrieval/api'
import ModelList from '@/modules/retrieval/training/ModelList.vue'
import RunCard from '@/modules/retrieval/training/RunCard.vue'
import StartCard from '@/modules/retrieval/training/StartCard.vue'
import { useTraining } from '@/modules/retrieval/training/useTraining'
import VersionSummary from '@/modules/retrieval/training/VersionSummary.vue'
import type { DatasetRead, TrainingCreate } from '@/modules/retrieval/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 걸린 분을 다시 그리는 간격(밀리초)
const CLOCK_MS = 1_000

const route = useRoute()
const router = useRouter()
const { state, error, running, runModel, refresh } = useTraining(() => props.dataset.id)

const now = ref(Date.now())
useIntervalFn(() => (now.value = Date.now()), CLOCK_MS)

const showStart = ref(route.query.prepare === '1')
const busy = ref(false)
const actionError = ref<string | null>(null)

const models = computed(() => state.value?.models ?? [])
const isFirst = computed(() => !models.value.length && (!state.value?.run || state.value.run.status === 'done'))
const selectedNumber = computed<number | null>(() => {
  const asked = Number(route.query.model)
  if (asked && models.value.some((model) => model.number === asked)) return asked
  return runModel.value?.number ?? null
})
const selected = computed(() => models.value.find((model) => model.number === selectedNumber.value) ?? null)
function select(number: number): void {
  void router.replace({ query: { ...route.query, model: String(number) } })
}
// 에이전트에서 시작한 실행도 따라간다. 이미 실행 중인 화면을 주소로 열었다면 직접 고른 버전을 유지한다.
watch(
  () => state.value && (state.value.run?.id ?? 0),
  (next, previous) => {
    if (!next || previous === null || next === previous) return
    showStart.value = false
    if (route.query.model !== undefined) void router.replace({ query: { ...route.query, model: undefined } })
  },
)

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
    // 학습 에이전트가 단계마다 하는 일을 바로 보게 창을 연다. 이미 열려 있으면 새 실행을 다시 읽게 알린다.
    setHelperOpen(true)
    notifyHelperStarted()
  }
}

function stop(): void {
  const run = state.value?.run
  if (run) void act(() => stopHelperRun(run.id))
}
</script>

<template>
  <div class="max-w-[1320px] space-y-3 px-6 py-6 xl:px-8" data-training-run>
    <section
      v-if="error && !state"
      class="card flex h-28 items-center justify-center gap-3 text-ui"
      aria-label="학습 오류"
    >
      <TriangleAlert class="size-4 text-danger" />
      <span class="text-danger-ink">{{ error }}</span>
      <Button variant="outline" size="sm" @click="refresh">다시 불러오기</Button>
    </section>

    <template v-else-if="!state">
      <Skeleton class="h-36 w-full rounded-xl" />
      <Skeleton class="h-72 w-full rounded-xl" />
    </template>

    <template v-else-if="isFirst || (showStart && !running)">
      <div class="flex flex-wrap items-center gap-2 text-ui">
        <span class="text-muted-foreground">학습할 질문이 더 필요한가요?</span>
        <RouterLink class="font-medium text-primary hover:underline" :to="{name:'retrieval-knowledge',params:{datasetId:dataset.id},query:{questions:1}}">핵심 사실로 학습 질문 만들기 →</RouterLink>
      </div>
      <StartCard
        :has-pairs="!!(dataset.query_count && dataset.positive_count && dataset.document_count)"
        :key="dataset.id"
        :dataset-id="dataset.id"
        :plan="state.plan"
        :busy="busy"
        :error="actionError"
        :cancellable="!isFirst"
        @start="start"
        @cancel="showStart = false"
        @split="router.push({ name: 'retrieval-splits', params: { datasetId: dataset.id } })"
      />
    </template>

    <template v-else>
      <RunCard :state="state" :model="runModel" :now="now" :busy="busy" @stop="stop" @restart="showStart = true" />
      <p v-if="error" class="text-ui text-danger-ink" role="alert">
        최근 정보를 가져오지 못했습니다. {{ error }}
        <Button variant="outline" size="sm" @click="refresh">다시 불러오기</Button>
      </p>
      <p v-if="actionError" class="text-ui text-danger-ink" data-training-error>{{ actionError }}</p>
      <div v-if="models.length" class="@container">
        <div class="grid items-start gap-3 @min-[56rem]:grid-cols-[290px_minmax(0,1fr)]">
          <ModelList :models="models" :selected="selectedNumber" @select="select" />
          <VersionSummary v-if="selected" :dataset-id="dataset.id" :model="selected" />
          <p v-else class="card p-5 text-ui text-muted-foreground">
            {{
              running
                ? '학습 준비를 마치면 이번 버전이 여기에 표시됩니다.'
                : '최근 실행에서 새 버전을 만들지 못했습니다.'
            }}
            이전 버전은 목록에서 확인할 수 있습니다.
          </p>
        </div>
      </div>
    </template>
  </div>
</template>
