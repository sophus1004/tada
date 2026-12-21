<!--
  버전 하나의 평가 결과(버전 페이지): 그 버전이 예측한 문장을 맞음 · 틀림 모두 본다.
    머리   [평가셋 n | 교차 검증 n] · [전체 n | 맞음 n | 틀림 n] · (교차 검증 · 틀림이면) 칸 [데이터 탓 · 모델 탓 · 애매]
           · 가장 좋은 버전이면 [데이터에서 열기](데이터 모드의 '모델' 거르기, 문장을 고치는 곳)
    표     문장 · 정답 · 예측 · 확률 · (교차 검증이면) 판정 모델 · 맞음 또는 누가 고칠지. 틀린 것이 먼저, 확신이 큰 것부터 50씩.
  평가셋은 데이터 쪽 분할(학습 에이전트는 고치지 않음), 교차 검증은 평가셋 밖 문장을 그 문장을 보지 않은 폴드 모델이 예측한 것.
  고른 것은 주소에 둔다(?set=eval · cv, ?result=all · correct · wrong, ?bucket=). GET …/training/models/{n}/rows로 쪽마다 읽는다.
-->
<script setup lang="ts">
import { ArrowRight, ChevronLeft, ChevronRight, CircleCheck, Database, GraduationCap, ListChecks, X } from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'

import { fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { Button } from '@/system/ui/button'
import { Segmented, type SegmentedOption } from '@/system/ui/segmented'
import { Skeleton } from '@/system/ui/skeleton'

import { listModelRows } from '@/modules/classification/api'
import { BUCKETS } from '@/modules/classification/training/words'
import type { ModelBucket, ModelRowPageRead, RowResult, TrainedModelRead } from '@/modules/classification/types'

const props = defineProps<{
  datasetId: number
  model: TrainedModelRead
  // 가장 좋은 버전인지(데이터 탭의 '모델' 거르기가 이 버전의 칸을 쓴다)
  isBest: boolean
}>()

// 한 쪽에 보이는 문장 수
const PAGE_SIZE = 50

type SetChoice = 'eval' | 'cv'
type BucketChoice = ModelBucket | 'all'

const route = useRoute()
const router = useRouter()
const page = ref<ModelRowPageRead | null>(null)
const loadError = ref<string | null>(null)
const offset = ref(0)
let controller: AbortController | null = null

const setChoice = computed<SetChoice>(() => (route.query.set === 'cv' ? 'cv' : 'eval'))
const result = computed<RowResult>(() =>
  route.query.result === 'correct' || route.query.result === 'wrong' ? route.query.result : 'all',
)
const bucket = computed<BucketChoice>(() => {
  const asked = String(route.query.bucket ?? '')
  return (['data', 'model', 'unsure'] as string[]).includes(asked) ? (asked as ModelBucket) : 'all'
})
// 칸은 교차 검증의 틀린 문장에만 있다
const showsBuckets = computed(() => setChoice.value === 'cv' && result.value === 'wrong')
const counts = computed(() => props.model.metrics.counts ?? { data: 0, model: 0, unsure: 0 })
const cvCount = computed(() => props.model.train_count)

const setOptions = computed<SegmentedOption<SetChoice>[]>(() => [
  { value: 'eval', label: `평가셋 ${fmt(props.model.eval_count)}` },
  { value: 'cv', label: `교차 검증 ${fmt(cvCount.value)}` },
])
const resultOptions = computed<SegmentedOption<RowResult>[]>(() => {
  const correct = page.value?.correct_count
  const wrong = page.value?.wrong_count
  const known = correct !== undefined && wrong !== undefined
  return [
    { value: 'all', label: known ? `전체 ${fmt(correct + wrong)}` : '전체' },
    { value: 'correct', label: known ? `맞음 ${fmt(correct)}` : '맞음' },
    { value: 'wrong', label: known ? `틀림 ${fmt(wrong)}` : '틀림' },
  ]
})
const bucketOptions = computed<SegmentedOption<BucketChoice>[]>(() => [
  { value: 'all', label: '칸 전체' },
  ...BUCKETS.map((item) => ({ value: item.key as BucketChoice, label: `${item.name} ${fmt(counts.value[item.key])}` })),
])

const loadKey = computed(() =>
  [props.model.number, setChoice.value, result.value, showsBuckets.value ? bucket.value : 'all', offset.value].join(
    ':',
  ),
)
watch([() => props.model.number, setChoice, result, bucket], () => (offset.value = 0))
watch(loadKey, load, { immediate: true })

async function load(): Promise<void> {
  controller?.abort()
  const current = new AbortController()
  controller = current
  loadError.value = null
  try {
    page.value = await listModelRows(
      props.datasetId,
      props.model.number,
      {
        eval: setChoice.value === 'eval',
        result: result.value,
        bucket: showsBuckets.value && bucket.value !== 'all' ? bucket.value : null,
        limit: PAGE_SIZE,
        offset: offset.value,
      },
      current.signal,
    )
  } catch (failure) {
    if (!isAbortError(failure)) loadError.value = errorMessage(failure)
  }
}

function setQuery(key: string, value: string | undefined): void {
  void router.replace({ query: { ...route.query, [key]: value } })
}

const whoOf = (value: ModelBucket | null) => BUCKETS.find((item) => item.key === value)
const dataRoute = computed(() => ({
  name: 'classification-data',
  params: { datasetId: props.datasetId },
  query: { model: showsBuckets.value && bucket.value !== 'all' ? bucket.value : 'data' },
}))
</script>

<template>
  <section class="card overflow-hidden" aria-label="평가 결과" data-results>
    <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-2 pr-3.5 pl-[18px]">
      <h2 class="inline-flex items-center gap-2 text-body font-semibold">
        <ListChecks class="size-4 text-muted-foreground" />평가 결과
      </h2>
      <span class="text-meta text-muted-foreground">
        {{
          setChoice === 'eval'
            ? '데이터의 분할 · 학습 에이전트는 고치지 않음'
            : '평가셋 밖 · 그 문장을 보지 않은 폴드 모델'
        }}
      </span>
      <span class="ml-auto text-meta text-muted-foreground">틀린 것 먼저 · 확신 큰 순</span>
    </div>
    <div class="flex flex-wrap items-center gap-2 border-b px-[18px] py-2.5">
      <Segmented
        :model-value="setChoice"
        :options="setOptions"
        label="예측"
        @update:model-value="setQuery('set', $event === 'cv' ? 'cv' : undefined)"
      />
      <Segmented
        :model-value="result"
        :options="resultOptions"
        label="맞음"
        @update:model-value="setQuery('result', $event === 'all' ? undefined : $event)"
      />
      <Segmented
        v-if="showsBuckets"
        :model-value="bucket"
        :options="bucketOptions"
        label="칸"
        @update:model-value="setQuery('bucket', $event === 'all' ? undefined : $event)"
      />
      <Button v-if="setChoice === 'cv' && isBest" variant="outline" size="sm" class="ml-auto" as-child>
        <RouterLink :to="dataRoute" data-action="open-in-data">데이터에서 열기<ArrowRight /></RouterLink>
      </Button>
    </div>
    <p v-if="loadError" class="px-[18px] py-4 text-ui text-danger-ink">{{ loadError }}</p>
    <div v-else-if="page" class="overflow-x-auto">
      <table class="w-full min-w-[760px] table-fixed border-separate border-spacing-0 text-ui">
        <colgroup>
          <col />
          <col class="w-[110px]" />
          <col class="w-[110px]" />
          <col class="w-[64px]" />
          <col v-if="setChoice === 'cv'" class="w-[120px]" />
          <col class="w-[110px]" />
        </colgroup>
        <thead>
          <tr class="text-meta font-semibold text-muted-foreground">
            <th class="h-[34px] border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] pl-[18px] text-left">
              문장
            </th>
            <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-left">정답</th>
            <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-left">예측</th>
            <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-right">확률</th>
            <th
              v-if="setChoice === 'cv'"
              class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-left"
            >
              판정 모델
            </th>
            <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 pr-4 text-left">맞음</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in page.items" :key="row.record_id" class="[&>td]:border-b" :data-record="row.record_id">
            <td class="h-10 py-1.5 pl-[18px]">
              <span class="line-clamp-2">{{ row.text }}</span>
            </td>
            <td class="px-3">
              <span
                class="inline-flex h-6 max-w-full items-center rounded-md bg-card px-2 font-medium shadow-[inset_0_0_0_1px_var(--border-strong)]"
              >
                <span class="truncate">{{ row.label ?? '—' }}</span>
              </span>
            </td>
            <td class="px-3">
              <b class="font-semibold" :class="row.correct ? '' : 'text-warning-ink'">{{ row.predicted ?? '—' }}</b>
            </td>
            <td class="px-3 text-right tabular-nums">{{ row.predicted_prob.toFixed(2) }}</td>
            <td v-if="setChoice === 'cv'" class="px-3 text-muted-foreground">
              {{
                row.decision_model_label ? `${row.decision_model_label} ${row.decision_model_prob?.toFixed(2)}` : '—'
              }}
            </td>
            <td class="px-3 pr-4">
              <span class="inline-flex items-center gap-1.5">
                <CircleCheck v-if="row.correct" class="size-4 text-success" />
                <X v-else class="size-4 text-warning" />
                <span
                  v-if="!row.correct && whoOf(row.bucket)"
                  class="inline-flex h-[18px] items-center gap-[3px] rounded-[5px] bg-accent px-1.5 text-[11px] font-semibold whitespace-nowrap text-accent-foreground"
                >
                  <component :is="whoOf(row.bucket)?.who === '데이터' ? Database : GraduationCap" class="size-[11px]" />
                  {{ whoOf(row.bucket)?.name }}
                </span>
              </span>
            </td>
          </tr>
        </tbody>
      </table>
      <p v-if="!page.items.length" class="px-[18px] py-8 text-center text-ui text-muted-foreground">없음</p>
      <div class="flex h-11 items-center gap-2 border-t bg-muted/30 px-4 text-ui text-muted-foreground">
        <span
          >{{ fmt(page.total ? offset + 1 : 0) }}–{{ fmt(Math.min(offset + PAGE_SIZE, page.total)) }} /
          {{ fmt(page.total) }}</span
        >
        <span class="ml-auto flex gap-1">
          <Button
            variant="quiet"
            size="icon-sm"
            aria-label="이전 쪽"
            :disabled="offset === 0"
            @click="offset = Math.max(0, offset - PAGE_SIZE)"
            ><ChevronLeft
          /></Button>
          <Button
            variant="quiet"
            size="icon-sm"
            aria-label="다음 쪽"
            :disabled="offset + PAGE_SIZE >= page.total"
            @click="offset += PAGE_SIZE"
            ><ChevronRight
          /></Button>
        </span>
      </div>
    </div>
    <Skeleton v-else class="m-4 h-40" />
  </section>
</template>
