<!--
  검색 모델 모드 · 버전 페이지 (#/retrieval/<id>/models/<번호>): 학습한 검색 버전 하나(= 학습 한 번의 마지막 모델 · 체크포인트 하나)의 모든 것.
  분류 버전 페이지와 같은 차례다. 버전 탭의 순위 표에서 줄을 누르면 온다. [← 버전 n]은 순위 표로(그 줄을 고른 채).
    머리     베이스 모델 #버전 · 가장 좋은 · 학습한 때 · 시간 · 장치 · 메모리 · [써 보기] [그래프]
             지표 셋(nDCG@10 · Recall@10 · MRR@10, 평가 질의 평균) · 각각 '베이스 x · ±차'(같은 데이터 · 학습 없이) ·
             순위 k/N(같은 데이터) · 1위와 견줌([견주기]) · 설정 한 줄 · 버전 로드 한 줄(LoadBar)
    정답 순위 1위 · 2~3위 · 4~10위 · 11~100위 · 100위 밖: 이 버전 · 베이스   |   묶음별 [질의 길이 | 문서 무리]: 질의 · nDCG@10 · Recall@10 · 놓침
    평가 결과 평가 질의마다 정답 순위 · 베이스 · 위 1 문서(ResultsCard), 줄을 누르면 오른쪽 패널(ResultPanel: 위 10)
    학습     설정(학습 에이전트의 값 · 직접 정한 칸) · 에폭 · 메모리 확인 · 데이터 · 손실 곡선 · 검증 nDCG@10
    파일     체크포인트 · 문서 벡터 · 남길 수 k [바꾸기](KeepFilesDialog) · 지우기(버전 #n 파일 · 모든 버전 [체크포인트만] [기록까지])
  리더보드 값(지표 · 시간 · 메모리 · 지문)은 모델 그래프(useBoard), 정답 순위 · 곡선 · 설정 · 베이스는 학습 상태(useTraining)에서 읽는다.
  두 칸 · 학습/파일 나란히는 놓인 칸이 52rem 넘을 때(@container). 기록까지 지우면 순위 표로 돌아간다.
-->
<script setup lang="ts">
import ModelDecision from '@/modules/retrieval/training/ModelDecision.vue'
import {
  ArrowLeft,
  ChartLine,
  FileBox,
  FileX,
  FlaskConical,
  GitCompareArrows,
  GitFork,
  Grid3x3,
  Layers,
  ListOrdered,
  Lock,
  Settings2,
  SlidersHorizontal,
  Trash2,
} from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'

import { deleteModel, deleteModelFiles, deleteVersionFiles } from '@/system/api'
import { splitRolesText } from '@/system/splits/words'
import { dateTimeText, fileSize, fmt } from '@/system/format'
import { isAbortError } from '@/system/http'
import { shortBase, topOf } from '@/system/models/board'
import { versionKey } from '@/system/models/graph'
import KeepFilesDialog from '@/system/models/KeepFilesDialog.vue'
import LoadBar from '@/system/models/LoadBar.vue'
import { loadedItems } from '@/system/models/loaded'
import ModelDeleteDialog from '@/system/models/ModelDeleteDialog.vue'
import { pushToast } from '@/system/toasts'
import { Button } from '@/system/ui/button'
import { Segmented } from '@/system/ui/segmented'
import { Skeleton } from '@/system/ui/skeleton'

import { listModelGroups } from '@/modules/retrieval/api'
import LossCurve from '@/modules/retrieval/training/LossCurve.vue'
import ResultPanel from '@/modules/retrieval/training/ResultPanel.vue'
import ResultsCard from '@/modules/retrieval/training/ResultsCard.vue'
import ScoreCurve from '@/modules/retrieval/training/ScoreCurve.vue'
import { useBoard } from '@/modules/retrieval/training/useBoard'
import { useTraining } from '@/modules/retrieval/training/useTraining'
import {
  clock,
  deltaText,
  GROUP_BY_OPTIONS,
  groupName,
  RANK_BUCKETS,
  scoreText,
  settingText,
} from '@/modules/retrieval/training/words'
import type { DatasetRead, ResultGroupBy, ResultGroupRead, TrainingSettingKey } from '@/modules/retrieval/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 지문은 앞 몇 자만 보인다(깃 커밋처럼)
const DATA_KEY_SHOWN = 7
// 지우기 단추: 빨강 글자의 테두리 단추
const DELETE_BUTTON_CLASS = 'text-danger-ink hover:text-danger-ink'
// 표 머리 칸의 바탕
const HEAD_CELL = 'h-[34px] border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))]'

const route = useRoute()
const router = useRouter()
const { state, refresh } = useTraining(() => props.dataset.id)
const { versions, byId, groups, busy } = useBoard(() => props.dataset.id)

const number = computed(() => Number(route.params.number))
const version = computed(() => versions.value.find((item) => item.number === number.value) ?? null)
const model = computed(() => (state.value?.models ?? []).find((item) => item.number === number.value) ?? null)
const metrics = computed(() => model.value?.metrics ?? {})
const base = computed(() => metrics.value.base ?? null)
const listRoute = computed(() => ({
  name: 'retrieval-models',
  params: { datasetId: props.dataset.id },
  query: { model: String(number.value) },
}))
const tryRoute = computed(() => ({
  name: 'retrieval-models-try',
  params: { datasetId: props.dataset.id },
  query: { model: String(number.value) },
}))

// ---------- 머리 ----------

const headMetrics = computed(() => [
  { name: 'nDCG@10', value: metrics.value.ndcg_at_10, base: base.value?.ndcg_at_10 },
  { name: 'Recall@10', value: metrics.value.recall_at_10, base: base.value?.recall_at_10 },
  { name: 'MRR@10', value: metrics.value.mrr_at_10, base: base.value?.mrr_at_10 },
])
// 같은 데이터(지문) 묶음 · 그 안의 순위(다 학습한 버전, 주 지표 높은 순) · 1위
const group = computed(
  () => groups.value.find((item) => item.versions.some((other) => other.id === version.value?.id)) ?? null,
)
const ranked = computed(() =>
  (group.value?.versions ?? [])
    .filter((item) => item.status === 'done' && item.score !== null)
    .sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.number - b.number),
)
const rank = computed(() => ranked.value.findIndex((item) => item.id === version.value?.id) + 1)
const top = computed(() => (group.value ? topOf(group.value, byId.value) : null))
const isTop = computed(() => top.value !== null && top.value.id === version.value?.id)
const compareRoute = computed(() =>
  top.value && version.value
    ? {
        name: 'retrieval-models',
        params: { datasetId: props.dataset.id },
        query: { compare: `${top.value.number},${version.value.number}` },
      }
    : null,
)
// 모델 그래프에서 이 버전: 나무는 부모를 따라 올라간 맨 위 버전의 베이스 모델
const graphLink = computed(() => {
  let current = version.value
  if (!current) return '/models/graph'
  const seen = new Set([current.id])
  while (current.parent_id !== null && !seen.has(current.parent_id)) {
    const parent = byId.value.get(current.parent_id)
    if (!parent) break
    seen.add(parent.id)
    current = parent
  }
  return { path: '/models/graph', query: { tree: current.base_model, pick: versionKey(version.value!.id) } }
})

// ---------- 설정 ----------

const settings = computed(() => (model.value?.settings ?? {}) as Record<string, unknown>)
const manualKeys = computed(() => new Set((settings.value.manual as string[] | undefined) ?? []))

function numberOf(key: string): number | null {
  const value = settings.value[key]
  return typeof value === 'number' ? value : null
}

const settingsLine = computed(() => {
  const lr = numberOf('lr')
  return [
    settings.value.method === 'fact_lora_v1' ? '다중 정답 LoRA' : null,
    lr !== null ? `학습률 ${settingText('lr', lr)}` : null,
    numberOf('epochs') !== null
      ? `에폭 ${numberOf('epochs')}${bestEpoch.value ? `(가장 좋은 ${bestEpoch.value})` : ''}`
      : null,
    numberOf('batch') !== null ? `배치 ${numberOf('batch')}` : null,
    numberOf('negatives') !== null ? `오답 ${numberOf('negatives')}` : null,
    `질의 ${numberOf('query_max_len') ?? '—'} · 문서 ${numberOf('doc_max_len') ?? '—'}토큰`,
  ]
    .filter(Boolean)
    .join(' · ')
})
const memoryText = computed(() => {
  const memory = settings.value.memory as
    | { batch: number; doc_max_len: number; peak_bytes: number; halved: number }
    | undefined
  if (!memory) return '—'
  const peak = memory.peak_bytes ? `최대 ${(memory.peak_bytes / 1024 ** 3).toFixed(1)}GB` : 'CPU'
  const halved = memory.halved ? ` · 배치 ${memory.halved}번 줄임` : ''
  return `가장 긴 ${memory.batch}질의 · 문서 ${memory.doc_max_len}토큰 · ${peak}${halved}`
})
const settingRows = computed(() => {
  const text = (key: TrainingSettingKey) => (numberOf(key) !== null ? settingText(key, numberOf(key) as number) : '—')
  const isManual = (key: string) => manualKeys.value.has(key)
  return [
    {
      name: '학습',
      value: `${settings.value.method === 'fact_lora_v1' ? '다중 정답 LoRA' : '전체 층'} · 대조 학습 · 온도 ${numberOf('temperature') ?? '—'} · 풀링 ${metrics.value.pooling ?? '—'}`,
      manual: false,
    },
    { name: '학습률', value: text('lr'), manual: isManual('lr') },
    { name: '에폭', value: `${text('epochs')} · 가장 좋은 ${bestEpoch.value ?? '—'}`, manual: isManual('epochs') },
    {
      name: '배치 · 오답',
      value: `배치 ${text('batch')} · 오답 ${text('negatives')}`,
      manual: isManual('batch') || isManual('negatives'),
    },
    {
      name: '최대 길이',
      value: `질의 ${numberOf('query_max_len') ?? '—'} · 문서 ${numberOf('doc_max_len') ?? '—'}토큰`,
      manual: false,
    },
    { name: '메모리 확인', value: memoryText.value, manual: false },
  ]
})
const bestEpoch = computed(() => metrics.value.best_epochs?.[0] ?? null)
const lossValid = computed(() =>
  (metrics.value.curve?.valid ?? []).filter((value): value is number => typeof value === 'number'),
)

// ---------- 정답 순위 · 묶음별 ----------

const buckets = computed(() => metrics.value.rank_buckets ?? null)
const missCount = computed(() => (buckets.value ? (buckets.value['11-100'] ?? 0) + (buckets.value['100+'] ?? 0) : null))
const groupBy = ref<ResultGroupBy>('length')
const groupRows = ref<ResultGroupRead[] | null>(null)
let groupController: AbortController | null = null
watch(
  [() => props.dataset.id, number, groupBy, () => model.value?.status],
  async () => {
    groupController?.abort()
    groupRows.value = null
    if (model.value?.status !== 'done') return
    const current = new AbortController()
    groupController = current
    try {
      groupRows.value = await listModelGroups(props.dataset.id, number.value, groupBy.value, current.signal)
    } catch (failure) {
      if (!isAbortError(failure)) groupRows.value = []
    }
  },
  { immediate: true },
)

// ---------- 평가 결과 패널 ----------

const pickedQuery = ref<number | null>(null)
watch(number, () => (pickedQuery.value = null))

function pickQuery(queryId: number): void {
  pickedQuery.value = pickedQuery.value === queryId ? null : queryId
}

// ---------- 파일 · 지우기 ----------

type DeleteKind = 'files' | 'model-files' | 'model'
const deleting = ref<DeleteKind>('files')
const deleteOpen = ref(false)
const keepOpen = ref(false)
const datasetBytes = computed(() => versions.value.reduce((sum, item) => sum + item.size_bytes, 0))
const isLoadedHere = computed(() => loadedItems.value.some((item) => item.dataset_id === props.dataset.id))
const versionLock = computed(() => {
  if (busy.value) return '학습 중 · 잠김'
  if (loadedItems.value.some((item) => item.model_id === version.value?.id)) return '로드됨 · 잠김'
  return null
})
const modelLock = computed(() => {
  if (busy.value) return '학습 중 · 잠김'
  if (isLoadedHere.value) return '로드됨 · 잠김 · 언로드하면 풀림'
  return null
})
const deleteDialog = computed(() => {
  const name = props.dataset.name
  const count = versions.value.length
  const current = version.value
  if (deleting.value === 'files' && current) {
    return {
      title: `#${current.number} 체크포인트 지우기`,
      rows: [
        { name: '지움', value: `체크포인트 · 문서 벡터 · ${fileSize(current.size_bytes)}` },
        { name: '그대로', value: `#${current.number} 기록 · 점수 · 평가 결과 · 그래프` },
      ],
      ack: current.is_best ? `가장 좋은 버전 · ${scoreText(current.score)}` : null,
    }
  }
  const best = versions.value.find((item) => item.is_best)
  if (deleting.value === 'model-files') {
    return {
      title: '모든 체크포인트 지우기',
      rows: [
        { name: '지움', value: `${name} · 버전 ${fmt(count)} · ${fileSize(datasetBytes.value)}` },
        { name: '그대로', value: '기록 · 점수 · 평가 결과 · 그래프' },
      ],
      ack: best?.has_files ? `가장 좋은 버전 #${best.number} 체크포인트도` : null,
    }
  }
  return {
    title: '모델 기록까지 지우기',
    rows: [
      { name: '지움', value: `${name} · 버전 ${fmt(count)} · 점수 · 평가 결과 · 그래프` },
      { name: '체크포인트', value: fileSize(datasetBytes.value) },
      { name: '그대로', value: '데이터셋 · 데이터 · 베이스 점수' },
    ],
    ack: `버전 ${fmt(count)} 모두`,
  }
})

function askDelete(kind: DeleteKind): void {
  deleting.value = kind
  deleteOpen.value = true
}

async function removeChosen(): Promise<void> {
  const kind = deleting.value
  const count = versions.value.length
  let freed = 0
  if (kind === 'files') freed = (await deleteVersionFiles(props.dataset.id, number.value)).freed_bytes
  else if (kind === 'model-files') freed = (await deleteModelFiles(props.dataset.id)).freed_bytes
  else freed = (await deleteModel(props.dataset.id)).freed_bytes
  const what =
    kind === 'files'
      ? `#${number.value} · 체크포인트`
      : kind === 'model-files'
        ? '모든 체크포인트'
        : `버전 ${fmt(count)} 기록`
  pushToast({ tone: 'done', title: `비움 ${fileSize(freed)}`, detail: `${props.dataset.name} · ${what}`, actions: [] })
  if (kind === 'model') void router.push({ name: 'retrieval-models', params: { datasetId: props.dataset.id } })
  else void refresh()
}
</script>

<template>
  <div class="@container max-w-[1320px] space-y-3 px-6 py-6 xl:px-8" data-model-page>
    <RouterLink
      :to="listRoute"
      class="inline-flex items-center gap-1 text-meta font-semibold text-accent-foreground hover:underline"
      data-action="back-to-versions"
    >
      <ArrowLeft class="size-3.5" />버전 {{ fmt(versions.length) }}
    </RouterLink>

    <Skeleton v-if="!state || !version" class="h-64 w-full rounded-xl" />
    <template v-else>
      <!-- 머리: 이름 · 지표 셋(베이스 대비) · 순위 · 할 일 -->
      <section class="card p-5" aria-label="버전" data-model-head>
        <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
          <b class="text-title font-semibold">{{ shortBase(version.base_model) }} #{{ version.number }}</b>
          <span
            v-if="version.is_best"
            class="inline-flex h-[18px] items-center rounded-[5px] bg-muted px-1.5 text-[11px] font-semibold text-muted-foreground"
            >가장 좋은</span
          >
          <span class="text-meta tabular-nums text-muted-foreground">
            {{ dateTimeText(version.finished_at ?? version.created_at) }} · {{ clock(version.seconds) }} ·
            {{ version.device }}<template v-if="version.peak_bytes"> · {{ fileSize(version.peak_bytes) }}</template>
          </span>
          <span class="ml-auto flex flex-wrap items-center gap-1.5">
            <Button variant="outline" size="sm" :disabled="!version.has_files" as-child>
              <RouterLink :to="tryRoute" data-action="version-try"><FlaskConical />써 보기</RouterLink>
            </Button>
            <Button variant="outline" size="sm" as-child>
              <RouterLink :to="graphLink" data-action="version-graph"><GitFork />그래프</RouterLink>
            </Button>
          </span>
        </div>
        <ModelDecision v-if="model?.status === 'done'" :comparison="metrics.comparison" />
        <div
          v-if="model?.status === 'done'"
          class="mt-4 grid grid-cols-2 gap-x-8 gap-y-3 @min-[40rem]:grid-cols-4"
          data-model-metrics
        >
          <span v-for="item in headMetrics" :key="item.name" class="grid gap-0.5">
            <span class="text-meta text-muted-foreground">{{ item.name }}</span>
            <b class="text-[26px] leading-tight font-semibold tabular-nums">{{ scoreText(item.value) }}</b>
            <span
              v-if="item.base !== undefined && item.base !== null"
              class="text-meta tabular-nums text-muted-foreground"
            >
              베이스 {{ scoreText(item.base) }} ·
              <b
                class="font-semibold"
                :class="
                  (item.value ?? 0) > item.base + 0.0005
                    ? 'text-success-ink'
                    : (item.value ?? 0) < item.base - 0.0005
                      ? 'text-warning-ink'
                      : ''
                "
                >{{ deltaText(item.value, item.base) }}</b
              >
            </span>
          </span>
          <span class="grid content-start gap-0.5">
            <span class="text-meta text-muted-foreground">순위</span>
            <b class="text-title font-semibold tabular-nums">{{ rank ? `${rank} / ${ranked.length}` : '—' }}</b>
            <span class="text-meta text-muted-foreground">같은 데이터<template v-if="isTop"> · 1위</template></span>
          </span>
        </div>
        <p v-else class="mt-4 text-ui text-muted-foreground">{{ model?.error ?? '아직 평가하지 않음' }}</p>
        <div class="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-meta text-muted-foreground tabular-nums">
          <span>{{ settingsLine }}</span>
          <span class="text-border-strong">·</span>
          <span>평가 질의 {{ fmt(version.eval_count) }} · 문서 {{ fmt(numberOf('documents') ?? 0) }}</span>
          <span v-if="metrics.synthetic_eval" class="font-semibold text-warning-ink"
            >· 합성 평가 {{ fmt(metrics.synthetic_eval) }}</span
          >
          <template v-if="top && !isTop">
            <span class="text-border-strong">·</span
            ><span>1위 #{{ top.number }}({{ shortBase(top.base_model) }}) {{ scoreText(top.score) }}</span>
            <RouterLink
              v-if="compareRoute"
              :to="compareRoute"
              class="inline-flex items-center gap-1 font-semibold text-accent-foreground hover:underline"
              data-action="version-compare-top"
            >
              <GitCompareArrows class="size-3" />견주기
            </RouterLink>
          </template>
        </div>
        <div class="mt-3 max-w-xl">
          <LoadBar
            :dataset-id="version.dataset_id"
            :number="version.number"
            :module="version.module"
            :has-files="version.has_files"
            :done="version.status === 'done'"
          />
        </div>
      </section>

      <!-- 정답 순위 · 묶음별 -->
      <div v-if="model?.status === 'done'" class="grid items-start gap-3 @min-[52rem]:grid-cols-2">
        <section class="card overflow-hidden" aria-label="정답 순위" data-model-ranks>
          <div class="flex min-h-11 items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <ListOrdered class="size-4 text-muted-foreground" />정답 순위
            </h2>
            <span class="text-meta text-muted-foreground">평가 질의 {{ fmt(version.eval_count) }} · 첫 정답</span>
          </div>
          <table class="w-full border-separate border-spacing-0 text-ui">
            <thead>
              <tr class="text-meta font-semibold text-muted-foreground">
                <th :class="HEAD_CELL" class="pl-[18px] text-left">정답 순위</th>
                <th :class="HEAD_CELL" class="px-3 text-right">이 버전</th>
                <th :class="HEAD_CELL" class="px-3 pr-4 text-right">베이스</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="bucket in RANK_BUCKETS" :key="bucket.key" class="[&>td]:border-b [&:last-child>td]:border-b-0">
                <td class="h-9 pl-[18px] font-medium">{{ bucket.name }}</td>
                <td
                  class="px-3 text-right font-semibold tabular-nums"
                  :class="
                    bucket.miss && (buckets?.[bucket.key] ?? 0) > 0
                      ? 'text-danger-ink'
                      : (buckets?.[bucket.key] ?? 0) === 0
                        ? 'font-normal text-subtle-foreground'
                        : ''
                  "
                >
                  {{ fmt(buckets?.[bucket.key] ?? 0) }}
                </td>
                <td class="px-3 pr-4 text-right tabular-nums text-muted-foreground">
                  {{ base?.rank_buckets ? fmt(base.rank_buckets[bucket.key] ?? 0) : '—' }}
                </td>
              </tr>
            </tbody>
          </table>
        </section>

        <section class="card overflow-hidden" aria-label="묶음별" data-model-groups>
          <div class="flex min-h-11 flex-wrap items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <Layers class="size-4 text-muted-foreground" />묶음별
            </h2>
            <span class="ml-auto"><Segmented v-model="groupBy" :options="GROUP_BY_OPTIONS" label="묶음" /></span>
          </div>
          <table v-if="groupRows && groupRows.length" class="w-full border-separate border-spacing-0 text-ui">
            <thead>
              <tr class="text-meta font-semibold text-muted-foreground">
                <th :class="HEAD_CELL" class="pl-[18px] text-left">묶음</th>
                <th :class="HEAD_CELL" class="px-3 text-right">질의</th>
                <th :class="HEAD_CELL" class="px-3 text-right">nDCG@10</th>
                <th :class="HEAD_CELL" class="px-3 text-right">Recall@10</th>
                <th :class="HEAD_CELL" class="px-3 pr-4 text-right">놓침</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in groupRows" :key="row.key" class="[&>td]:border-b [&:last-child>td]:border-b-0">
                <td class="h-9 pl-[18px] font-medium">{{ groupName(groupBy, row.key) }}</td>
                <td class="px-3 text-right tabular-nums text-muted-foreground">{{ fmt(row.queries) }}</td>
                <td class="px-3 text-right font-semibold tabular-nums">{{ scoreText(row.ndcg) }}</td>
                <td class="px-3 text-right tabular-nums">{{ scoreText(row.recall) }}</td>
                <td
                  class="px-3 pr-4 text-right tabular-nums"
                  :class="row.misses ? 'font-semibold text-danger-ink' : 'text-subtle-foreground'"
                >
                  {{ fmt(row.misses) }}
                </td>
              </tr>
            </tbody>
          </table>
          <p v-else-if="groupRows" class="px-[18px] py-6 text-center text-ui text-muted-foreground">없음</p>
          <Skeleton v-else class="m-4 h-28" />
        </section>
      </div>

      <!-- 평가 결과: 질의마다 정답 순위 · 위 1 문서 -->
      <ResultsCard
        v-if="model?.status === 'done'"
        :dataset-id="dataset.id"
        :number="number"
        :eval-count="version.eval_count"
        :first-count="buckets ? (buckets['1'] ?? 0) : null"
        :miss-count="missCount"
        :picked="pickedQuery"
        @pick="pickQuery"
      />

      <!-- 학습 · 파일 -->
      <div class="grid items-start gap-3 @min-[52rem]:grid-cols-2">
        <section class="card overflow-hidden" aria-label="학습" data-model-training>
          <div class="flex min-h-11 items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <SlidersHorizontal class="size-4 text-muted-foreground" />학습
            </h2>
            <span class="text-meta text-muted-foreground">{{
              manualKeys.size ? `직접 ${manualKeys.size}칸 · 나머지 학습 에이전트` : '학습 에이전트가 정함'
            }}</span>
          </div>
          <dl class="m-0 grid grid-cols-[96px_minmax(0,1fr)] gap-x-3 gap-y-1.5 px-[18px] py-3 text-ui">
            <template v-for="row in settingRows" :key="row.name">
              <dt class="text-muted-foreground">{{ row.name }}</dt>
              <dd
                class="m-0 flex flex-wrap items-center gap-1.5 font-semibold"
                :data-setting-manual="row.manual || undefined"
              >
                {{ row.value }}
                <span
                  v-if="row.manual"
                  class="inline-flex h-[18px] items-center rounded-[5px] bg-accent px-1.5 text-[11px] font-semibold text-accent-foreground"
                  >직접</span
                >
              </dd>
            </template>
            <template v-if="splitRolesText(settings.splits)">
              <dt class="text-muted-foreground">분할</dt>
              <dd class="m-0 font-semibold" data-version-splits>{{ splitRolesText(settings.splits) }}</dd>
            </template>
            <dt class="text-muted-foreground">데이터</dt>
            <dd class="m-0 font-semibold">
              학습 질의 {{ fmt(version.train_count - (numberOf('dev_queries') ?? 0))
              }}<template v-if="numberOf('dev_queries')"> · 검증 {{ fmt(numberOf('dev_queries') ?? 0) }}</template> ·
              평가 {{ fmt(version.eval_count)
              }}<span class="font-normal text-muted-foreground">{{
                version.data_key ? ` · 지문 ${version.data_key.slice(0, DATA_KEY_SHOWN)}` : ''
              }}</span>
            </dd>
          </dl>
          <template v-if="model?.status === 'done'">
            <div class="flex min-h-10 items-center gap-2 border-t px-[18px] pt-2">
              <h3 class="inline-flex items-center gap-2 text-ui font-semibold">
                <ChartLine class="size-3.5 text-muted-foreground" />손실 곡선
              </h3>
              <span class="text-meta text-muted-foreground">에폭</span>
              <span class="ml-auto flex items-center gap-2.5 text-meta text-muted-foreground">
                <span class="inline-flex items-center gap-1.5"
                  ><span class="w-3 border-t-2 border-(--chart-bar)" />학습</span
                >
                <span class="inline-flex items-center gap-1.5"><span class="w-3 border-t-2 border-primary" />검증</span>
              </span>
            </div>
            <div class="px-3 pb-2">
              <LossCurve
                v-if="metrics.curve?.train?.length"
                :train="metrics.curve.train ?? []"
                :valid="lossValid"
                :best-epoch="bestEpoch"
              />
              <p v-else class="py-6 text-center text-ui text-muted-foreground">—</p>
            </div>
            <div class="flex min-h-10 items-center gap-2 border-t px-[18px] pt-2">
              <h3 class="inline-flex items-center gap-2 text-ui font-semibold">
                <Grid3x3 class="size-3.5 text-muted-foreground" />검증 nDCG@10
              </h3>
              <span class="text-meta text-muted-foreground">베이스 · 에폭마다 · 점 = 고른 에폭</span>
            </div>
            <div class="px-3 pb-3">
              <ScoreCurve
                v-if="(metrics.ndcg_curve ?? []).some((value) => value !== null)"
                :values="metrics.ndcg_curve ?? []"
                :best-epoch="bestEpoch"
              />
              <p v-else class="py-6 text-center text-ui text-muted-foreground">검증 질의 없음 · 마지막 에폭</p>
            </div>
          </template>
        </section>

        <section class="card overflow-hidden" aria-label="파일" data-model-files>
          <div class="flex min-h-11 items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <FileBox class="size-4 text-muted-foreground" />파일
            </h2>
            <span class="ml-auto text-meta text-muted-foreground" data-keep-count>
              남길 수 <b class="font-semibold text-foreground">{{ state?.plan.keep_files ?? '—' }}</b>
            </span>
            <Button variant="outline" size="sm" data-action="keep-files" @click="keepOpen = true"
              ><Settings2 />바꾸기</Button
            >
          </div>
          <div class="grid gap-3 p-4">
            <div class="flex items-center gap-2.5 rounded-[10px] border px-3 py-2.5">
              <FileBox v-if="version.has_files" class="size-4 shrink-0 text-muted-foreground" />
              <FileX v-else class="size-4 shrink-0 text-subtle-foreground" />
              <span class="grid min-w-0 flex-1">
                <b class="font-semibold">{{ version.has_files ? '체크포인트 · 문서 벡터' : '체크포인트 지움' }}</b>
                <span class="text-meta text-muted-foreground">
                  {{
                    version.has_files
                      ? `모델 가중치 fp16 · 가장 좋은 에폭 · 문서 ${fmt(numberOf('documents') ?? 0)} 벡터 · 써 보기`
                      : '기록 · 점수 · 평가 결과 · 그래프는 남음'
                  }}
                </span>
              </span>
              <span class="text-meta tabular-nums text-muted-foreground">{{
                version.has_files ? fileSize(version.size_bytes) : '—'
              }}</span>
            </div>
            <div class="grid grid-cols-[4.5rem_minmax(0,1fr)] items-center gap-x-2 gap-y-2" data-version-delete>
              <span class="text-meta text-muted-foreground">버전 #{{ version.number }}</span>
              <div
                v-if="versionLock"
                class="flex items-center gap-1.5 text-meta text-muted-foreground"
                data-delete-lock
              >
                <Lock class="size-3.5 shrink-0" />{{ versionLock }}
              </div>
              <Button
                v-else
                variant="outline"
                size="sm"
                :class="DELETE_BUTTON_CLASS"
                :disabled="!version.has_files"
                data-action="version-delete-files"
                @click="askDelete('files')"
              >
                <FileX />{{ version.has_files ? `체크포인트 ${fileSize(version.size_bytes)}` : '체크포인트 지움' }}
              </Button>
              <span class="text-meta text-muted-foreground">모든 버전 {{ fmt(versions.length) }}</span>
              <div
                v-if="modelLock"
                class="flex items-center gap-1.5 text-meta text-muted-foreground"
                data-model-delete-lock
              >
                <Lock class="size-3.5 shrink-0" />{{ modelLock }}
              </div>
              <div v-else class="grid grid-cols-2 gap-1.5">
                <Button
                  variant="outline"
                  size="sm"
                  :class="DELETE_BUTTON_CLASS"
                  :disabled="datasetBytes === 0"
                  data-action="model-delete-all-files"
                  @click="askDelete('model-files')"
                >
                  <FileX />체크포인트만
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  :class="DELETE_BUTTON_CLASS"
                  data-action="model-delete-records"
                  @click="askDelete('model')"
                >
                  <Trash2 />기록까지
                </Button>
              </div>
            </div>
            <span class="text-meta text-muted-foreground"
              >체크포인트만: 기록 · 점수 · 그래프 남음 · 버전 하나의 기록은 그래프 화면에서</span
            >
          </div>
        </section>
      </div>
    </template>

    <ModelDeleteDialog
      v-model:open="deleteOpen"
      :title="deleteDialog.title"
      :rows="deleteDialog.rows"
      :ack="deleteDialog.ack"
      :remove="removeChosen"
    />
    <KeepFilesDialog v-model:open="keepOpen" :dataset-id="dataset.id" :dataset-name="dataset.name" @saved="refresh" />
  </div>

  <Teleport defer to="#dataset-side">
    <ResultPanel
      v-if="pickedQuery !== null"
      :key="`result-${number}-${pickedQuery}`"
      :dataset-id="dataset.id"
      :number="number"
      :query-id="pickedQuery"
      @close="pickedQuery = null"
    />
  </Teleport>
</template>
