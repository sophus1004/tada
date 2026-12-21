<!--
  모델 모드 · 버전 페이지 (#/classification/<id>/models/<번호>): 학습한 버전 하나(= 학습 한 번의 마지막 모델 · 체크포인트 하나)의 모든 것.
  버전 탭의 순위 표에서 줄을 누르면 온다. [← 버전 n]은 순위 표로(그 줄을 고른 채).
    머리     베이스 모델 #버전 · 가장 좋은 · 학습한 때 · 시간 · 장치 · 메모리 · [써 보기] [그래프]
             지표 넷(평가셋 매크로: 모듈이 정한 리더보드 지표) · 순위 k/N(같은 데이터) · 1위와 견줌([#1위와 견주기]) · 학습 − 평가
             버전 로드 한 줄(LoadBar)
    라벨별   라벨 · Precision · Recall · F1(0.9 아래 호박) · 문장 · 틀림   |   혼동 표(평가셋 정답 × 예측, 대각선 밖은 호박)
    평가 결과 맞음 · 틀림 모두(ResultsCard: 평가셋 | 교차 검증 · 칸)
    학습     설정(학습 에이전트의 값 · 직접 정한 칸) · 에폭 · 메모리 확인 · 데이터 · 뒤에 고침 · 손실 곡선 · 헷갈린 쌍(교차 검증)
    파일     체크포인트 하나 · 남길 수 k [바꾸기](KeepFilesDialog) · 지우기(버전 #n 파일 · 모든 버전 [파일만] [기록까지], 확인 창, 학습 중 · 로드됨은 잠김)
  버전의 리더보드 값(지표 · 시간 · 메모리 · 지문)은 모델 그래프(useBoard), 곡선 · 라벨별 · 설정은 학습 상태(useTraining),
  혼동 표는 버전 자세히(GET …/training/models/{n})에서 읽는다. 기록까지 지우면 순위 표로 돌아간다.
-->
<script setup lang="ts">
import {
  ArrowLeft,
  ArrowRight,
  ChartLine,
  FileBox,
  FileX,
  FlaskConical,
  GitCompareArrows,
  GitFork,
  Grid3x3,
  Lock,
  Repeat2,
  Settings2,
  SlidersHorizontal,
  Tags,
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
import LoadBar from '@/system/models/LoadBar.vue'
import KeepFilesDialog from '@/system/models/KeepFilesDialog.vue'
import { loadedItems } from '@/system/models/loaded'
import ModelDeleteDialog from '@/system/models/ModelDeleteDialog.vue'
import { pushToast } from '@/system/toasts'
import { Button } from '@/system/ui/button'
import { Skeleton } from '@/system/ui/skeleton'

import { getTrainedModel } from '@/modules/classification/api'
import LossCurve from '@/modules/classification/training/LossCurve.vue'
import ResultsCard from '@/modules/classification/training/ResultsCard.vue'
import { useBoard } from '@/modules/classification/training/useBoard'
import { useTraining } from '@/modules/classification/training/useTraining'
import { clock, scoreText, settingText } from '@/modules/classification/training/words'
import type { DatasetRead, TrainedModelDetailRead, TrainingSettingKey } from '@/modules/classification/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 라벨별 F1이 이보다 낮으면 호박(약한 라벨)
const WEAK_F1 = 0.9
// 학습 − 평가 정확도가 이만큼(%p) 넘으면 넘침 의심
const OVERFIT_GAP = 10
// 지문은 앞 몇 자만 보인다(깃 커밋처럼)
const DATA_KEY_SHOWN = 7
// 혼동 표 칸의 보라 진하기(가장 많은 칸 기준 몫, %) · 글자를 희게 바꾸는 진하기
const CELL_MIN_SHARE = 14
const CELL_MAX_SHARE = 72
const CELL_DARK_SHARE = 45
// 지우기 단추: 빨강 글자의 테두리 단추
const DELETE_BUTTON_CLASS = 'text-danger-ink hover:text-danger-ink'

const route = useRoute()
const router = useRouter()
const { state, refresh } = useTraining(() => props.dataset.id)
const { versions, byId, groups, busy } = useBoard(() => props.dataset.id)

const number = computed(() => Number(route.params.number))
const version = computed(() => versions.value.find((item) => item.number === number.value) ?? null)
const model = computed(() => (state.value?.models ?? []).find((item) => item.number === number.value) ?? null)
const metrics = computed(() => model.value?.metrics ?? {})
const listRoute = computed(() => ({
  name: 'classification-models',
  params: { datasetId: props.dataset.id },
  query: { model: String(number.value) },
}))

// 버전 자세히(혼동 표)
const detail = ref<TrainedModelDetailRead | null>(null)
let controller: AbortController | null = null
watch(
  [() => props.dataset.id, number, () => model.value?.status],
  async () => {
    controller?.abort()
    detail.value = null
    if (model.value?.status !== 'done') return
    const current = new AbortController()
    controller = current
    try {
      detail.value = await getTrainedModel(props.dataset.id, number.value, current.signal)
    } catch (failure) {
      if (!isAbortError(failure)) detail.value = null
    }
  },
  { immediate: true },
)

// ---------- 머리 ----------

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
        name: 'classification-models',
        params: { datasetId: props.dataset.id },
        query: { compare: `${top.value.number},${version.value.number}` },
      }
    : null,
)
const gap = computed(() => (metrics.value.train_minus_eval === undefined ? null : metrics.value.train_minus_eval * 100))
const tryRoute = computed(() => ({
  name: 'classification-models-try',
  params: { datasetId: props.dataset.id },
  query: { model: String(number.value) },
}))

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

// ---------- 라벨별 · 혼동 ----------

const labelNames = computed(() => (metrics.value.per_label ?? []).map((row) => row.name))
const cellCount = computed(() => {
  const counts = new Map<string, number>()
  for (const cell of detail.value?.confusion ?? []) counts.set(`${cell.label}\u0000${cell.predicted}`, cell.count)
  return counts
})
const largestCell = computed(() => Math.max(1, ...(detail.value?.confusion ?? []).map((cell) => cell.count)))

function countOf(label: string, predicted: string): number {
  return cellCount.value.get(`${label}\u0000${predicted}`) ?? 0
}

/** 혼동 표 칸의 색: 대각선은 보라(많을수록 진하게), 밖은 호박. */
function cellStyle(label: string, predicted: string): Record<string, string> {
  const count = countOf(label, predicted)
  if (!count) return {}
  if (label !== predicted) return { background: 'color-mix(in oklab, var(--warning) 45%, var(--card))' }
  const share = Math.round(CELL_MIN_SHARE + (count / largestCell.value) * (CELL_MAX_SHARE - CELL_MIN_SHARE))
  return {
    background: `color-mix(in oklab, var(--primary) ${share}%, var(--card))`,
    color: share > CELL_DARK_SHARE ? 'var(--primary-foreground)' : 'inherit',
  }
}

// ---------- 학습 ----------

const bestEpoch = computed(() => metrics.value.best_epochs?.[0] ?? null)

// 설정 찾기의 결과 (버전의 settings.search): 후보마다 첫 폴드 · 더 잰 폴드의 교차 검증 F1과 고른 학습률
interface SearchResult {
  lr: Record<string, { first: number; final?: number }>
  picked: number
}
const settings = computed(() => version.value?.settings ?? {})
const search = computed(() => (settings.value.search as SearchResult | undefined) ?? null)
const lrText = computed(() => {
  const value = settings.value.lr
  const rate = typeof value === 'number' ? settingText('lr', value) : '—'
  if (!search.value) return rate
  const scores = Object.entries(search.value.lr)
    .map(([candidate, score]) => `${candidate} ${(score.final ?? score.first).toFixed(3)}`)
    .join(' · ')
  return `${rate} · 찾음(${scores})`
})
const memoryText = computed(() => {
  const memory = settings.value.memory as
    | { batch: number; tokens: number; peak_bytes: number; halved: number }
    | undefined
  if (!memory) return '—'
  const peak = memory.peak_bytes ? `최대 ${(memory.peak_bytes / 1024 ** 3).toFixed(1)}GB` : 'CPU'
  const halved = memory.halved ? ` · 배치 ${memory.halved}번 줄임` : ''
  return `가장 긴 ${memory.batch}문장 · ${memory.tokens}토큰 · ${peak}${halved}`
})
const manualKeys = computed(() => new Set((settings.value.manual as string[] | undefined) ?? []))
const settingRows = computed(() => {
  const values = settings.value
  const text = (key: TrainingSettingKey) =>
    typeof values[key] === 'number' ? settingText(key, values[key] as number) : '—'
  const isManual = (...keys: TrainingSettingKey[]) => keys.some((key) => manualKeys.value.has(key))
  return [
    { name: '학습하는 층', value: `전체 ${values.unfreeze ?? '—'}층 + 분류 머리`, manual: false },
    { name: '학습률', value: lrText.value, manual: isManual('lr') },
    {
      name: '에폭',
      value: `최대 ${text('epochs')} · 마지막 ${metrics.value.final_epochs ?? '—'}`,
      manual: isManual('epochs'),
    },
    { name: '배치 · 길이', value: `${text('batch')} · ${values.max_len ?? '—'}토큰`, manual: isManual('batch') },
    { name: '메모리 확인', value: memoryText.value, manual: false },
    {
      name: '나누기',
      value: `${text('folds')} · 평가셋 ${values.eval_share ?? '—'}% · 시드 ${values.seed ?? '—'}`,
      manual: isManual('folds'),
    },
  ]
})

// ---------- 지우기 ----------

// 버전 하나의 파일 · 모든 버전의 체크포인트 · 모든 버전의 기록
type DeleteKind = 'files' | 'model-files' | 'model'
const deleting = ref<DeleteKind>('files')
const deleteOpen = ref(false)
// 남길 체크포인트 수 바꾸기 창
const keepOpen = ref(false)
const datasetBytes = computed(() => versions.value.reduce((sum, item) => sum + item.size_bytes, 0))
const isLoadedHere = computed(() => loadedItems.value.some((item) => item.dataset_id === props.dataset.id))

// 버전 하나의 파일 지우기를 막는 까닭. 없으면 null
const versionLock = computed(() => {
  if (busy.value) return '학습 중 · 잠김'
  if (loadedItems.value.some((item) => item.model_id === version.value?.id)) return '로드됨 · 잠김'
  return null
})
// 모델째 지우기를 막는 까닭. 없으면 null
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
        { name: '지움', value: `체크포인트 · ${fileSize(current.size_bytes)}` },
        { name: '그대로', value: `#${current.number} 기록 · 점수 · 예측 · 그래프` },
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
        { name: '그대로', value: '기록 · 점수 · 예측 · 그래프' },
      ],
      ack: best?.has_files ? `가장 좋은 버전 #${best.number} 체크포인트도` : null,
    }
  }
  return {
    title: '모델 기록까지 지우기',
    rows: [
      { name: '지움', value: `${name} · 버전 ${fmt(count)} · 점수 · 예측 · 그래프` },
      { name: '체크포인트', value: fileSize(datasetBytes.value) },
      { name: '그대로', value: '데이터셋 · 데이터' },
    ],
    ack: `버전 ${fmt(count)} 모두`,
  }
})

function askDelete(kind: DeleteKind): void {
  deleting.value = kind
  deleteOpen.value = true
}

// 확인 창의 [지우기]: 지우고 알린다. 기록까지 지웠으면 순위 표로 돌아간다. 실패하면 창이 까닭을 보인다.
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
  if (kind === 'model') void router.push({ name: 'classification-models', params: { datasetId: props.dataset.id } })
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
      <!-- 머리: 이름 · 지표 넷 · 순위 · 할 일 -->
      <section class="card p-5" aria-label="버전" data-model-head>
        <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
          <b class="text-title font-semibold">{{ shortBase(version.base_model) }} #{{ version.number }}</b>
          <span
            v-if="version.is_best"
            class="inline-flex h-[18px] items-center rounded-[5px] bg-muted px-1.5 text-[11px] font-semibold text-muted-foreground"
            >가장 좋은</span
          >
          <span class="text-meta text-muted-foreground tabular-nums">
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
        <div v-if="version.board.length" class="mt-4 grid grid-cols-4 gap-3" data-model-metrics>
          <span v-for="item in version.board" :key="item.name" class="grid gap-0.5">
            <span class="text-meta text-muted-foreground">{{ item.name }}</span>
            <b class="text-[26px] leading-tight font-semibold tabular-nums">{{ scoreText(item.value) }}</b>
          </span>
        </div>
        <p v-else class="mt-4 text-ui text-muted-foreground">{{ model?.error ?? '아직 평가하지 않음' }}</p>
        <div class="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-meta text-muted-foreground tabular-nums">
          <span>평가셋 {{ fmt(version.eval_count) }} · 매크로</span>
          <template v-if="rank">
            <span class="text-border-strong">·</span
            ><span
              >순위 <b class="font-semibold text-foreground">{{ rank }}/{{ ranked.length }}</b></span
            >
          </template>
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
          <template v-if="gap !== null">
            <span class="text-border-strong">·</span>
            <span :class="{ 'font-semibold text-warning-ink': gap > OVERFIT_GAP }"
              >학습 − 평가 {{ gap.toFixed(1) }}%p · {{ gap > OVERFIT_GAP ? '넘침 의심' : '과적합 아님' }}</span
            >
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

      <!-- 라벨별 · 혼동 -->
      <div v-if="model?.status === 'done'" class="grid items-start gap-3 @min-[52rem]:grid-cols-2">
        <section class="card overflow-hidden" aria-label="라벨별" data-model-labels>
          <div class="flex min-h-11 items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <Tags class="size-4 text-muted-foreground" />라벨별
            </h2>
            <span class="text-meta text-muted-foreground">평가셋 {{ fmt(version.eval_count) }}</span>
          </div>
          <table class="w-full border-separate border-spacing-0 text-ui">
            <thead>
              <tr class="text-meta font-semibold text-muted-foreground">
                <th class="h-[34px] border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] pl-[18px] text-left">
                  라벨
                </th>
                <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-right">
                  Precision
                </th>
                <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-right">Recall</th>
                <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-right">F1</th>
                <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 text-right">문장</th>
                <th class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 pr-4 text-right">
                  틀림
                </th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="row in metrics.per_label ?? []"
                :key="row.label_id"
                class="[&>td]:border-b [&>td]:last:border-b-0"
              >
                <td class="h-9 pl-[18px] font-medium">{{ row.name }}</td>
                <td class="px-3 text-right tabular-nums">{{ row.precision.toFixed(2) }}</td>
                <td class="px-3 text-right tabular-nums">{{ row.recall.toFixed(2) }}</td>
                <td
                  class="px-3 text-right font-semibold tabular-nums"
                  :class="row.support && row.f1 < WEAK_F1 ? 'text-warning-ink' : ''"
                >
                  {{ row.support ? row.f1.toFixed(2) : '—' }}
                </td>
                <td class="px-3 text-right tabular-nums text-muted-foreground">{{ fmt(row.support) }}</td>
                <td class="px-3 pr-4 text-right tabular-nums" :class="row.wrong ? '' : 'text-subtle-foreground'">
                  {{ fmt(row.wrong) }}
                </td>
              </tr>
            </tbody>
          </table>
        </section>

        <section class="card overflow-hidden" aria-label="혼동" data-model-confusion>
          <div class="flex min-h-11 items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <Grid3x3 class="size-4 text-muted-foreground" />혼동
            </h2>
            <span class="text-meta text-muted-foreground">정답 ↓ · 예측 →</span>
          </div>
          <div v-if="detail" class="overflow-x-auto p-4">
            <div
              class="grid items-center gap-1"
              :style="{ gridTemplateColumns: `72px repeat(${labelNames.length}, minmax(28px, 1fr))` }"
            >
              <span />
              <span
                v-for="name in labelNames"
                :key="`h-${name}`"
                class="truncate text-center text-[11px] text-muted-foreground"
                :title="name"
                >{{ name }}</span
              >
              <template v-for="label in labelNames" :key="`r-${label}`">
                <span class="truncate pr-1 text-right text-[11px] text-muted-foreground" :title="label">{{
                  label
                }}</span>
                <span
                  v-for="predicted in labelNames"
                  :key="`${label}-${predicted}`"
                  class="grid h-7 place-items-center rounded-[4px] text-[11px] tabular-nums"
                  :style="cellStyle(label, predicted)"
                  :title="`${label} → ${predicted} · ${countOf(label, predicted)}`"
                >
                  {{ countOf(label, predicted) || '' }}
                </span>
              </template>
            </div>
          </div>
          <Skeleton v-else class="m-4 h-40" />
        </section>
      </div>

      <!-- 평가 결과: 맞음 · 틀림 모두 -->
      <ResultsCard
        v-if="model?.status === 'done'"
        :dataset-id="dataset.id"
        :model="model"
        :is-best="model.number === state?.best"
      />

      <!-- 학습 · 체크포인트 -->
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
              문장 {{ fmt(version.train_count)
              }}<span class="font-normal text-muted-foreground">{{
                version.data_key ? ` · 지문 ${version.data_key.slice(0, DATA_KEY_SHOWN)}` : ''
              }}</span>
            </dd>
            <template v-if="model?.fixes.relabel">
              <dt class="text-muted-foreground">뒤에 고침</dt>
              <dd class="m-0 font-semibold">
                라벨 {{ model.fixes.relabel
                }}<template v-if="model.fixes.reverted"> · 되돌림 {{ model.fixes.reverted }}</template>
              </dd>
            </template>
          </dl>
          <template v-if="model?.status === 'done'">
            <div class="flex min-h-10 items-center gap-2 border-t px-[18px] pt-2">
              <h3 class="inline-flex items-center gap-2 text-ui font-semibold">
                <ChartLine class="size-3.5 text-muted-foreground" />손실 곡선
              </h3>
              <span class="text-meta text-muted-foreground">첫 폴드 · 에폭</span>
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
                :valid="metrics.curve.valid ?? []"
                :best-epoch="bestEpoch"
              />
              <p v-else class="py-6 text-center text-ui text-muted-foreground">—</p>
            </div>
            <div class="flex min-h-10 items-center gap-2 border-t px-[18px]">
              <h3 class="inline-flex items-center gap-2 text-ui font-semibold">
                <Repeat2 class="size-3.5 text-muted-foreground" />헷갈린 쌍
              </h3>
              <span class="text-meta text-muted-foreground">정답 → 예측 · 교차 검증</span>
            </div>
            <div
              v-for="pair in metrics.confusions ?? []"
              :key="`${pair.label}-${pair.predicted}`"
              class="flex items-center gap-2 px-[18px] py-1.5 text-ui"
            >
              <span class="min-w-0 truncate font-medium">{{ pair.label }}</span
              ><ArrowRight class="size-3 shrink-0 text-subtle-foreground" />
              <span class="min-w-0 truncate font-medium">{{ pair.predicted }}</span>
              <b class="ml-auto font-semibold tabular-nums">{{ pair.count }}</b
              ><span class="text-meta text-muted-foreground">건</span>
            </div>
            <p v-if="!metrics.confusions?.length" class="px-[18px] pb-3 text-ui text-muted-foreground">없음</p>
          </template>
        </section>

        <section class="card overflow-hidden" aria-label="체크포인트" data-model-files>
          <div class="flex min-h-11 items-center gap-2 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="inline-flex items-center gap-2 text-body font-semibold">
              <FileBox class="size-4 text-muted-foreground" />체크포인트
            </h2>
            <span class="text-meta text-muted-foreground">버전마다 마지막 모델 하나</span>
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
                <b class="font-semibold">{{ version.has_files ? '체크포인트 1' : '체크포인트 지움' }}</b>
                <span class="text-meta text-muted-foreground">{{
                  version.has_files ? '마지막 학습 · fp16' : '기록 · 점수 · 그래프는 남음'
                }}</span>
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
</template>
