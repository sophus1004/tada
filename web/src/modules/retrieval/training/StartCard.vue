<!--
  검색 학습 준비 카드 (학습 모드 · 진행 탭의 처음 · [새 학습]): 사람은 장치를 고르고, 설정은 학습 에이전트에 맡기거나 직접 정한다.
    학습할 모델  [임베딩 | 리랭커]: 리랭커는 다음 단계(못 고름)
    데이터 고치기 [안 함 | 되풀이]: 되풀이 학습은 다음 단계(못 고름) · 한 번 학습
    베이스 모델  받은 모델 가운데 고름(이름만, 아래 줄에 모양 · 층 · 최대 길이 · 크기). 받은 모델이 없으면 '모델 없음'.
                 [모델 받기](BaseDownloadDialog, 기본 BAAI/bge-m3를 채워 바로 살핌) · 이어 학습은 아직 · [모델 화면].
                 받은 모델이 없거나 학습 패키지가 없으면 [모델 받기]가 주 버튼. 바꾸면 GET …/training/plan?base=로 다시 잰다.
    데이터      분할마다 이번 학습의 자리 [학습 | 검증 | 평가 | 안 씀](system/splits/TrainingSplits, 처음은 분할 이름으로 짐작) →
                학습 질의 · 검증 · 평가 질의 · 문서 · 오답 · 누수 · [분할](분할 탭). 합성 평가 · 뺀 AI 질의는 호박.
                자리를 바꾸면 GET …/training/plan?splits=로 다시 재고, 시작할 때 '분할 번호:자리'로 보낸다.
    장치        이 PC의 장치마다 맞음 · 필요 / 여유 메모리 · 모델 하나 어림. 학습 에이전트가 권한 장치를 먼저 고른다.
                장치 표가 34rem보다 좁으면 필요 / 여유 칸을 뺀다.
    설정        [자동 | 직접]. 자동은 학습 에이전트의 값 한 줄(질의 · 문서 길이는 가장 긴 글로 정해 칸이 없음),
                직접은 학습률(후보를 바로 고르거나 범위 안의 값을 적음) · 에폭 · 배치 · 오답 수(범위 안의 자연수, 밖이면 빨간 칸 · 시작 막음).
                직접 정한 값이 바뀌면 GET …/training/plan으로 다시 재 장치마다 메모리 · 시간 어림을 바꾼다. 자동 값과 다른 칸만 보낸다.
    체크포인트  끝날 때 체크포인트를 남길 버전 수(이 데이터셋에 정한 수로 채움)
    계획        베이스 모델 · 대조 학습 · 평가 질의 · 베이스 재기(처음 한 번) · 에폭 · 최대 길이 · 메모리 확인 · 문서 벡터 (읽기만)
  [학습 시작] → POST /retrieval/datasets/{id}/training. 시작할 수 없으면 까닭(blocked)을 보이고 버튼을 막는다.
-->
<script setup lang="ts">
import { Box, Download, GitBranchPlus, GraduationCap, OctagonAlert, Split, TriangleAlert } from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'

import { fileSize, fmt, rateText } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import TrainingConfirm from '@/system/models/TrainingConfirm.vue'
import BaseDownloadDialog from '@/system/models/BaseDownloadDialog.vue'
import TrainingSplits from '@/system/splits/TrainingSplits.vue'
import type { TrainingRole } from '@/system/types'
import { Button } from '@/system/ui/button'
import { Input } from '@/system/ui/input'
import { NativeSelect } from '@/system/ui/native-select'
import { Segmented, type SegmentedOption } from '@/system/ui/segmented'

import { getTrainingPlan } from '@/modules/retrieval/api'
import { FIT_WORDS, gigabytes, SETTING_FIELDS, settingsLine, settingText } from '@/modules/retrieval/training/words'
import type { TrainingCreate, TrainingPlanRead, TrainingSettingKey, TrainingSettings } from '@/modules/retrieval/types'

const props = defineProps<{
  datasetId: number
  hasPairs: boolean
  plan: TrainingPlanRead
  // 보내는 중인지 · 실패 까닭
  busy: boolean
  error: string | null
  // [취소]를 보일지 (버전이 이미 있어 새 학습을 열었을 때)
  cancellable?: boolean
}>()

const emit = defineEmits<{
  start: [data: TrainingCreate]
  cancel: []
  // [분할]: 분할 창을 연다
  split: []
}>()

// 학습할 모델 · 데이터 고치기: 지금은 임베딩 · 한 번 학습만 된다(리랭커 · 되풀이 학습은 다음 단계)
// 분할마다 고르는 자리 (검증 자리의 질의로 가장 좋은 에폭을 고른다)
const ROLES: SegmentedOption<TrainingRole>[] = [
  { value: 'train', label: '학습' },
  { value: 'dev', label: '검증' },
  { value: 'eval', label: '평가' },
  { value: 'none', label: '안 씀' },
]
const KINDS: SegmentedOption<string>[] = [
  { value: 'embedding', label: '임베딩' },
  { value: 'reranker', label: '리랭커', disabled: true, todo: 'retrieval-train-reranker' },
]
const FIXES: SegmentedOption<string>[] = [
  { value: 'once', label: '안 함' },
  { value: 'loop', label: '되풀이', disabled: true, todo: 'retrieval-train-loop' },
]

// 설정: 학습 에이전트에 맡김 · 직접 정함
type SettingsWay = 'auto' | 'manual'
const WAYS: SegmentedOption<SettingsWay>[] = [
  { value: 'auto', label: '자동' },
  { value: 'manual', label: '직접' },
]
// 직접 정한 값이 바뀐 뒤 계획을 다시 재기까지 기다리는 시간(밀리초)
const REPLAN_WAIT_MS = 300
// 자연수를 적는 칸 (학습률은 고르거나 적는다)
const NUMBER_KEYS: TrainingSettingKey[] = ['epochs', 'batch', 'negatives']
// 적은 학습률을 반올림하는 유효 숫자 수 (화면 글 rateText와 같다: 보이는 값으로 학습한다)
const RATE_DIGITS = 3
// 기본 베이스 모델 (받기 창에 채워 둠, 계획의 기본이 없을 때)
const DEFAULT_BASE = 'BAAI/bge-m3'

const kind = ref('embedding')
const fix = ref('once')
const base = ref<string>(firstBase(props.plan))
const downloadOpen = ref(false)
// 모델을 받았거나 재시도하면 이전 계획을 쓰지 않고 같은 조건이라도 다시 잰다.
const refreshPlan = ref(0)
const device = ref(firstDevice(props.plan.devices))
const way = ref<SettingsWay>('auto')
// 직접 정하는 값. 처음엔 학습 에이전트의 값으로 채운다.
const manual = ref<TrainingSettings>({ ...props.plan.auto })
const replanned = ref<TrainingPlanRead | null>(null)
const replanError = ref<string | null>(null)

// 자연수 칸 · 학습률 칸에 적힌 글. 범위 안일 때만 manual에 들어간다.
const drafts = ref<Partial<Record<TrainingSettingKey, string>>>(
  Object.fromEntries(NUMBER_KEYS.map((key) => [key, String(props.plan.auto[key])])),
)
const rateDraft = ref<string>('')

const autoValues = computed<TrainingSettings>(() => shownPlan.value.device_auto[device.value] ?? shownPlan.value.auto)
// 직접 정한 값 가운데 학습 에이전트의 값과 다른 칸
const changed = computed<Partial<Record<TrainingSettingKey, number>>>(() => {
  if (way.value !== 'manual') return {}
  const picked: Partial<Record<TrainingSettingKey, number>> = {}
  for (const { key } of SETTING_FIELDS) {
    if (manual.value[key] !== autoValues.value[key]) picked[key] = manual.value[key]
  }
  return picked
})
const changedCount = computed(() => Object.keys(changed.value).length)
// 이번 학습의 설정: 학습 에이전트의 값 위에 직접 정한 칸
const effective = computed<TrainingSettings>(() => ({ ...autoValues.value, ...changed.value }))

// 분할마다 자리(분할 번호 → 자리, 분할 없는 질의는 0). 처음은 받은 계획의 자리(분할 이름으로 짐작)
const roles = ref<Record<string, TrainingRole>>(rolesOf(props.plan))
// 받은 계획과 다른 자리를 고른 분할이 있는지 · 서버에 보낼 '분할 번호:자리'
const rolesChanged = computed(() => props.plan.splits.some((row) => roles.value[String(row.id ?? 0)] !== row.role))
const splitTexts = computed(() => Object.entries(roles.value).map(([key, role]) => `${key}:${role}`))
// 검증 자리를 고른 분할이 있는지 (없으면 학습 질의 묶음 10%를 검증으로 뗀다)
const hasDevSplit = computed(() => Object.values(roles.value).includes('dev'))

/** 계획의 분할 줄 → 자리 (분할 번호 → 자리, 분할 없는 질의는 0). */
function rolesOf(plan: TrainingPlanRead): Record<string, TrainingRole> {
  return Object.fromEntries(plan.splits.map((row) => [String(row.id ?? 0), row.role]))
}

// 카드를 연 뒤 생긴 분할(계획을 다시 받음)은 계획의 자리로 채운다(고른 자리는 그대로)
watch(
  () => props.plan.splits,
  (rows) => {
    roles.value = { ...rolesOf({ ...props.plan, splits: rows }), ...roles.value }
  },
)

const needsReplan = computed(
  () =>
    refreshPlan.value > 0 ||
    base.value !== props.plan.base_model ||
    device.value !== firstDevice(props.plan.devices) ||
    rolesChanged.value ||
    (way.value === 'manual' && changedCount.value > 0),
)
const shownPlan = computed(() => replanned.value ?? props.plan)
// 고를 수 있는 베이스 모델: 이 PC에 받은 것만
const readyBases = computed(() => shownPlan.value.bases.filter((item) => item.ready))
const chosenBase = computed(() => readyBases.value.find((item) => item.name === base.value) ?? null)
const defaultBaseName = computed(
  () => shownPlan.value.bases.find((item) => item.source === 'default')?.name ?? DEFAULT_BASE,
)
const needsDownload = computed(() => chosenBase.value === null || shownPlan.value.missing_packages.length > 0)

// 범위 밖이거나 읽을 수 없는 칸
const invalidKeys = computed<TrainingSettingKey[]>(() => {
  if (way.value !== 'manual') return []
  const keys = NUMBER_KEYS.filter((key) => parseNatural(key, drafts.value[key] ?? '') === null)
  return rateDraft.value.trim() && parseRate(rateDraft.value) === null ? ['lr', ...keys] : keys
})
const keepDraft = ref<string>(String(props.plan.keep_files))
const keepFiles = computed(() => naturalIn(keepDraft.value, props.plan.keep_files_range))
const keepInvalid = computed(() => keepFiles.value === null)

/** 글이 범위 안의 자연수면 그 수, 아니면 null. */
function naturalIn(text: string, [low, high]: [number, number]): number | null {
  if (!/^\d+$/.test(text.trim())) return null
  const value = Number(text.trim())
  return value >= low && value <= high ? value : null
}

function parseNatural(key: TrainingSettingKey, text: string): number | null {
  return naturalIn(text, props.plan.ranges[key])
}

/** 학습률 칸의 글(2.5e-5 · 0.000025)이 범위 안의 수면 유효 숫자 셋으로 반올림한 수, 아니면 null. */
function parseRate(text: string): number | null {
  const trimmed = text.trim()
  if (!trimmed) return null
  const value = Number(trimmed)
  const [low, high] = props.plan.ranges.lr
  if (!Number.isFinite(value) || value < low || value > high) return null
  return Number(value.toPrecision(RATE_DIGITS))
}

/** 범위 밖일 때 칸 옆의 글: 학습률 '1e-6~1e-3' · 나머지 '자연수 1~10' */
function rangeText(key: TrainingSettingKey): string {
  const [low, high] = props.plan.ranges[key]
  return key === 'lr' ? `${rateText(low)}~${rateText(high)}` : `자연수 ${low}~${high}`
}

function onRateDraft(text: string | number): void {
  rateDraft.value = String(text)
  if (!rateDraft.value.trim()) {
    manual.value.lr = autoValues.value.lr
    return
  }
  const value = parseRate(rateDraft.value)
  if (value !== null) manual.value.lr = value
}

function onDraft(key: TrainingSettingKey, text: string | number): void {
  drafts.value[key] = String(text)
  const value = parseNatural(key, String(text))
  if (value !== null) manual.value[key] = value
}

/** 학습률 후보: 화면이 보이는 값 + 학습 에이전트의 값, 작은 것부터. */
const rateOptions = computed<SegmentedOption<number>[]>(() => {
  const values = [...new Set([...(props.plan.choices.lr ?? []), autoValues.value.lr])].sort((a, b) => a - b)
  return values.map((value) => ({ value, label: settingText('lr', value) }))
})

const recalculating = ref(false)
const allowLeaks = ref(false)
async function replan(signal: AbortSignal): Promise<void> {
  const isOtherBase = base.value !== props.plan.base_model
  try {
    const plan = await getTrainingPlan(
      props.datasetId,
      changed.value,
      signal,
      isOtherBase ? base.value : null,
      rolesChanged.value ? splitTexts.value : null,
      device.value || null,
    )
    if (!signal.aborted) replanned.value = plan
  } catch (failure) {
    if (!signal.aborted && !isAbortError(failure)) replanError.value = errorMessage(failure)
  } finally {
    if (!signal.aborted) recalculating.value = false
  }
}

// 장치를 바꾸면 자동 배치와 베이스 시간도 바뀐다. 직전 응답은 새 계획을 덮어쓸 수 없다.
watch(
  [way, manual, base, roles, device, refreshPlan],
  (_now, _before, onCleanup) => {
    replanError.value = null
    recalculating.value = needsReplan.value
    if (!needsReplan.value) {
      replanned.value = null
      return
    }
    const current = new AbortController()
    const timer = window.setTimeout(() => void replan(current.signal), REPLAN_WAIT_MS)
    onCleanup(() => {
      window.clearTimeout(timer)
      current.abort()
    })
  },
  { deep: true, immediate: true },
)
watch(
  [roles, () => shownPlan.value.data_key, () => shownPlan.value.split_leaks],
  () => {
    allowLeaks.value = false
  },
  { deep: true },
)
function reduceBatch(): void {
  const batch = Math.max(props.plan.ranges.batch[0], Math.floor(effective.value.batch / 2))
  way.value = 'manual'
  onDraft('batch', batch)
}

function firstDevice(devices: TrainingPlanRead['devices']): string {
  return (devices.find((row) => row.recommended) ?? devices[0])?.key ?? ''
}

/** 처음 고를 베이스 모델: 계획의 것을 받았으면 그것, 아니면 받은 모델 가운데 처음 것(없으면 계획의 것 · 시작은 막힘). */
function firstBase(plan: TrainingPlanRead): string {
  const ready = plan.bases.filter((item) => item.ready)
  return ready.some((item) => item.name === plan.base_model) ? plan.base_model : (ready[0]?.name ?? plan.base_model)
}

function onDownloaded(name: string): void {
  refreshPlan.value++
  base.value = name
}

// 학습 에이전트의 값이 바뀌면(장치를 바꿈 · 다시 읽음) 아직 직접 바꾸지 않은 칸은 따라간다.
watch(autoValues, (auto, before) => {
  for (const { key } of SETTING_FIELDS) {
    if (manual.value[key] === before[key]) manual.value[key] = auto[key]
  }
})
// 칸 밖에서 값이 바뀌면(자동 값을 따라감) 적힌 글도 맞춘다. 고치는 중인 잘못된 글은 그대로 둔다.
watch(
  () => NUMBER_KEYS.map((key) => manual.value[key]),
  () => {
    for (const key of NUMBER_KEYS) {
      const typed = parseNatural(key, drafts.value[key] ?? '')
      if (typed !== null && typed !== manual.value[key]) drafts.value[key] = String(manual.value[key])
    }
  },
)
watch(
  () => manual.value.lr,
  (rate) => {
    if (rate === autoValues.value.lr) rateDraft.value = ''
    else if (parseRate(rateDraft.value) !== rate) rateDraft.value = rateText(rate)
  },
)

watch(
  () => shownPlan.value.devices,
  (devices) => {
    if (devices.some((row) => row.key === device.value && row.fit !== 'no')) return
    device.value = firstDevice(devices)
  },
  { immediate: true },
)

const chosen = computed(() => shownPlan.value.devices.find((row) => row.key === device.value) ?? null)
const canStart = computed(
  () =>
    !props.busy &&
    props.hasPairs &&
    !recalculating.value &&
    (!shownPlan.value.split_leaks || allowLeaks.value) &&
    !shownPlan.value.blocked &&
    !replanError.value &&
    invalidKeys.value.length === 0 &&
    !keepInvalid.value &&
    chosen.value !== null &&
    chosen.value.fit !== 'no',
)
const perModel = computed(() => Math.max(1, Math.ceil((chosen.value?.seconds ?? 0) / 60)))
// 베이스 재기: 이 데이터 · 베이스 모델의 점수가 없으면 학습 앞에 한 번(고른 장치 종류의 어림)
const baseMinutes = computed(() => {
  if (shownPlan.value.has_base_score) return 0
  const kindKey = device.value.split(':')[0] ?? 'cpu'
  return Math.max(1, Math.ceil((shownPlan.value.base_seconds[kindKey] ?? shownPlan.value.base_seconds.cpu ?? 0) / 60))
})

// 평가 자리를 고른 분할 이름들 (계획 줄)
const evalNames = computed(() =>
  props.plan.splits
    .filter((row) => roles.value[String(row.id ?? 0)] === 'eval')
    .map((row) => row.name)
    .join(' · '),
)

const factLora = ref(false)
const useLora = computed(() => !!shownPlan.value.fact_queries && factLora.value)
function start(): void {
  if (!canStart.value) return
  emit('start', {
    method: useLora.value ? 'fact_lora_v1' : 'standard',
    device: device.value,
    settings: changedCount.value ? changed.value : null,
    base: base.value,
    keep_files: keepFiles.value,
    splits: rolesChanged.value ? splitTexts.value : null,
  })
}
</script>

<template>
  <section aria-label="학습 준비" data-training-start>
    <div class="card training-plan min-w-0 overflow-hidden">
      <div class="space-y-1 border-b px-5 py-4">
        <h2 class="flex items-center gap-2 text-[18px] font-bold">
          <GraduationCap class="size-5 text-primary" />학습 계획
        </h2>
        <p class="text-ui text-muted-foreground">
          기반 모델과 데이터 분할을 확인하세요. 세부 설정은 자동으로 정하거나 직접 조정할 수 있습니다.
        </p>
      </div>
      <details class="border-b" data-training-options>
        <summary class="cursor-pointer px-5 py-3 text-ui font-semibold text-muted-foreground">
          학습 방식 · 임베딩 모델 한 번 학습
        </summary>
        <div
          class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3"
          data-training-kind
        >
          <span class="pt-1 text-ui font-semibold text-muted-foreground">학습할 모델</span>
          <span class="grid gap-1.5">
            <!-- 기능 미구현: 사용자와 함께 구현 (리랭커 학습) -->
            <span class="flex"><Segmented v-model="kind" :options="KINDS" label="학습할 모델" /></span>
            <span class="text-meta text-muted-foreground">질의 · 문서를 벡터로 · 리랭커는 다음 단계</span>
          </span>
        </div>

        <div class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3">
          <span class="pt-1 text-ui font-semibold text-muted-foreground">데이터 고치기</span>
          <span class="grid gap-1.5">
            <!-- 기능 미구현: 사용자와 함께 구현 (되풀이 학습) -->
            <span class="flex"><Segmented v-model="fix" :options="FIXES" label="데이터 고치기" /></span>
            <span class="text-meta text-muted-foreground">한 번 학습 · 되풀이 학습은 다음 단계</span>
          </span>
        </div>
      </details>
      <div class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3" data-training-base>
        <span class="pt-1 text-ui font-semibold text-muted-foreground">베이스 모델</span>
        <span class="grid gap-1.5">
          <span class="flex flex-wrap items-center gap-2">
            <NativeSelect
              v-if="readyBases.length"
              v-model="base"
              class="w-64 font-mono text-[12.5px]"
              aria-label="베이스 모델"
              data-training-base-select
            >
              <option v-for="item in readyBases" :key="item.name" :value="item.name">{{ item.name }}</option>
            </NativeSelect>
            <NativeSelect
              v-else
              :model-value="null"
              class="w-64"
              aria-label="베이스 모델"
              disabled
              data-training-base-select
            >
              <option :value="null">모델 없음</option>
            </NativeSelect>
            <Button
              :variant="needsDownload ? 'default' : 'outline'"
              size="sm"
              data-action="training-base-download"
              @click="downloadOpen = true"
            >
              <Download />모델 받기
            </Button>
            <!-- 기능 미구현: 사용자와 함께 구현 -->
            <Button
              variant="quiet"
              size="sm"
              disabled
              title="이어 학습은 아직 지원하지 않습니다"
              data-todo="training-continue"
              ><GitBranchPlus />이어 학습 · 준비 중</Button
            >
            <RouterLink
              to="/models"
              class="inline-flex items-center gap-1 text-meta font-semibold text-accent-foreground hover:underline"
              ><Box class="size-3" />모델 화면</RouterLink
            >
          </span>
          <span v-if="chosenBase" class="text-meta tabular-nums text-muted-foreground">
            처음부터 · {{ chosenBase.model_type }} · {{ fmt(chosenBase.layers) }}층 · 최대
            {{ fmt(chosenBase.max_tokens) }}토큰 · {{ fileSize(chosenBase.weight_bytes) }}
          </span>
          <span v-else class="text-meta text-muted-foreground">기본 {{ defaultBaseName }} · 받지 않음</span>
        </span>
        <BaseDownloadDialog v-model:open="downloadOpen" :name="defaultBaseName" @done="onDownloaded" />
      </div>

      <div
        class="@container grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3"
        data-training-data
      >
        <span class="pt-1 text-ui font-semibold text-muted-foreground">데이터</span>
        <span class="grid gap-1.5">
          <TrainingSplits v-model="roles" :splits="plan.splits" :options="ROLES" item-name="질의" class="mb-1" />
          <span class="flex flex-wrap items-center gap-x-3 gap-y-1 text-ui tabular-nums">
            <span
              >학습 질의 <b class="font-semibold">{{ fmt(shownPlan.train_queries) }}</b></span
            >
            <span v-if="shownPlan.dev_queries"
              >검증 <b class="font-semibold">{{ fmt(shownPlan.dev_queries) }}</b></span
            >
            <span
              >평가 질의 <b class="font-semibold">{{ fmt(shownPlan.eval_queries) }}</b></span
            >
            <span
              >문서 <b class="font-semibold">{{ fmt(shownPlan.documents) }}</b></span
            >
            <span
              >오답 <b class="font-semibold">{{ fmt(shownPlan.negatives) }}</b></span
            >
            <span :class="shownPlan.split_leaks ? 'font-semibold text-warning-ink' : 'text-muted-foreground'"
              >누수 {{ fmt(shownPlan.split_leaks) }}</span
            >
            <button
              type="button"
              class="inline-flex items-center gap-1 text-meta font-semibold text-accent-foreground hover:underline"
              data-action="training-split"
              @click="emit('split')"
            >
              <Split class="size-3.5" />분할
            </button>
          </span>
          <span v-if="hasPairs && shownPlan.length_check" class="grid gap-1 rounded-lg bg-muted/50 p-3 text-ui leading-relaxed">
            <b>권장 입력 길이 · 질문 {{ effective.query_max_len }} / 문서 {{ effective.doc_max_len }}토큰</b>
            <span v-if="shownPlan.length_check.queries_cut || shownPlan.length_check.documents_cut" class="text-warning-ink">
              질문 {{ shownPlan.length_check.queries_cut }}개와 문서 {{ shownPlan.length_check.documents_cut }}개가 잘릴 수 있습니다.
              <span v-if="shownPlan.length_check.queries_cut">가장 긴 질문은 {{ shownPlan.longest_query }}토큰입니다. 여러 질문으로 나누세요.</span>
              <span v-if="shownPlan.length_check.documents_cut">가장 긴 문서는 {{ shownPlan.longest_doc }}토큰입니다. 문서 나누기에서 더 작게 나눠 주세요.</span>
            </span>
            <span v-else>{{ shownPlan.length_check.estimated ? '글자 수로 추정했습니다. 모델을 받은 뒤 길이를 다시 확인하세요.' : '모든 질문과 문서가 입력 한도 안에 들어옵니다.' }}</span>
            <span v-if="shownPlan.eval_queries < 30 || shownPlan.synthetic_eval" class="text-muted-foreground">시험 학습은 가능합니다. 대표 모델을 고르려면 합성 질문을 빼고 별도 평가 질문을 30개 이상 준비하세요.</span>
          </span>
          <span class="flex flex-wrap items-center gap-x-2 gap-y-1 text-meta text-muted-foreground">
            <span v-if="!hasPairs" class="w-full rounded-lg bg-muted p-3 text-ui">
              <b>분할하기 전에 질문과 정답 문서를 먼저 연결해 주세요.</b>
              <RouterLink
                class="ml-2 font-semibold text-accent-foreground hover:underline"
                :to="`/retrieval/${datasetId}/diagnosis`"
                >데이터 준비로 이동</RouterLink
              >
            </span>
            <span
              v-else-if="!shownPlan.eval_queries || shownPlan.split_leaks"
              class="w-full rounded-lg bg-muted p-3 text-ui"
            >
              <b>{{
                !shownPlan.eval_queries
                  ? '평가용 질문이 필요합니다.'
                  : '학습·검증·평가에 같은 질문이나 정답 문서가 포함됩니다.'
              }}</b>
              <button
                type="button"
                class="ml-2 font-semibold text-accent-foreground hover:underline"
                @click="emit('split')"
              >
                {{ shownPlan.split_leaks ? '누수 해결 미리보기로 이동' : '평가 분할 만들기' }}
              </button>
              <label v-if="shownPlan.split_leaks" class="mt-2 flex items-center gap-2"
                ><input v-model="allowLeaks" type="checkbox" />평가 점수가 높게 나올 수 있음을 확인하고 이번 학습에만
                허용</label
              >
            </span>
            <span v-if="shownPlan.dev_queries && !hasDevSplit">검증 · 학습 질의 묶음 10%</span>
            <span v-if="shownPlan.short_negatives"
              >오답 모자람 {{ fmt(shownPlan.short_negatives) }} · 무작위 문서로 채움</span
            >
            <span
              v-if="shownPlan.synthetic_eval"
              class="inline-flex items-center gap-1 font-semibold text-warning-ink"
              data-training-synthetic-eval
            >
              <TriangleAlert class="size-3.5" />합성 평가 {{ fmt(shownPlan.synthetic_eval) }}건 · 실제 사용자의
              질문으로도 검증하세요
            </span>
            <span v-if="shownPlan.dropped" class="font-semibold text-warning-ink"
              >제외한 질문 {{ fmt(shownPlan.dropped) }} · 분할 용도나 변경된 근거 확인 필요</span
            >
          </span>
        </span>
      </div>

      <div class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3">
        <span class="pt-1 text-ui font-semibold text-muted-foreground">장치</span>
        <div class="@container overflow-hidden rounded-[10px] border" role="radiogroup" aria-label="장치">
          <div
            class="grid grid-cols-[36px_minmax(0,1fr)_76px_150px_84px_52px] @max-[34rem]:grid-cols-[28px_minmax(0,1fr)_76px_56px_40px] items-center gap-x-2 border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 py-1.5 text-meta font-semibold text-muted-foreground"
          >
            <span></span><span>장치</span><span>맞음</span><span class="@max-[34rem]:hidden">필요 / 여유</span
            ><span class="text-right">모델</span><span></span>
          </div>
          <button
            v-for="row in shownPlan.devices"
            :key="row.key"
            type="button"
            role="radio"
            :aria-checked="device === row.key"
            :disabled="row.fit === 'no'"
            class="grid w-full grid-cols-[36px_minmax(0,1fr)_76px_150px_84px_52px] @max-[34rem]:grid-cols-[28px_minmax(0,1fr)_76px_56px_40px] items-center gap-x-2 border-b px-3 py-2 text-left text-ui last:border-b-0 disabled:opacity-50"
            :class="device === row.key ? 'bg-accent/60 shadow-[inset_3px_0_0_var(--primary)]' : 'hover:bg-muted/60'"
            :data-device="row.key"
            @click="device = row.key"
          >
            <span
              class="grid size-[15px] place-items-center rounded-full"
              :class="device === row.key ? 'bg-primary' : 'shadow-[inset_0_0_0_1.5px_var(--border-strong)]'"
            >
              <span v-if="device === row.key" class="size-[5px] rounded-full bg-card" />
            </span>
            <span class="min-w-0 truncate"
              ><b class="font-semibold">{{ row.key }}</b> · {{ row.name || row.label }}</span
            >
            <span>
              <span
                class="inline-flex h-5 items-center rounded-md px-[7px] text-meta font-semibold whitespace-nowrap"
                :class="FIT_WORDS[row.fit]?.tone"
              >
                {{ FIT_WORDS[row.fit]?.name ?? row.fit }}
              </span>
            </span>
            <span class="tabular-nums text-muted-foreground @max-[34rem]:hidden"
              >~{{ gigabytes(row.need_bytes) }} / {{ gigabytes(row.free_bytes) }}</span
            >
            <span class="text-right tabular-nums">약 {{ Math.max(1, Math.ceil(row.seconds / 60)) }}분</span>
            <span class="text-right">
              <span
                v-if="row.recommended"
                class="inline-flex h-[18px] items-center rounded-[5px] bg-accent px-1.5 text-[11px] font-semibold text-accent-foreground"
                >권장</span
              >
            </span>
          </button>
        </div>
      </div>

      <div
        class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3"
        data-training-settings
      >
        <span class="pt-1 text-ui font-semibold text-muted-foreground">설정</span>
        <span class="grid gap-1.5">
          <span class="flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <Segmented v-model="way" :options="WAYS" label="설정" />
            <span class="text-meta text-muted-foreground">
              {{
                way === 'auto' ? '학습 에이전트가 정함 · 데이터 길이 · 장치로' : `직접 ${changedCount}칸 · 나머지 자동`
              }}
            </span>
          </span>
          <span v-if="way === 'auto'" class="text-ui font-[550]" data-settings-line>{{
            settingsLine(autoValues, useLora)
          }}</span>
          <span v-else class="grid gap-1.5 rounded-[10px] border px-3 py-2.5" data-settings-fields>
            <span
              v-for="field in SETTING_FIELDS"
              :key="field.key"
              class="flex flex-wrap items-center gap-x-2.5 gap-y-1"
              :data-setting="field.key"
            >
              <span class="w-[72px] shrink-0 text-ui whitespace-nowrap text-muted-foreground">{{ field.name }}</span>
              <template v-if="field.key === 'lr'">
                <Segmented v-model="manual.lr" :options="rateOptions" label="학습률" />
                <Input
                  :model-value="rateDraft"
                  type="text"
                  inputmode="decimal"
                  placeholder="다른 값"
                  class="h-7 w-24 font-mono text-[12.5px] tabular-nums"
                  aria-label="학습률 값"
                  :aria-invalid="invalidKeys.includes('lr') || undefined"
                  data-rate-input
                  @update:model-value="onRateDraft($event)"
                />
              </template>
              <Input
                v-else
                :model-value="drafts[field.key]"
                type="number"
                inputmode="numeric"
                :min="plan.ranges[field.key][0]"
                :max="plan.ranges[field.key][1]"
                step="1"
                class="h-7 w-20 tabular-nums"
                :aria-label="field.name"
                :aria-invalid="invalidKeys.includes(field.key) || undefined"
                @update:model-value="onDraft(field.key, $event)"
              />
              <span
                v-if="invalidKeys.includes(field.key)"
                class="text-meta font-semibold text-danger-ink"
                data-setting-invalid
                >{{ rangeText(field.key) }}</span
              >
              <span
                v-else
                class="text-meta text-muted-foreground"
                :class="manual[field.key] === autoValues[field.key] ? '' : 'font-semibold text-accent-foreground'"
              >
                {{
                  manual[field.key] === autoValues[field.key]
                    ? '자동'
                    : `직접 · 자동 ${settingText(field.key, autoValues[field.key])}`
                }}
              </span>
            </span>
            <span class="text-meta text-muted-foreground"
              >질의 {{ effective.query_max_len }} · 문서 {{ effective.doc_max_len }}토큰 · 온도 0.02 · 고정</span
            >
          </span>
        </span>
      </div>

      <div v-if="shownPlan.fact_queries" class="space-y-2 border-b bg-muted/20 px-5 py-4 text-ui">
        <p class="font-semibold">핵심 사실로 만든 질문 {{ fmt(shownPlan.fact_queries) }}개가 학습에 포함됩니다.</p>
        <label class="flex items-center gap-2">
          <input v-model="factLora" type="checkbox" class="size-4 accent-primary" />
          여러 정답을 함께 학습하기 (LoRA)
        </label>
        <p class="text-muted-foreground">{{ factLora ? '기반 모델을 고정하고 정답 등급에 따라 여러 출처를 함께 학습합니다. 학습한 모델은 새 버전으로 저장합니다. 메모리와 시간 예상치는 기본 학습 기준입니다.' : '기본 방식은 학습할 때마다 정답 중 하나를 고릅니다. 나머지 정답은 오답에서 제외합니다.' }}</p>
      </div>
      <details class="border-b">
        <summary class="cursor-pointer px-5 py-3 text-ui font-semibold">
          고급 설정 · 체크포인트 보관 {{ keepInvalid ? '개수 확인 필요' : keepFiles + '개' }}
        </summary>
        <div
          class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3"
          data-training-keep
        >
          <span class="pt-1 text-ui font-semibold text-muted-foreground">체크포인트</span>
          <span class="grid gap-1.5">
            <span class="flex flex-wrap items-center gap-x-2.5 gap-y-1">
              <span class="inline-flex items-center gap-1.5">
                <Input
                  :model-value="keepDraft"
                  type="number"
                  inputmode="numeric"
                  :min="plan.keep_files_range[0]"
                  :max="plan.keep_files_range[1]"
                  step="1"
                  class="h-7 w-20 tabular-nums"
                  aria-label="남길 체크포인트 수"
                  :aria-invalid="keepInvalid || undefined"
                  data-field="keep-files"
                  @update:model-value="keepDraft = String($event)"
                />
                <span class="text-ui text-muted-foreground">개</span>
              </span>
              <span v-if="keepInvalid" class="text-meta font-semibold text-danger-ink" data-keep-invalid
                >자연수 {{ plan.keep_files_range[0] }}~{{ plan.keep_files_range[1] }}</span
              >
              <span v-else class="text-meta text-muted-foreground"
                >최신 완료 버전 우선 · 같은 평가 데이터 안에서 점수순 · 모델 화면에서 변경 가능</span
              >
            </span>
            <span class="text-meta text-muted-foreground"
              >넘는 버전은 체크포인트만 지움 · 기록 · 점수 · 평가 결과는 남음</span
            >
          </span>
        </div>
      </details>
    </div>
    <div class="card training-summary">
      <div class="space-y-4 border-b p-5">
        <h2 class="text-[18px] font-bold">이번 실행 조건</h2>
        <ol
          class="m-0 grid list-none gap-1 rounded-[10px] border bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] px-3 py-2.5 text-ui"
          data-training-plan
        >
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">1</span>
            <span
              ><b class="font-semibold">{{ chosenBase?.name ?? shownPlan.base_model }}</b> {{ useLora ? '다중 정답 LoRA' : '전체 층' }} · 대조 학습 · 학습
              질의 {{ fmt(shownPlan.train_queries) }} · 오답 {{ fmt(shownPlan.negatives) }}</span
            >
          </li>
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span
              >질의마다 정답 1 · 오답 {{ effective.negatives }} + 같은 배치의 다른 질의 문서 · 정답의 중복 묶음은
              오답에서 뺌</span
            >
          </li>
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">2</span>
            <span>
              평가 질의 <b class="font-semibold">{{ fmt(shownPlan.eval_queries) }}</b> ·
              {{ evalNames || '평가 자리 없음' }} · 문서 {{ fmt(shownPlan.documents) }} 전체에서 순위 · nDCG@10 ·
              Recall@10 · MRR@10
            </span>
          </li>
          <li class="flex gap-2" data-plan-base>
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span v-if="shownPlan.has_base_score">베이스 점수 있음 · 같은 데이터 · 다시 재지 않음</span>
            <span v-else>베이스 모델 그대로 먼저 잼 · 처음 한 번 · 약 {{ baseMinutes }}분 · 리더보드 '베이스' 줄</span>
          </li>
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">3</span>
            <span
              >에폭 {{ effective.epochs }} · 배치 {{ effective.batch
              }}<template v-if="shownPlan.dev_queries">
                · 검증 질의 {{ fmt(shownPlan.dev_queries) }}로 가장 좋은 에폭</template
              ></span
            >
          </li>
          <li class="flex gap-2" data-plan-length>
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span>
              최대
              <b class="font-semibold">질의 {{ effective.query_max_len }} · 문서 {{ effective.doc_max_len }}토큰</b> ·
              가장 긴 질의 {{ fmt(shownPlan.longest_query) }} · 문서 {{ fmt(shownPlan.longest_doc) }}토큰
              <b
                v-if="
                  shownPlan.longest_doc > effective.doc_max_len || shownPlan.longest_query > effective.query_max_len
                "
                class="text-warning-ink"
              >
                · 최대 길이를 넘는 뒷부분은 학습과 평가에서 잘립니다.</b
              >
              <template v-if="shownPlan.tokens_by === 'chars'"> · 글자 수 어림</template>
            </span>
          </li>
          <li class="flex gap-2" data-plan-probe>
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span
              >메모리 확인 · 가장 긴 {{ effective.batch }}질의 · 문서
              {{ fmt(effective.batch * (1 + effective.negatives)) }}개로 두 걸음 먼저 · 모자라면 배치 반으로</span
            >
          </li>
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">4</span>
            <span>체크포인트 + 문서 벡터 저장 · 써 보기</span>
          </li>
        </ol>
      </div>

      <div
        v-if="replanError"
        class="flex flex-wrap items-center gap-2 border-b px-[18px] py-3 text-ui"
        role="alert"
        data-settings-error
      >
        <span class="text-danger-ink">{{ replanError }}</span>
        <Button size="sm" variant="outline" @click="refreshPlan++">계획 다시 계산</Button>
      </div>
      <div v-else-if="!hasPairs" class="border-b p-4 text-ui" data-training-blocked>
        질문과 정답 문서가 연결되어야 학습할 수 있습니다.
        <RouterLink class="font-semibold text-primary hover:underline" :to="`/retrieval/${datasetId}/diagnosis`"
          >진단 열기</RouterLink
        >
      </div>
      <div
        v-else-if="shownPlan.blocked || chosen?.fit === 'no'"
        class="flex flex-wrap items-center gap-2 border-b px-[18px] py-2.5 text-ui"
        data-training-blocked
      >
        <OctagonAlert class="size-4 text-danger" />
        <span class="text-danger-ink">{{
          shownPlan.blocked || '예상 메모리가 부족합니다. 더 작은 베이스 모델을 선택하거나 배치를 줄여 보세요.'
        }}</span>
        <Button
          v-if="chosen?.fit === 'no'"
          size="sm"
          variant="outline"
          :disabled="recalculating || effective.batch <= plan.ranges.batch[0]"
          @click="reduceBatch"
          >배치 절반으로 다시 계산</Button
        >
      </div>

      <div class="flex flex-wrap items-center gap-2 px-[18px] py-3">
        <span class="text-meta text-muted-foreground" role="status">
          <template v-if="recalculating">변경된 계획 계산 중</template>
          <template v-else-if="replanError">학습 계획을 확인할 수 없습니다.</template>
          <template v-else
            >학습 {{ fmt(shownPlan.train_queries) }} · 검증 {{ fmt(shownPlan.dev_queries) }} · 평가
            {{ fmt(shownPlan.eval_queries) }} · {{ device }} · 약 {{ perModel }}분<template v-if="baseMinutes">
              · 베이스 재기 약 {{ baseMinutes }}분</template
            ></template
          >
        </span>
        <span v-if="error" class="text-ui text-danger-ink" data-training-error>{{ error }}</span>
        <Button v-if="cancellable" variant="outline" class="ml-auto" @click="emit('cancel')">취소</Button>
        <TrainingConfirm
          :ready="canStart"
          :busy="busy"
          :model="(chosenBase?.name ?? shownPlan.base_model) + (useLora ? ' · 다중 정답 LoRA' : '')"
          :device="device"
          :leaks="shownPlan.split_leaks"
          :data="`학습 ${fmt(shownPlan.train_queries)}건 · 검증 ${fmt(shownPlan.dev_queries)}건 · 평가 ${fmt(shownPlan.eval_queries)}건`"
          :duration="`약 ${perModel + baseMinutes}분`"
          @start="start"
        />
      </div>
    </div>
  </section>
</template>
