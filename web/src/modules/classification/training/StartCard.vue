<!--
  학습 준비 카드 (학습 모드 · 진행 탭의 처음 · [새 학습]): 사람은 방식 · 장치 · 시간을 고르고, 설정은 학습 에이전트에 맡기거나 직접 정한다.
    데이터 고치기  안 함(한 번 학습) · 되풀이(되풀이 학습: 학습 → 틀린 라벨 고치기 → 다시 학습을 시간 안에서)
    베이스 모델  받은 모델 가운데 고름(이름만, 아래 줄에 모양 · 층 · 최대 길이 · 크기). 받은 모델이 없으면 '모델 없음'.
                 [모델 받기] 하나(BaseDownloadDialog, 기본 베이스 모델 beomi/kcbert-large를 채워 바로 살핌, 다른 이름으로 바꿔 받음)
                 · 이어 학습은 아직 · [모델 화면]. 받은 모델이 없거나 학습 패키지가 없으면 [모델 받기]가 주 버튼이다.
                 바꾸면 GET …/training/plan?base=로 다시 재 층 · 최대 길이 · 메모리 · 시간을 바꾼다. 받은 뒤에는 그 모델을 고르고 계획을 다시 읽는다.
    분할  분할마다 이번 학습의 자리 [학습 | 평가 | 안 씀](system/splits/TrainingSplits). 처음은 분할 이름으로 짐작(validation은 학습: 교차 검증이 고름).
          바꾸면 GET …/training/plan?splits=로 다시 재 평가셋 · 누수 · 어림을 바꾸고, 시작할 때 '분할 번호:자리'로 보낸다(모든 버전이 같은 분할).
    체크포인트      끝날 때 모델 파일을 남길 버전 수(자연수, 이 데이터셋에 정한 수로 채움 · 점수 높은 순, 넘는 버전은 체크포인트만 지움). 범위 밖이면 빨간 칸 · 시작 막음.
    장치  이 PC의 장치마다 맞음(들어감 · 빠듯 · 안 들어감 · 느림) · 필요 / 여유 메모리 · 모델마다 어림. 학습 에이전트가 권한 장치를 먼저 고른다.
          장치 표가 34rem보다 좁으면(에이전트 창을 옆에 둘 때) 필요 / 여유 칸을 뺀다.
    시간  상한: 10분 · 30분 · 1시간 · 나아지지 않을 때까지를 바로 고르거나 분을 적는다(범위 minutes_range, 비우면 나아지지 않을 때까지).
          나아지지 않으면 일찍 끝나고, 시간이 남아도 최대 버전 수(max_models)에서 멈춘다.
    설정  [자동 | 직접]. 자동은 학습 에이전트가 정한 값 한 줄(층은 늘 전체 · 최대 길이는 가장 긴 문장의 토큰으로 정해 칸이 없음, 학습률은 '찾기'),
          직접은 칸마다 정하고 옆에 자동 값:
          학습률은 찾기 · 후보 넷을 바로 고르거나 범위 안의 값을 적고(2.5e-5 · 0.00004, 비우면 찾기), K-Fold 교차 검증의 폴드는
          몇 가지 가운데 고르고, 에폭 · 배치는 범위 안의 자연수를 적는다(범위 밖이면 그 칸이 빨갛고 시작을 막는다).
          직접 정한 값이 바뀌면 GET …/training/plan으로 다시 재 장치마다 메모리 · 시간 어림을 바꾼다. 자동 값과 다른 칸만 보낸다.
          되풀이 학습은 모든 버전이 같은 설정이다(바뀌는 것은 데이터뿐이라 고친 효과를 잴 수 있다).
    계획  바탕 모델(전체 층) · 학습률(찾기: 후보를 교차 검증으로 견줌 · 약 n분, 직접이면 그 값) · 평가셋(데이터 쪽 분할, 누수가 있으면
          호박 경고와 [분할 보기]) · 폴드 · 최대 길이 ·
          고치는 몫 · 되돌림 (읽기만)
  [되풀이 학습 시작] → POST /classification/datasets/{id}/training. 시작할 수 없으면 까닭(blocked)을 보이고 버튼을 막는다.
-->
<script setup lang="ts">
import { Box, Download, GitBranchPlus, GraduationCap, OctagonAlert } from '@lucide/vue'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'

import { fileSize, fmt, rateText } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import TrainingConfirm from '@/system/models/TrainingConfirm.vue'
import BaseDownloadDialog from '@/system/models/BaseDownloadDialog.vue'
import TrainingSplits from '@/system/splits/TrainingSplits.vue'
import type { TrainingRole } from '@/system/types'
import { NativeSelect } from '@/system/ui/native-select'
import { Button } from '@/system/ui/button'
import { Input } from '@/system/ui/input'
import { Segmented, type SegmentedOption } from '@/system/ui/segmented'

import { getTrainingPlan } from '@/modules/classification/api'
import { dataRoute } from '@/modules/classification/diagnosis/checks'
import {
  FIT_WORDS,
  gigabytes,
  minutesText,
  SEARCH_LR,
  SETTING_FIELDS,
  settingsLine,
  settingText,
} from '@/modules/classification/training/words'
import type {
  TrainingCreate,
  TrainingMinutes,
  TrainingMode,
  TrainingPlanRead,
  TrainingSettingKey,
  TrainingSettings,
} from '@/modules/classification/types'

const props = defineProps<{
  datasetId: number
  plan: TrainingPlanRead
  // 보내는 중인지 · 실패 까닭
  busy: boolean
  error: string | null
  // [취소]를 보일지 (모델이 이미 있어 새 학습을 열었을 때)
  cancellable?: boolean
}>()

const emit = defineEmits<{
  start: [data: TrainingCreate]
  cancel: []
}>()

const MODES: SegmentedOption<TrainingMode>[] = [
  { value: 'once', label: '안 함' },
  { value: 'auto', label: '되풀이' },
]
const MINUTES: SegmentedOption<TrainingMinutes>[] = [
  { value: 10, label: '10분' },
  { value: 30, label: '30분' },
  { value: 60, label: '1시간' },
  { value: 0, label: '나아지지 않을 때까지' },
]

// 분할마다 고르는 자리 (분류는 검증 자리가 없다: 교차 검증이 에폭 · 학습률을 고른다)
const ROLES: SegmentedOption<TrainingRole>[] = [
  { value: 'train', label: '학습' },
  { value: 'eval', label: '평가' },
  { value: 'none', label: '안 씀' },
]

// 설정: 학습 에이전트에 맡김 · 직접 정함
type SettingsWay = 'auto' | 'manual'
const WAYS: SegmentedOption<SettingsWay>[] = [
  { value: 'auto', label: '자동' },
  { value: 'manual', label: '직접' },
]
// 직접 정한 값이 바뀐 뒤 계획을 다시 재기까지 기다리는 시간(밀리초)
const REPLAN_WAIT_MS = 300
// 자연수를 적는 칸 (나머지는 몇 가지 가운데 고른다. 학습률은 고르거나 적는다)
const NUMBER_KEYS: TrainingSettingKey[] = ['epochs', 'batch']
// 적은 학습률을 반올림하는 유효 숫자 수 (화면 글 rateText와 같다: 보이는 값으로 학습한다)
const RATE_DIGITS = 3

// 고른 베이스 모델: 받은 계획의 것(기본 베이스 모델), 그것을 받지 않았으면 받은 모델 가운데 처음 것 · 받기 창
const base = ref<string>(firstBase(props.plan))
const downloadOpen = ref(false)
// 이 카드에서 모델을 받았는지(받은 계획의 '받지 않음'이 낡아 다시 잰 계획을 쓴다)
const downloaded = ref(false)

const mode = ref<TrainingMode>('auto')
const minutes = ref<TrainingMinutes>(30)
// 시간 칸에 적힌 글. 범위 안의 자연수면 minutes에 들어가고, 비우면 나아지지 않을 때까지(0)
const minutesDraft = ref<string>(String(minutes.value))
const device = ref<string>('')
const way = ref<SettingsWay>('auto')
// 직접 정하는 값. 처음엔 학습 에이전트의 값으로 채운다(학습률은 '찾기').
const manual = ref<TrainingSettings>({ ...props.plan.auto, lr: SEARCH_LR })
// 고른 장치에서 학습 에이전트의 값 (배치는 GPU · CPU가 다르고, 학습률은 설정 찾기로 고른다)
const autoValues = computed<TrainingSettings>(() => ({
  ...(shownPlan.value.device_auto[device.value] ?? shownPlan.value.auto),
  lr: SEARCH_LR,
}))
// 직접 정한 값으로 다시 잰 계획. 자동이거나 아직 못 쟀으면 null(받은 계획을 쓴다)
const replanned = ref<TrainingPlanRead | null>(null)
const replanError = ref<string | null>(null)
let controller: AbortController | null = null

// 자연수 칸에 적힌 글. 범위 안의 자연수일 때만 manual에 들어간다.
const drafts = ref<Partial<Record<TrainingSettingKey, string>>>(
  Object.fromEntries(NUMBER_KEYS.map((key) => [key, String(props.plan.auto[key])])),
)
// 학습률 칸에 적힌 글. 범위 안의 수면 manual.lr에 들어가고, 비우면 찾기
const rateDraft = ref<string>('')

// 분할마다 자리(분할 번호 → 자리, 분할 없는 문장은 0). 처음은 받은 계획의 자리(분할 이름으로 짐작)
const roles = ref<Record<string, TrainingRole>>(rolesOf(props.plan))
// 받은 계획과 다른 자리를 고른 분할이 있는지 · 서버에 보낼 '분할 번호:자리'
const rolesChanged = computed(() => props.plan.splits.some((row) => roles.value[String(row.id ?? 0)] !== row.role))
const splitTexts = computed(() => Object.entries(roles.value).map(([key, role]) => `${key}:${role}`))

// 카드를 연 뒤 생긴 분할(계획을 다시 받음)은 계획의 자리로 채운다(고른 자리는 그대로)
watch(
  () => props.plan.splits,
  (rows) => {
    roles.value = { ...rolesOf({ ...props.plan, splits: rows }), ...roles.value }
  },
)

/** 계획의 분할 줄 → 자리 (분할 번호 → 자리, 분할 없는 문장은 0). */
function rolesOf(plan: TrainingPlanRead): Record<string, TrainingRole> {
  return Object.fromEntries(plan.splits.map((row) => [String(row.id ?? 0), row.role]))
}

// 다시 재야 하는지: 받은 계획과 다른 베이스 모델이거나 직접 정한 칸 · 다른 분할 자리가 있을 때
const needsReplan = computed(
  () =>
    downloaded.value ||
    base.value !== props.plan.base_model ||
    rolesChanged.value ||
    (way.value === 'manual' && changedCount.value > 0),
)
const shownPlan = computed(() => (needsReplan.value && replanned.value) || props.plan)
// 고를 수 있는 베이스 모델: 이 PC에 받은 것만(받지 않은 기본 모델은 [모델 받기]로)
const readyBases = computed(() => shownPlan.value.bases.filter((item) => item.ready))
const chosenBase = computed(() => readyBases.value.find((item) => item.name === base.value) ?? null)
// [모델 받기] 창에 채워 둘 이름: 기본 베이스 모델
const defaultBaseName = computed(() => shownPlan.value.bases.find((item) => item.source === 'default')?.name ?? null)
// 받아야 하는지: 받은 모델이 없거나 학습 패키지가 없다([모델 받기]를 주 버튼으로)
const needsDownload = computed(() => chosenBase.value === null || shownPlan.value.missing_packages.length > 0)
// 범위 밖이거나 읽을 수 없는 칸
const invalidKeys = computed<TrainingSettingKey[]>(() => {
  if (way.value !== 'manual') return []
  const keys = NUMBER_KEYS.filter((key) => parseNatural(key, drafts.value[key] ?? '') === null)
  return rateDraft.value.trim() && parseRate(rateDraft.value) === null ? ['lr', ...keys] : keys
})
// 체크포인트: 학습이 끝날 때 모델 파일을 남길 버전 수(지난번 값으로 채움). 범위 안의 자연수여야 시작한다
const keepDraft = ref<string>(String(props.plan.keep_files))
const keepFiles = computed(() => naturalIn(keepDraft.value, props.plan.keep_files_range))
const keepInvalid = computed(() => keepFiles.value === null)

const minutesInvalid = computed(
  () => mode.value === 'auto' && minutesDraft.value.trim() !== '' && parseMinutes(minutesDraft.value) === null,
)

/** 글이 범위 안의 자연수면 그 수, 아니면 null. */
function naturalIn(text: string, [low, high]: [number, number]): number | null {
  if (!/^\d+$/.test(text.trim())) return null
  const value = Number(text.trim())
  return value >= low && value <= high ? value : null
}

/** 칸의 글이 범위 안의 자연수면 그 수, 아니면 null. */
function parseNatural(key: TrainingSettingKey, text: string): number | null {
  return naturalIn(text, props.plan.ranges[key])
}

/** 시간 칸의 글이 범위 안의 자연수(분)면 그 수, 아니면 null. */
function parseMinutes(text: string): number | null {
  return naturalIn(text, props.plan.minutes_range)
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

/** 범위 밖일 때 칸 옆의 글: 학습률 '1e-6~1e-3' · 나머지 '자연수 1~20' */
function rangeText(key: TrainingSettingKey): string {
  const [low, high] = props.plan.ranges[key]
  return key === 'lr' ? `${rateText(low)}~${rateText(high)}` : `자연수 ${low}~${high}`
}

function onRateDraft(text: string | number): void {
  rateDraft.value = String(text)
  if (!rateDraft.value.trim()) {
    manual.value.lr = SEARCH_LR
    return
  }
  const value = parseRate(rateDraft.value)
  if (value !== null) manual.value.lr = value
}

function onMinutesDraft(text: string | number): void {
  minutesDraft.value = String(text)
  if (!minutesDraft.value.trim()) {
    minutes.value = 0
    return
  }
  const value = parseMinutes(minutesDraft.value)
  if (value !== null) minutes.value = value
}

function onDraft(key: TrainingSettingKey, text: string | number): void {
  drafts.value[key] = String(text)
  const value = parseNatural(key, String(text))
  if (value !== null) manual.value[key] = value
}
// 직접 정한 값 가운데 학습 에이전트의 값과 다른 칸
const changed = computed<Partial<TrainingSettings>>(() => {
  if (way.value !== 'manual') return {}
  const picked: Partial<TrainingSettings> = {}
  for (const { key } of SETTING_FIELDS) {
    if (manual.value[key] !== autoValues.value[key]) picked[key] = manual.value[key]
  }
  return picked
})
const changedCount = computed(() => Object.keys(changed.value).length)
// 이번 학습의 설정 (계획 줄): 학습 에이전트의 값 위에 직접 정한 칸
const effective = computed<TrainingSettings>(() => ({ ...autoValues.value, ...changed.value }))

/** 칸 하나의 고를 값: 화면이 보이는 값 + 학습 에이전트의 값(없으면 더함), 작은 것부터. */
function optionsOf(key: TrainingSettingKey): SegmentedOption<number>[] {
  const values = [...new Set([...(props.plan.choices[key] ?? []), autoValues.value[key]])].sort((a, b) => a - b)
  return values.map((value) => ({ value, label: settingText(key, value) }))
}

// 설정을 고친 뒤 이전 응답으로 학습을 시작하지 않도록 즉시 이전 요청을 무효화한다.
const recalculating = ref(false)
let replanTimer: ReturnType<typeof setTimeout> | undefined
function replan(): void {
  clearTimeout(replanTimer)
  controller?.abort()
  replanError.value = null
  recalculating.value = needsReplan.value
  if (!needsReplan.value) {
    replanned.value = null
    return
  }
  const current = new AbortController()
  controller = current
  replanTimer = setTimeout(async () => {
    try {
      const result = await getTrainingPlan(
        props.datasetId,
        changed.value,
        current.signal,
        base.value !== props.plan.base_model ? base.value : null,
        rolesChanged.value ? splitTexts.value : null,
      )
      if (!current.signal.aborted) replanned.value = result
    } catch (failure) {
      if (!current.signal.aborted && !isAbortError(failure)) replanError.value = errorMessage(failure)
    } finally {
      if (!current.signal.aborted) recalculating.value = false
    }
  }, REPLAN_WAIT_MS)
}

watch([way, manual, base, roles], () => void replan(), { deep: true })
// 계획의 기본 모델을 받지 않아 다른 받은 모델을 처음부터 골랐으면 그 모델로 다시 잰다
if (base.value !== props.plan.base_model) void replan()

/** 처음 고를 베이스 모델: 계획의 것을 받았으면 그것, 아니면 받은 모델 가운데 처음 것(없으면 계획의 것 · 시작은 막힘). */
function firstBase(plan: TrainingPlanRead): string {
  const ready = plan.bases.filter((item) => item.ready)
  return ready.some((item) => item.name === plan.base_model) ? plan.base_model : (ready[0]?.name ?? plan.base_model)
}

// 받은 모델을 바로 고른다(다시 잰 계획에 새 모델이 들어 있다)
function onDownloaded(name: string): void {
  downloaded.value = true
  base.value = name
  void replan()
}
// 학습 에이전트의 값이 바뀌면(장치를 바꿈 · 데이터가 바뀌어 다시 읽음) 아직 직접 바꾸지 않은 칸은 따라간다.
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
// 바로 고르는 칸(학습률 후보 · 시간)을 누르면 적힌 글도 맞춘다. 고치는 중인 잘못된 글은 그대로 둔다.
watch(
  () => manual.value.lr,
  (rate) => {
    if (rate === SEARCH_LR) rateDraft.value = ''
    else if (parseRate(rateDraft.value) !== rate) rateDraft.value = rateText(rate)
  },
)
watch(minutes, (value) => {
  if (value === 0) minutesDraft.value = ''
  else if (parseMinutes(minutesDraft.value) !== value) minutesDraft.value = String(value)
})
onBeforeUnmount(() => {
  clearTimeout(replanTimer)
  controller?.abort()
})

watch(
  () => shownPlan.value.devices,
  (devices) => {
    if (devices.some((row) => row.key === device.value)) return
    device.value = (devices.find((row) => row.recommended) ?? devices[0])?.key ?? ''
  },
  { immediate: true },
)

const chosen = computed(() => shownPlan.value.devices.find((row) => row.key === device.value) ?? null)
// 평가 자리를 고른 분할 이름들 (계획 줄)
const evalNames = computed(() =>
  props.plan.splits
    .filter((row) => roles.value[String(row.id ?? 0)] === 'eval')
    .map((row) => row.name)
    .join(' · '),
)

const canStart = computed(
  () =>
    !props.busy &&
    !recalculating.value &&
    !shownPlan.value.blocked &&
    !replanError.value &&
    invalidKeys.value.length === 0 &&
    !minutesInvalid.value &&
    !keepInvalid.value &&
    chosen.value !== null &&
    chosen.value.fit !== 'no',
)
const perModel = computed(() => Math.max(1, Math.ceil((chosen.value?.seconds ?? 0) / 60)))
// 학습률을 설정 찾기로 고르는지 (직접 정하지 않았으면) · 찾는 데 드는 시간(분)
const wantsSearch = computed(() => effective.value.lr === SEARCH_LR && shownPlan.value.search_share !== null)
const searchMinutes = computed(() =>
  Math.max(1, Math.ceil(((chosen.value?.seconds ?? 0) * (shownPlan.value.search_share ?? 0)) / 60)),
)
// 시간 상한 안에 찾기와 버전 하나가 다 들어가는지 (안 들어가면 서버도 찾지 않고 기본 학습률을 쓴다)
const searchFits = computed(
  () => mode.value === 'once' || !minutes.value || minutes.value >= searchMinutes.value + perModel.value,
)
const isSearching = computed(() => wantsSearch.value && searchFits.value)
// 시간 안에 들어가는 버전 수 · 최대 버전 수에서 멈추는지(시간 상한이 없거나 시간이 남음)
const modelsInTime = computed(() =>
  Math.max(1, Math.floor((minutes.value - (isSearching.value ? searchMinutes.value : 0)) / perModel.value)),
)
const isCapped = computed(() => !minutes.value || modelsInTime.value > shownPlan.value.max_models)
const plannedModels = computed(() => {
  if (mode.value === 'once') return 1
  return isCapped.value ? shownPlan.value.max_models : modelsInTime.value
})

function start(): void {
  if (!canStart.value) return
  emit('start', {
    device: device.value,
    mode: mode.value,
    minutes: mode.value === 'once' ? 0 : minutes.value,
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
      <div class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3">
        <span class="pt-1 text-ui font-semibold text-muted-foreground">데이터 고치기</span>
        <span class="grid gap-1.5">
          <span class="flex"><Segmented v-model="mode" :options="MODES" label="데이터 고치기" /></span>
          <span class="text-meta text-muted-foreground">
            {{ mode === 'auto' ? '학습 → 틀린 라벨 고치기 → 다시 학습 · 시간 안에서' : '한 번 학습 · 데이터는 그대로' }}
          </span>
        </span>
      </div>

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
            <Button variant="quiet" size="sm" data-todo="training-continue"><GitBranchPlus />이어 학습</Button>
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
        </span>
        <BaseDownloadDialog v-model:open="downloadOpen" :name="defaultBaseName" @done="onDownloaded" />
      </div>

      <div
        class="@container grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3"
        data-training-split-roles
      >
        <span class="pt-1 text-ui font-semibold text-muted-foreground">분할</span>
        <span class="grid gap-1.5">
          <TrainingSplits v-model="roles" :splits="plan.splits" :options="ROLES" item-name="문장" />
          <span class="text-meta tabular-nums text-muted-foreground">
            학습 {{ fmt(shownPlan.rows - shownPlan.eval_rows) }} · 평가 {{ fmt(shownPlan.eval_rows) }}
            <template v-if="shownPlan.split_leaks">
              · <b class="font-semibold text-warning-ink">누수 {{ fmt(shownPlan.split_leaks) }}묶음</b> ·
              <RouterLink class="text-primary hover:underline" :to="dataRoute(datasetId, { problem: 'split_leak' })"
                >보기</RouterLink
              >
            </template>
            · 검증은 학습 쪽 교차 검증
            <RouterLink
              class="ml-2 font-semibold text-primary hover:underline"
              :to="`/classification/${datasetId}/splits`"
              >데이터 분할 관리</RouterLink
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
            ><span class="text-right">모델마다</span><span></span>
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
        v-if="mode === 'auto'"
        class="grid grid-cols-[104px_minmax(0,1fr)] items-start gap-x-4 border-b px-[18px] py-3"
      >
        <span class="pt-1 text-ui font-semibold text-muted-foreground">시간</span>
        <span class="grid gap-1.5">
          <span class="flex flex-wrap items-center gap-x-2.5 gap-y-1" data-training-minutes>
            <Segmented v-model="minutes" :options="MINUTES" label="시간" />
            <span class="inline-flex items-center gap-1.5">
              <Input
                :model-value="minutesDraft"
                type="number"
                inputmode="numeric"
                :min="plan.minutes_range[0]"
                :max="plan.minutes_range[1]"
                step="1"
                placeholder="—"
                class="h-7 w-20 tabular-nums"
                aria-label="시간(분)"
                :aria-invalid="minutesInvalid || undefined"
                @update:model-value="onMinutesDraft($event)"
              />
              <span class="text-ui text-muted-foreground">분</span>
            </span>
            <span v-if="minutesInvalid" class="text-meta font-semibold text-danger-ink" data-minutes-invalid>
              자연수 {{ plan.minutes_range[0] }}~{{ fmt(plan.minutes_range[1]) }}
            </span>
          </span>
          <span class="text-meta tabular-nums text-muted-foreground">
            <template v-if="minutes">상한 {{ minutesText(minutes) }} · 나아지지 않으면 일찍 끝남 · </template>
            <template v-else>나아지지 않을 때 끝남 · </template>모델 최대 {{ plannedModels }}개<template
              v-if="minutes && isCapped"
              >(상한) · 시간 남음</template
            ><template v-else-if="minutes"> 어림</template>
          </span>
        </span>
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
                way === 'auto'
                  ? '학습 에이전트가 정함 · 데이터 크기 · 길이 · 장치로'
                  : `직접 ${changedCount}칸 · 나머지 자동`
              }}<template v-if="mode === 'auto'"> · 모든 버전 같은 설정</template>
            </span>
          </span>
          <span v-if="way === 'auto'" class="text-ui font-[550]" data-settings-line>{{
            settingsLine(autoValues)
          }}</span>
          <span v-else class="grid gap-1.5 rounded-[10px] border px-3 py-2.5" data-settings-fields>
            <span
              v-for="field in SETTING_FIELDS"
              :key="field.key"
              class="flex flex-wrap items-center gap-x-2.5 gap-y-1"
              :data-setting="field.key"
            >
              <span class="w-[112px] shrink-0 text-ui whitespace-nowrap text-muted-foreground">{{ field.name }}</span>
              <span v-if="NUMBER_KEYS.includes(field.key)" class="inline-flex items-center gap-1.5">
                <Input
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
              </span>
              <Segmented v-else v-model="manual[field.key]" :options="optionsOf(field.key)" :label="field.name" />
              <Input
                v-if="field.key === 'lr'"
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
              <span
                v-if="invalidKeys.includes(field.key)"
                class="text-meta font-semibold text-danger-ink"
                data-setting-invalid
              >
                {{ rangeText(field.key) }}
              </span>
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
            <span v-if="replanError" class="text-ui text-danger-ink" data-settings-error>{{ replanError }}</span>
          </span>
        </span>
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
              <span v-if="keepInvalid" class="text-meta font-semibold text-danger-ink" data-keep-invalid>
                자연수 {{ plan.keep_files_range[0] }}~{{ plan.keep_files_range[1] }}
              </span>
              <span v-else class="text-meta text-muted-foreground"
                >끝날 때 · 점수 높은 순 · 나중에 모델 모드에서 바꿈</span
              >
            </span>
            <span class="text-meta text-muted-foreground"
              >넘는 버전은 체크포인트만 지움 · 기록 · 점수 · 평가 데이터는 남음 · 버전마다 하나</span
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
            <span class="text-meta font-semibold text-muted-foreground">1</span
            ><span
              ><b class="font-semibold">{{ shownPlan.base_model }}</b> 전체 층 + 분류 머리 · 문장
              {{ fmt(shownPlan.rows) }} · 라벨 {{ shownPlan.labels }}</span
            >
          </li>
          <li class="flex gap-2" data-plan-lr>
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span v-if="isSearching">
              학습률 <b class="font-semibold">찾기</b> ·
              {{ (plan.choices.lr ?? []).map((rate) => settingText('lr', rate)).join(' · ') }}를 교차 검증으로 견줌 ·
              걸러 가며 잼 · 약 {{ searchMinutes }}분
            </span>
            <span v-else-if="wantsSearch">
              학습률 <b class="font-semibold">{{ settingText('lr', plan.auto.lr) }}</b> ·
              <span class="text-warning-ink">시간 모자람 · 찾지 않음</span> (찾기 약 {{ searchMinutes }}분 + 모델 약
              {{ perModel }}분)
            </span>
            <span v-else
              >학습률 <b class="font-semibold">{{ settingText('lr', effective.lr) }}</b> · 직접 정함 · 찾지 않음</span
            >
          </li>
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">2</span
            ><span>
              평가셋 <b class="font-semibold">{{ fmt(shownPlan.eval_rows) }}</b> · {{ evalNames || '평가 자리 없음' }} ·
              학습 에이전트는 고치지 않음
            </span>
          </li>
          <li class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">3</span
            ><span
              >{{ effective.folds }}폴드 교차 검증 · 배치 {{ effective.batch }} · 에폭은 검증 손실로 멈춤(최대
              {{ effective.epochs }})</span
            >
          </li>
          <li class="flex gap-2" data-plan-length>
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span>
              최대 <b class="font-semibold">{{ effective.max_len }}토큰</b> · 가장 긴 문장
              {{ fmt(plan.longest_tokens) }}토큰보다 조금 크게
              <template v-if="plan.tokens_by === 'chars'"> · 글자 수 어림</template>
            </span>
          </li>
          <li class="flex gap-2" data-plan-probe>
            <span class="text-meta font-semibold text-muted-foreground">·</span>
            <span>메모리 확인 · 가장 긴 {{ effective.batch }}문장으로 두 걸음 먼저 · 모자라면 배치 반으로</span>
          </li>
          <li v-if="mode === 'auto'" class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">4</span
            ><span>틀린 것을 데이터 탓 · 모델 탓 · 애매로 · 데이터 탓 절반까지 고치고 다시 학습</span>
          </li>
          <li v-if="mode === 'auto'" class="flex gap-2">
            <span class="text-meta font-semibold text-muted-foreground">5</span
            ><span>나빠지면 그 고치기를 되돌림 · 애매는 사람 확인 · 영구 삭제 없음</span>
          </li>
        </ol>
      </div>

      <div v-if="recalculating" role="status" class="border-b p-4 text-ui">변경된 학습 계획을 계산하고 있습니다.</div>
      <div v-else-if="replanError" class="flex flex-wrap items-center gap-2 border-b p-4 text-ui" role="alert">
        <span class="text-danger-ink">{{ replanError }}</span
        ><Button size="sm" variant="outline" @click="replan">다시 계산</Button>
      </div>
      <div
        v-else-if="shownPlan.blocked || chosen?.fit === 'no'"
        class="flex items-center gap-2 border-b px-[18px] py-2.5 text-ui"
        data-training-blocked
      >
        <OctagonAlert class="size-4 text-danger" /><span class="text-danger-ink">{{
          shownPlan.blocked || '예상 메모리가 부족합니다. 배치를 줄이거나 다른 장치를 선택하세요.'
        }}</span>
      </div>

      <div class="flex flex-wrap items-center gap-2 px-[18px] py-3">
        <span class="text-meta text-muted-foreground">
          <template v-if="isSearching">설정 찾기 약 {{ searchMinutes }}분 · </template>모델마다 약
          {{ perModel }}분<template v-if="mode === 'auto'">
            · 최대 {{ minutes ? minutesText(minutes) : `모델 ${plan.max_models}개` }}</template
          >
          · 작업으로 돎
        </span>
        <span v-if="error" class="text-ui text-danger-ink" data-training-error>{{ error }}</span>
        <Button v-if="cancellable" variant="outline" class="ml-auto" @click="emit('cancel')">취소</Button>
        <TrainingConfirm
          :ready="canStart"
          :busy="busy"
          :model="chosenBase?.name ?? shownPlan.base_model"
          :device="device"
          :leaks="shownPlan.split_leaks"
          :data="`학습 ${fmt(shownPlan.rows - shownPlan.eval_rows)}건 · 평가 ${fmt(shownPlan.eval_rows)}건`"
          :automatic-edits="mode === 'auto'"
          :duration="
            mode === 'auto'
              ? minutes
                ? '최대 ' + minutesText(minutes)
                : '시간 제한 없이 최대 ' + plan.max_models + '개'
              : '약 ' + perModel + '분'
          "
          @start="start"
        />
      </div>
    </div>
  </section>
</template>
