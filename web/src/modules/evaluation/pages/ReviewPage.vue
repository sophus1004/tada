<!--
  검토 (#/evaluation/<id>/review?check=<검사>): 진단의 검사 줄 [→]로 들어와 한 검사의 문제를 한 건씩 보고 판정 · 결정한다.
    도구 줄   [← 진단] 검토 · 고칠 것 n건 · 끝 n(이번 검토에서 한 결정)
    왼쪽      고칠 것: 단계(1 시험지 · 2 채점)마다 문제가 남은 검사 · 남은 수(등급 색) · 끝 n. 누르면 그 검사의 큐.
              기다림: 분석 · 판정 모델 · 학습 데이터 · 사람 판정이 있어야 재는 검사(흐림, 까닭)
    가운데    실행 검사: 실행 한 건(RunView, 단계마다 판정 칩 · 사람이 틀렸다고 본 단계 빨강) · 응답 단계를 눌러 틀린 단계로 고른다.
              과제 검사: 과제 글 · 겹친 학습 글(방법 · 겹침) · 같은 과제 짝(유사도) · 그 과제의 실행들(사람 정답 · 채점기).
              n / m · #번호 · [←] [→] · 진행 막대(결정한 수 / 큐). 이미 결정했으면 맨 위에 결정 · [되돌리기].
    오른쪽    실행 검사의 결정: 1 성공 · 2 실패(고른 단계 · 고른 실패 유형) · 3 채점기를 따름(채점기가 본 결과 그대로) · 나중에.
              판정은 사람 정답이 된다(평가자 '검토', 가져온 평가자의 판정보다 앞선다). 만든 실패에는 적지 않는다.
              과제 검사의 결정: 검사가 허락한 결정(평가에서 빼기 · 하나로 합치기 · 그대로 두기) + 나중에.
              판정(RunVerdicts) · 결정 기록(되돌리기, Z는 맨 위 것).
  결정은 바로 반영된다(POST /runs/{id}/verdict · /tasks/{id}/decide). 결정하면 다음으로 넘어가고, 진단 수 · 머리를 다시 읽는다.
  키: 1~n 결정 · ← → 앞뒤 · Z 되돌리기. 입력 칸에서는 받지 않는다.
  폭이 70rem보다 좁으면 세 칸을 위아래로 쌓는다(가운데 → 오른쪽 → 왼쪽, @container).
-->
<script setup lang="ts">
import { ArrowLeft, ArrowRight, CircleCheck, Clock, LoaderCircle, SkipForward, TriangleAlert, Undo2 } from '@lucide/vue'
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'

import { GRADES } from '@/system/diagnosis/grades'
import { helperChanged } from '@/system/helper/helperSignals'
import { clockText, fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { pushToast } from '@/system/toasts'
import { Button } from '@/system/ui/button'
import { Skeleton } from '@/system/ui/skeleton'

import { decideRun, decideTask, getOverview, getReviewQueue, getRun, getTask, listChanges, undoChange } from '@/modules/evaluation/api'
import {
  CHANGE_DONE_WORDS,
  CHECK_WORDS,
  CHOICE_WORDS,
  FAILURE_KEYS,
  QUESTION_NAMES,
  SOURCE_WORDS,
  TASK_ACTION_WORDS,
  checkWords,
  isReviewable,
  percent,
  stepLabel,
} from '@/modules/evaluation/checks'
import { useDatasetRefresh } from '@/modules/evaluation/datasetRefresh'
import RunVerdicts from '@/modules/evaluation/RunVerdicts.vue'
import RunView from '@/modules/evaluation/RunView.vue'
import type {
  ChangeRead,
  CheckKey,
  DatasetRead,
  OverviewRead,
  Question,
  RunRead,
  TaskAction,
  TaskRead,
  VerdictCreate,
} from '@/modules/evaluation/types'
import WhoTag from '@/modules/evaluation/WhoTag.vue'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 왼쪽 목록의 단계 이름
const STAGE_NAMES: Record<number, string> = { 1: '1 시험지', 2: '2 채점' }

// 결정 기록에 보일 최대 줄 수 (서버도 최근 30개만 준다)
const CHANGE_LOG_MAX = 30

// 겹친 학습 글의 방법 낱말
const METHOD_WORDS: Record<string, string> = { ngram: '8-gram', paraphrase: '바꿔 씀 · LLM', similar: '임베딩 · 아주 가까움' }

const route = useRoute()
const router = useRouter()
const refreshDataset = useDatasetRefresh()

const datasetId = computed(() => props.dataset.id)
const overview = ref<OverviewRead | null>(null)
const loadError = ref<string | null>(null)

// 지금 검사의 큐
const ids = ref<number[]>([])
const queueTotal = ref(0)
const queueUnit = ref<'task' | 'run' | null>(null)
const queueLoading = ref(false)
// 보고 있는 자리 (ids.length면 큐 끝)
const position = ref(0)
const run = ref<RunRead | null>(null)
const task = ref<TaskRead | null>(null)
const itemError = ref<string | null>(null)
// 이번 큐에서 한 결정: 번호 → 결정 기록
const decided = ref(new Map<number, ChangeRead>())
// 이번 검토에서 검사마다 한 결정 수 (왼쪽 '끝 n')
const doneCounts = reactive<Partial<Record<CheckKey, number>>>({})
const changes = ref<ChangeRead[]>([])
const busy = ref(false)
// 실패 판정에 고른 단계 · 실패 유형
const pickedStep = ref<number | null>(null)
const pickedFailure = ref<Question | null>(null)
let itemController: AbortController | null = null

const checkKey = computed<CheckKey | null>(() => {
  const asked = route.query.check
  return typeof asked === 'string' && asked in CHECK_WORDS ? (asked as CheckKey) : null
})
const check = computed(() => overview.value?.checks.find((item) => item.key === checkKey.value) ?? null)
const isTaskCheck = computed(() => (queueUnit.value ?? check.value?.unit) === 'task')

// 왼쪽 목록: 볼 것이 있는 검사 (단계마다, 등급이 급한 것부터)
const queueGroups = computed(() =>
  [1, 2].map((stage) => ({
    stage,
    checks: (overview.value?.checks ?? [])
      .filter((item) => item.stage === stage && isReviewable(item) && (item.count > 0 || doneCounts[item.key]))
      .sort((a, b) => GRADES[a.grade].rank - GRADES[b.grade].rank),
  })),
)
const waitingRows = computed(() => overview.value?.waiting ?? [])
const openTotal = computed(() =>
  (overview.value?.checks ?? []).filter((item) => isReviewable(item) && !item.metric).reduce((sum, item) => sum + item.count, 0),
)
const doneTotal = computed(() => Object.values(doneCounts).reduce((sum, count) => sum + (count ?? 0), 0))

const currentId = computed(() => ids.value[position.value] ?? null)
const isQueueEnd = computed(() => ids.value.length > 0 && position.value >= ids.value.length)
const decision = computed(() => (currentId.value === null ? null : decided.value.get(currentId.value) ?? null))
const decidedInQueue = computed(() => ids.value.filter((id) => decided.value.has(id)).length)

// 보고 있는 것에 이 검사의 문제가 아직 있는지 (없으면 맨 위에 '문제 없음'). 실패 유형 쏠림은 실패한 실행 모두라 늘 열려 있다.
const isOpenHere = computed(() => {
  const key = checkKey.value
  if (key === null) return false
  if (isTaskCheck.value) return task.value !== null && !task.value.trashed && task.value.problems.includes(key)
  if (run.value === null || run.value.trashed) return false
  return key === 'failure_skew' || run.value.problems.includes(key)
})
// 실행에 사람 판정을 적을 수 있는지 (만든 실패 · 휴지통은 안 된다)
const canJudge = computed(() => run.value !== null && run.value.source !== 'synthetic' && !run.value.trashed)
// 응답 단계들 (실패 단계로 고를 수 있는 것)
const answerSteps = computed(() =>
  (run.value?.messages ?? []).flatMap((message, index) => (message.role === 'assistant' ? [index] : [])),
)

// 결정 칸
type Option =
  | { kind: 'success' }
  | { kind: 'fail' }
  | { kind: 'follow' }
  | { kind: 'task'; action: TaskAction }
  | { kind: 'later' }
const options = computed<Option[]>(() => {
  if (isTaskCheck.value) {
    const actions = (check.value?.actions ?? []) as TaskAction[]
    return [...actions.map((action) => ({ kind: 'task' as const, action })), { kind: 'later' as const }]
  }
  const follow = run.value?.suggest?.outcome ? [{ kind: 'follow' as const }] : []
  return [{ kind: 'success' as const }, { kind: 'fail' as const }, ...follow, { kind: 'later' as const }]
})

// 채점기를 따를 때 적을 판정 (채점기가 실패로 봤는데 단계를 모르면 따를 수 없다)
const followVerdict = computed<VerdictCreate | null>(() => {
  const suggest = run.value?.suggest
  if (!suggest?.outcome) return null
  if (suggest.outcome === 'success') return { outcome: 'success' }
  if (suggest.step === null) return null
  return { outcome: 'fail', step: suggest.step, failure: suggest.failure ?? 'other' }
})

function optionKey(option: Option): string {
  return option.kind === 'task' ? option.action : option.kind
}

/** 결정 칸이 꺼진 까닭. 켜져 있으면 null. */
function blockedNote(option: Option): string | null {
  if (option.kind === 'later') return null
  if (option.kind === 'task') return task.value?.trashed ? '휴지통' : null
  if (!canJudge.value) return run.value?.source === 'synthetic' ? '만든 실패 · 판정 안 적음' : '휴지통'
  if (option.kind === 'fail' && (pickedStep.value === null || pickedFailure.value === null)) return '단계 · 유형 고르기'
  if (option.kind === 'follow' && !followVerdict.value) return '채점기가 단계를 모름'
  return null
}

function isOptionDisabled(option: Option): boolean {
  if (busy.value) return true
  if (option.kind === 'later') return isQueueEnd.value || !ids.value.length
  return blockedNote(option) !== null
}

function optionName(option: Option): string {
  if (option.kind === 'success') return '성공'
  if (option.kind === 'fail') {
    const parts = ['실패', pickedStep.value !== null ? stepLabel(pickedStep.value) : '', pickedFailure.value ? QUESTION_NAMES[pickedFailure.value] : '']
    return parts.filter(Boolean).join(' · ')
  }
  if (option.kind === 'follow') {
    const verdict = followVerdict.value
    const judge = run.value?.suggest?.judge === 'import' ? '가져온 점수' : '판정 모델'
    if (!verdict) return `${judge}를 따름`
    return verdict.outcome === 'success'
      ? `${judge}를 따름 · 성공`
      : `${judge}를 따름 · 실패 · ${stepLabel(verdict.step ?? null)}`
  }
  if (option.kind === 'task') return TASK_ACTION_WORDS[option.action].name
  return '나중에'
}

watch(datasetId, () => {
  void loadOverview()
  void loadChanges()
}, { immediate: true })
watch([checkKey, datasetId], loadQueue, { immediate: true })
// 에이전트가 데이터를 바꾸면 진단 수 · 결정 기록 · 보고 있는 것을 다시 읽는다.
watch(helperChanged, () => {
  void loadOverview()
  void loadChanges()
  void loadItem()
})
watch(currentId, loadItem)
onMounted(() => window.addEventListener('keydown', onKeydown))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeydown)
  itemController?.abort()
})

async function loadOverview(): Promise<void> {
  try {
    overview.value = await getOverview(datasetId.value)
    loadError.value = null
    // 검사를 고르지 않고 들어오면 가장 급한 검사로
    if (!checkKey.value) {
      const first = queueGroups.value.flatMap((group) => group.checks).find((item) => item.count > 0)
      if (first) void router.replace({ query: { ...route.query, check: first.key } })
    }
  } catch (error) {
    if (!overview.value) loadError.value = errorMessage(error)
  }
}

async function loadChanges(): Promise<void> {
  try {
    changes.value = await listChanges(datasetId.value)
  } catch {
    // 기록을 못 읽어도 검토는 할 수 있다.
  }
}

async function loadQueue(): Promise<void> {
  const key = checkKey.value
  ids.value = []
  queueTotal.value = 0
  queueUnit.value = null
  position.value = 0
  decided.value = new Map()
  run.value = null
  task.value = null
  if (!key) return
  queueLoading.value = true
  try {
    const queue = await getReviewQueue(datasetId.value, key)
    if (key !== checkKey.value) return
    queueUnit.value = queue.unit
    ids.value = queue.ids
    queueTotal.value = queue.total
  } catch (error) {
    itemError.value = errorMessage(error)
  } finally {
    queueLoading.value = false
  }
}

async function loadItem(): Promise<void> {
  itemController?.abort()
  const id = currentId.value
  itemError.value = null
  if (id === null) {
    run.value = null
    task.value = null
    return
  }
  const controller = new AbortController()
  itemController = controller
  try {
    if (isTaskCheck.value) {
      const read = await getTask(id, controller.signal)
      if (id === currentId.value) task.value = read
    } else {
      const read = await getRun(id, controller.signal)
      if (id !== currentId.value) return
      run.value = read
      // 처음 고른 단계: 사람 정답의 틀린 단계 → 채점기가 처음 '아니오'로 본 단계
      pickedStep.value = read.gold?.step ?? read.suggest?.step ?? null
      pickedFailure.value = read.gold?.failure ?? read.suggest?.failure ?? null
    }
  } catch (error) {
    if (isAbortError(error)) return
    itemError.value = errorMessage(error)
  }
}

/** 결정한 뒤: 진단 수 · 머리 · 사이드바를 다시 읽는다. */
async function afterChange(): Promise<void> {
  await Promise.all([loadOverview(), refreshDataset()])
}

function goTo(index: number): void {
  position.value = Math.max(0, Math.min(index, ids.value.length))
}

function next(): void {
  goTo(position.value + 1)
}

function prev(): void {
  goTo(position.value - 1)
}

function selectCheck(key: CheckKey): void {
  void router.replace({ query: { ...route.query, check: key } })
}

/** 받은 결정 기록을 적고 다음으로 넘어간다. */
function recordDecision(id: number, change: ChangeRead): void {
  decided.value = new Map(decided.value).set(id, change)
  changes.value = [change, ...changes.value].slice(0, CHANGE_LOG_MAX)
  if (checkKey.value) doneCounts[checkKey.value] = (doneCounts[checkKey.value] ?? 0) + 1
  next()
  void afterChange()
}

/** 사람 판정 하나. 바로 반영하고 다음 실행으로 넘어간다. */
async function judge(verdict: VerdictCreate): Promise<void> {
  const id = currentId.value
  if (id === null || busy.value || !canJudge.value) return
  busy.value = true
  try {
    const read = await decideRun(id, { ...verdict, check: checkKey.value })
    if (id === currentId.value) run.value = read.run
    recordDecision(id, read.change)
  } catch (error) {
    pushToast({ tone: 'fail', title: '판정', detail: errorMessage(error), actions: [] })
    void loadItem()
  } finally {
    busy.value = false
  }
}

/** 과제 결정 하나. */
async function decide(action: TaskAction): Promise<void> {
  const id = currentId.value
  const key = checkKey.value
  if (id === null || key === null || busy.value) return
  busy.value = true
  try {
    const read = await decideTask(id, { check: key, action })
    if (id === currentId.value) task.value = read.task
    recordDecision(id, read.change)
  } catch (error) {
    pushToast({ tone: 'fail', title: TASK_ACTION_WORDS[action].name, detail: errorMessage(error), actions: [] })
    void loadItem()
  } finally {
    busy.value = false
  }
}

function pick(option: Option): void {
  if (isOptionDisabled(option)) return
  if (option.kind === 'later') next()
  else if (option.kind === 'success') void judge({ outcome: 'success' })
  else if (option.kind === 'fail') void judge({ outcome: 'fail', step: pickedStep.value, failure: pickedFailure.value })
  else if (option.kind === 'follow' && followVerdict.value) void judge(followVerdict.value)
  else if (option.kind === 'task') void decide(option.action)
}

/** 결정 하나 되돌리기. 이번 큐의 것이면 그 자리로 돌아가 다시 보인다. */
async function undo(change: ChangeRead): Promise<void> {
  if (busy.value) return
  busy.value = true
  try {
    await undoChange(change.id)
    changes.value = changes.value.filter((item) => item.id !== change.id)
    const itemId = (isTaskCheck.value ? change.task_id : change.run_id) ?? -1
    if (decided.value.get(itemId)?.id === change.id) {
      const nextDecided = new Map(decided.value)
      nextDecided.delete(itemId)
      decided.value = nextDecided
    }
    const key = change.check_key
    if (key && doneCounts[key]) doneCounts[key] = doneCounts[key]! - 1
    const index = ids.value.indexOf(itemId)
    if (index >= 0 && key === checkKey.value) {
      goTo(index)
      void loadItem()
    }
    void afterChange()
  } catch (error) {
    pushToast({ tone: 'fail', title: '되돌리기', detail: errorMessage(error), actions: [] })
    void loadChanges()
  } finally {
    busy.value = false
  }
}

/** 1~n 결정 · ← → 앞뒤 · Z 되돌리기. 입력 칸 · 수정 키와 함께면 받지 않는다. */
function onKeydown(event: KeyboardEvent): void {
  if (event.metaKey || event.ctrlKey || event.altKey) return
  const target = event.target as HTMLElement | null
  if (target?.closest('input, textarea, select, [contenteditable="true"], [role="dialog"]')) return
  const number = Number(event.key)
  const isOptionKey = /^[1-9]$/.test(event.key) && number <= options.value.length
  if (isOptionKey) {
    event.preventDefault()
    pick(options.value[number - 1])
  } else if (event.key === 'ArrowLeft') {
    event.preventDefault()
    prev()
  } else if (event.key === 'ArrowRight') {
    event.preventDefault()
    next()
  } else if (event.key.toLowerCase() === 'z' && changes.value[0]) {
    event.preventDefault()
    void undo(changes.value[0])
  }
}

// 다음 검사: 목록에서 지금 검사 다음으로 문제가 남은 것
const nextCheck = computed(() => {
  const all = queueGroups.value.flatMap((group) => group.checks).filter((item) => item.count > 0)
  const index = all.findIndex((item) => item.key === checkKey.value)
  return all[index + 1] ?? all.find((item) => item.key !== checkKey.value) ?? null
})

function changeItemId(change: ChangeRead): string {
  return change.run_id !== null ? `실행 #${change.run_id}` : change.task_id !== null ? `과제 #${change.task_id}` : '—'
}
</script>

<template>
  <div class="@container max-w-[1480px] space-y-3 px-6 py-5 xl:px-8" data-review>
    <div class="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <Button variant="quiet" size="sm" as-child>
        <RouterLink :to="{ name: 'evaluation-diagnosis', params: { datasetId } }" data-action="back-diagnosis"><ArrowLeft />진단</RouterLink>
      </Button>
      <h2 class="text-[15px] font-semibold">검토</h2>
      <span class="text-ui text-muted-foreground">
        고칠 것 <b class="font-semibold text-foreground">{{ fmt(openTotal) }}</b>건
        · 끝 <b class="font-semibold text-foreground" data-done-total>{{ fmt(doneTotal) }}</b>
      </span>
    </div>

    <section v-if="loadError" class="card flex h-28 items-center justify-center gap-3 text-ui" aria-label="검토 오류">
      <TriangleAlert class="size-4 text-danger" />
      <span class="font-semibold text-danger-ink">오류</span>
      <span class="text-muted-foreground">{{ loadError }}</span>
      <Button variant="outline" size="sm" @click="loadOverview">다시 불러오기</Button>
    </section>

    <div v-else class="grid items-start gap-3.5 @min-[70rem]:grid-cols-[15rem_minmax(0,1fr)_19.5rem]">
      <!-- 왼쪽: 고칠 것 -->
      <section class="card order-3 overflow-hidden @min-[70rem]:order-none" aria-label="고칠 것" data-queue-list>
        <template v-if="overview">
          <template v-for="group in queueGroups" :key="group.stage">
            <div class="caps px-3 pt-2.5 pb-1">{{ STAGE_NAMES[group.stage] }}</div>
            <button
              v-for="item in group.checks"
              :key="item.key"
              type="button"
              class="grid w-full grid-cols-[1.25rem_minmax(0,1fr)_auto] items-center gap-2 border-b px-3 py-[9px] text-left text-[13px] last:border-b-0 hover:bg-muted/60"
              :class="item.key === checkKey ? 'bg-accent hover:bg-accent' : ''"
              :aria-current="item.key === checkKey ? 'true' : undefined"
              :data-queue-check="item.key"
              @click="selectCheck(item.key)"
            >
              <component :is="checkWords(item.key).icon" class="size-[15px] text-muted-foreground" />
              <b class="truncate font-semibold" :class="item.key === checkKey ? 'text-accent-foreground' : ''">{{ checkWords(item.key).name }}</b>
              <span class="whitespace-nowrap">
                <span class="font-[650] tabular-nums" :class="item.count ? GRADES[item.grade].textClass : 'text-subtle-foreground'">{{ fmt(item.count) }}</span>
                <span v-if="doneCounts[item.key]" class="text-meta font-medium text-subtle-foreground"> · 끝 {{ doneCounts[item.key] }}</span>
              </span>
            </button>
            <div v-if="!group.checks.length" class="px-3 pb-2 text-meta text-subtle-foreground">없음</div>
          </template>
          <div class="caps px-3 pt-2.5 pb-1">기다림</div>
          <div
            v-for="row in waitingRows"
            :key="row.key"
            class="grid grid-cols-[1.25rem_minmax(0,1fr)_auto] items-center gap-2 border-b px-3 py-[9px] text-[13px] opacity-60 last:border-b-0"
            :data-queue-pending="row.key"
          >
            <component :is="checkWords(row.key).icon" class="size-[15px] text-muted-foreground" />
            <b class="truncate font-semibold">{{ checkWords(row.key).name }}</b>
            <span class="text-meta text-subtle-foreground">{{ row.reason }}</span>
          </div>
          <div v-if="!waitingRows.length" class="px-3 pb-2 text-meta text-subtle-foreground">없음</div>
        </template>
        <div v-else class="space-y-2 p-3"><Skeleton v-for="index in 5" :key="index" class="h-5 w-full" /></div>
      </section>

      <!-- 가운데: 실행 · 과제 한 건 -->
      <section class="card overflow-hidden" :aria-label="isTaskCheck ? '과제' : '실행'" data-review-item>
        <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-1.5 pr-2 pl-[18px]">
          <h2 v-if="checkKey" class="inline-flex items-center gap-2 text-body font-semibold">
            <component :is="checkWords(checkKey).icon" class="size-4 text-muted-foreground" />{{ checkWords(checkKey).name }}
          </h2>
          <span v-if="ids.length && !isQueueEnd" class="flex flex-wrap items-center gap-x-1.5 text-meta text-muted-foreground">
            <span><b class="font-semibold text-foreground" data-position>{{ position + 1 }}</b> / {{ fmt(ids.length) }}</span>
            <template v-if="queueTotal > ids.length"><span class="text-border-strong">·</span>전체 {{ fmt(queueTotal) }}</template>
            <template v-if="run && !isTaskCheck">
              <span class="text-border-strong">·</span><span class="font-mono">과제 #{{ run.task_id }}</span>
              <span class="text-border-strong">·</span><span class="font-mono">실행 #{{ run.id }}</span>
              <span class="text-border-strong">·</span>{{ SOURCE_WORDS[run.source] ?? run.source }}
              <span class="text-border-strong">·</span>메시지 {{ run.messages.length }}
            </template>
            <template v-else-if="task">
              <span class="text-border-strong">·</span><span class="font-mono">과제 #{{ task.id }}</span>
              <span class="text-border-strong">·</span>실행 {{ task.runs.length }}
            </template>
          </span>
          <span class="ml-auto flex gap-1">
            <Button type="button" variant="quiet" size="icon-sm" aria-label="앞 것" :disabled="position <= 0" @click="prev"><ArrowLeft /></Button>
            <Button type="button" variant="quiet" size="icon-sm" aria-label="다음 것" :disabled="isQueueEnd || !ids.length" @click="next"><ArrowRight /></Button>
          </span>
        </div>
        <div class="h-1 bg-muted" aria-hidden="true">
          <div class="h-full bg-primary transition-[width]" :style="{ width: `${ids.length ? (decidedInQueue / ids.length) * 100 : 0}%` }" />
        </div>

        <div v-if="queueLoading" class="space-y-3 px-[18px] py-4">
          <Skeleton class="h-4 w-2/3" />
          <Skeleton class="h-4 w-full" />
          <Skeleton class="h-4 w-5/6" />
        </div>
        <div v-else-if="!checkKey || !ids.length" class="flex h-40 flex-col items-center justify-center gap-3 text-ui" data-review-empty>
          <span class="inline-flex items-center gap-2 font-semibold text-success-ink"><CircleCheck class="size-4 text-success" />남은 것 없음</span>
          <Button v-if="nextCheck" variant="outline" size="sm" @click="selectCheck(nextCheck.key)">
            {{ checkWords(nextCheck.key).name }} {{ fmt(nextCheck.count) }}<ArrowRight />
          </Button>
        </div>
        <div v-else-if="isQueueEnd" class="flex h-40 flex-col items-center justify-center gap-3 text-ui" data-review-end>
          <span class="inline-flex items-center gap-2 font-semibold"><CircleCheck class="size-4 text-success" />끝 · 결정 {{ fmt(decidedInQueue) }} / {{ fmt(ids.length) }}</span>
          <span class="flex gap-2">
            <Button variant="outline" size="sm" @click="goTo(0)"><ArrowLeft />처음으로</Button>
            <Button v-if="nextCheck" size="sm" @click="selectCheck(nextCheck.key)">{{ checkWords(nextCheck.key).name }} {{ fmt(nextCheck.count) }}<ArrowRight /></Button>
          </span>
        </div>
        <div v-else-if="itemError" class="flex h-28 items-center justify-center gap-2 text-ui">
          <TriangleAlert class="size-4 text-danger" />
          <span class="text-muted-foreground">{{ itemError }}</span>
          <Button variant="outline" size="sm" @click="loadItem">다시 불러오기</Button>
        </div>

        <template v-else-if="!isTaskCheck && run">
          <div
            v-if="decision || !isOpenHere"
            class="flex flex-wrap items-center gap-2 border-b bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] px-[18px] py-2 text-ui"
            data-review-decided
          >
            <template v-if="decision">
              <CircleCheck class="size-4 text-success" />
              <b class="font-semibold">결정 · {{ CHANGE_DONE_WORDS[decision.action] ?? decision.action }}</b>
              <WhoTag who="human" />
              <Button type="button" variant="outline" size="xs" class="ml-auto" :disabled="busy" @click="undo(decision)"><Undo2 />되돌리기</Button>
            </template>
            <template v-else>
              <Clock class="size-4 text-muted-foreground" />
              <b class="font-semibold text-muted-foreground">{{ run.trashed ? '휴지통' : '문제 없음' }}</b>
            </template>
          </div>
          <div class="border-b px-[18px] py-2.5" data-review-task>
            <div class="caps mb-0.5">과제</div>
            <div class="text-[13.5px] leading-[1.6] break-words">{{ run.task_text }}</div>
          </div>
          <div class="px-2 pt-1 pb-2">
            <RunView :run="run" :selected="pickedStep" :selectable="canJudge" @select="pickedStep = $event" />
          </div>
        </template>

        <template v-else-if="isTaskCheck && task">
          <div
            v-if="decision || !isOpenHere"
            class="flex flex-wrap items-center gap-2 border-b bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] px-[18px] py-2 text-ui"
            data-review-decided
          >
            <template v-if="decision">
              <CircleCheck class="size-4 text-success" />
              <b class="font-semibold">결정 · {{ CHANGE_DONE_WORDS[decision.action] ?? decision.action }}</b>
              <Button type="button" variant="outline" size="xs" class="ml-auto" :disabled="busy" @click="undo(decision)"><Undo2 />되돌리기</Button>
            </template>
            <template v-else>
              <Clock class="size-4 text-muted-foreground" />
              <b class="font-semibold text-muted-foreground">{{ task.trashed ? '휴지통' : '문제 없음' }}</b>
            </template>
          </div>
          <div class="space-y-4 px-[18px] py-3.5">
            <div>
              <div class="caps mb-0.5">과제<span v-if="task.task_key" class="ml-1.5 font-mono normal-case">{{ task.task_key }}</span></div>
              <div class="text-[13.5px] leading-[1.6] break-words" data-task-text>{{ task.text }}</div>
            </div>
            <div v-if="task.contamination" data-task-contamination>
              <div class="caps mb-0.5 flex items-center gap-2">
                겹친 학습 글
                <span class="normal-case">{{ METHOD_WORDS[task.contamination.method] ?? task.contamination.method }}</span>
                <span v-if="task.contamination.coverage !== null" class="normal-case">겹침 {{ percent(task.contamination.coverage, 0) }}</span>
                <span v-if="task.contamination.similarity !== null" class="normal-case">유사도 {{ task.contamination.similarity.toFixed(2) }}</span>
              </div>
              <div class="rounded-lg bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-3 py-2 text-[13px] leading-[1.6] break-words">
                {{ task.contamination.text }}
              </div>
            </div>
            <div v-if="task.partners.length" data-task-partners>
              <div class="caps mb-1">같은 과제</div>
              <div v-for="partner in task.partners" :key="partner.task_id" class="grid grid-cols-[3.5rem_3rem_minmax(0,1fr)] items-center gap-2 py-0.5 text-meta">
                <span class="font-mono text-muted-foreground">#{{ partner.task_id }}</span>
                <span class="font-semibold tabular-nums">{{ partner.similarity === null ? '같음' : partner.similarity.toFixed(2) }}</span>
                <span class="truncate" :class="partner.trashed ? 'text-subtle-foreground line-through' : ''" :title="partner.text">{{ partner.text }}</span>
              </div>
            </div>
            <div data-task-runs>
              <div class="caps mb-1">실행</div>
              <div v-for="item in task.runs" :key="item.id" class="grid grid-cols-[4rem_5rem_5rem_minmax(0,1fr)] items-center gap-2 py-0.5 text-meta">
                <span class="font-mono text-muted-foreground">#{{ item.id }}</span>
                <span :class="item.gold === 'fail' ? 'font-semibold text-danger-ink' : item.gold ? 'font-semibold text-success-ink' : 'text-subtle-foreground'">
                  {{ item.gold ? `사람 ${CHOICE_WORDS[item.gold]}` : '판정 전' }}
                </span>
                <span class="text-muted-foreground">{{ item.judge ? `채점기 ${CHOICE_WORDS[item.judge]}` : '—' }}</span>
                <span class="text-subtle-foreground">{{ SOURCE_WORDS[item.source] ?? item.source }}</span>
              </div>
            </div>
          </div>
        </template>
        <div v-else class="space-y-3 px-[18px] py-4">
          <Skeleton class="h-4 w-2/3" />
          <Skeleton class="h-4 w-full" />
        </div>
      </section>

      <!-- 오른쪽: 결정 · 판정 · 결정 기록 -->
      <div class="grid gap-3.5 @min-[70rem]:sticky @min-[70rem]:top-16">
        <section class="card p-3.5" aria-label="결정" data-decide>
          <div class="caps mb-2">결정</div>
          <template v-if="!isTaskCheck && run && canJudge">
            <div class="mb-2.5 grid gap-1.5" data-fail-pick>
              <div class="flex flex-wrap items-center gap-1 text-meta text-muted-foreground">
                틀린 단계
                <button
                  v-for="stepIndex in answerSteps"
                  :key="stepIndex"
                  type="button"
                  class="inline-flex h-[22px] min-w-[22px] items-center justify-center rounded-md px-1 font-mono text-[11.5px] font-semibold shadow-[inset_0_0_0_1px_var(--border-strong)]"
                  :class="pickedStep === stepIndex ? 'bg-primary text-primary-foreground shadow-none' : 'hover:bg-muted'"
                  :aria-pressed="pickedStep === stepIndex"
                  :data-pick-step="stepIndex"
                  @click="pickedStep = stepIndex"
                >{{ stepIndex + 1 }}</button>
              </div>
              <div class="flex flex-wrap items-center gap-1 text-meta text-muted-foreground">
                유형
                <button
                  v-for="failure in FAILURE_KEYS"
                  :key="failure"
                  type="button"
                  class="inline-flex h-[22px] items-center rounded-md px-1.5 text-[11.5px] font-semibold shadow-[inset_0_0_0_1px_var(--border-strong)]"
                  :class="pickedFailure === failure ? 'bg-primary text-primary-foreground shadow-none' : 'text-foreground hover:bg-muted'"
                  :aria-pressed="pickedFailure === failure"
                  :data-pick-failure="failure"
                  @click="pickedFailure = failure"
                >{{ QUESTION_NAMES[failure] }}</button>
              </div>
            </div>
          </template>
          <div class="grid gap-2">
            <button
              v-for="(option, index) in options"
              :key="optionKey(option)"
              type="button"
              class="grid grid-cols-[1.625rem_minmax(0,1fr)] items-start gap-2 rounded-[10px] border bg-card px-3 py-2.5 text-left text-[13px] transition-shadow hover:border-border-strong disabled:cursor-default disabled:opacity-45"
              :disabled="isOptionDisabled(option)"
              :data-option="optionKey(option)"
              @click="pick(option)"
            >
              <span class="grid size-[22px] place-items-center rounded-md bg-muted text-meta font-bold">
                <LoaderCircle v-if="busy && option.kind !== 'later'" class="size-3 animate-spin" />
                <template v-else>{{ index + 1 }}</template>
              </span>
              <span class="min-w-0">
                <span class="flex flex-wrap items-center gap-1.5">
                  <b v-if="option.kind === 'later'" class="inline-flex items-center gap-1 font-semibold"><SkipForward class="size-3.5" />나중에</b>
                  <template v-else>
                    <b class="font-semibold" :class="option.kind === 'success' ? 'text-success-ink' : option.kind === 'fail' ? 'text-danger-ink' : ''">{{ optionName(option) }}</b>
                    <WhoTag :who="option.kind === 'task' ? TASK_ACTION_WORDS[option.action].who : option.kind === 'follow' ? 'decision_model' : 'human'" />
                  </template>
                </span>
                <small class="mt-0.5 block text-meta text-muted-foreground">
                  <template v-if="blockedNote(option)">{{ blockedNote(option) }}</template>
                  <template v-else-if="option.kind === 'task'">{{ TASK_ACTION_WORDS[option.action].note }}</template>
                  <template v-else-if="option.kind === 'success'">사람 정답 · 과제 끝까지 맞음</template>
                  <template v-else-if="option.kind === 'fail'">사람 정답 · 고른 단계에서 처음 틀림</template>
                  <template v-else-if="option.kind === 'follow'">채점기가 본 결과를 사람 정답으로</template>
                  <template v-else>건너뛰고 다음</template>
                </small>
              </span>
            </button>
          </div>
          <div class="mt-2.5 text-meta text-muted-foreground">
            <span class="kbd">1</span>~<span class="kbd">{{ options.length }}</span> 결정 · <span class="kbd">←</span><span class="kbd">→</span> 앞뒤
            · <span class="kbd">Z</span> 되돌리기
          </div>
        </section>

        <section v-if="!isTaskCheck && run" class="card p-3.5" aria-label="판정">
          <div class="caps mb-2">이 실행</div>
          <RunVerdicts :run="run" />
        </section>

        <section class="card p-3.5" aria-label="결정 기록" data-change-log>
          <div class="caps mb-1.5 flex items-center">결정 기록<span class="ml-auto normal-case">{{ changes.length ? fmt(changes.length) : '' }}</span></div>
          <div v-if="changes.length" class="grid max-h-72 overflow-auto text-[12.5px]">
            <div v-for="change in changes" :key="change.id" class="grid grid-cols-[5.5rem_minmax(0,1fr)_auto] items-center gap-1.5 border-b py-1.5 last:border-b-0" :data-change="change.id">
              <span class="truncate font-mono text-muted-foreground tabular-nums">{{ changeItemId(change) }}</span>
              <span class="flex min-w-0 items-center gap-1.5">
                <span class="truncate">{{ change.check_key ? checkWords(change.check_key).name : '판정' }} · {{ CHANGE_DONE_WORDS[change.action] ?? change.action }}</span>
                <span class="shrink-0 text-meta text-subtle-foreground">{{ clockText(change.created_at) }}</span>
              </span>
              <Button type="button" variant="quiet" size="icon-sm" aria-label="되돌리기" :disabled="busy" @click="undo(change)"><Undo2 /></Button>
            </div>
          </div>
          <div v-else class="py-1 text-meta text-subtle-foreground">없음</div>
        </section>
      </div>
    </div>
  </div>
</template>
