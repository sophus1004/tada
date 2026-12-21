<!--
  데이터 탭 (#/evaluation/<id>/data): 데이터셋의 실행을 한 쪽에 50건씩 본다(생성 데이터 탭과 같은 틀).
    거르기 줄   과제 검색 · 문제 · 출처 · 상태 (DataToolbar)
    표          건수 · 실행 표(RunTable: 과제 · 단계 · 사람 정답 · 채점기 · 문제 · 번호) · 쪽 넘기기
    패널        줄을 누르면 오른쪽에 실행 상세(RunPanel). J/K로 이 쪽의 다음·이전 줄, Esc로 닫는다.
                패널에서 과제를 빼거나 되살리면 이 쪽 · 머리 건수 · 연 실행을 다시 읽는다.
  거르기 · 쪽 · 연 실행은 모두 주소 뒤 ?에 있다(data/filters.ts). 주소가 바뀌면 그 쪽 하나만 새로 읽고,
  앞의 요청이 아직 돌고 있으면 끊는다. 문제 아이콘의 색(등급)은 진단(GET …/overview)을 한 번 읽어 쓴다.
  패널은 DatasetLayout의 오른쪽 자리(#dataset-side)에 그려서, 데이터셋 머리 옆까지 세로로 꽉 차게 한다.
-->
<script setup lang="ts">
import { ChevronLeft, ChevronRight } from '@lucide/vue'
import { useElementSize, useEventListener } from '@vueuse/core'
import { computed, nextTick, onBeforeUnmount, ref, useTemplateRef, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { helperChanged } from '@/system/helper/helperSignals'
import { fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { remPx } from '@/system/layout/rem'
import { Button } from '@/system/ui/button'
import { Skeleton } from '@/system/ui/skeleton'

import { getOverview, getRun, listRuns } from '@/modules/evaluation/api'
import DataToolbar from '@/modules/evaluation/data/DataToolbar.vue'
import {
  hasFilters,
  NO_FILTERS,
  PAGE_SIZE,
  readDataQuery,
  toRunQuery,
  writeDataQuery,
  type DataFilters,
  type DataQuery,
} from '@/modules/evaluation/data/filters'
import RunPanel from '@/modules/evaluation/data/RunPanel.vue'
import RunTable from '@/modules/evaluation/data/RunTable.vue'
import { useDatasetRefresh } from '@/modules/evaluation/datasetRefresh'
import type { CheckKey, DatasetRead, Grade, RunListItemRead, RunPageRead, RunRead } from '@/modules/evaluation/types'

const props = defineProps<{
  // 머리(DatasetLayout)가 읽은 데이터셋. 상태별 건수를 거르기 줄에 쓴다.
  dataset: DatasetRead
}>()

// 쪽을 넘길 때 표 윗부분이 상단 바(52px) 밑에서 조금 떨어져 보이게 하는 여백
const PAGE_SCROLL_OFFSET = 64

// 표가 놓인 칸이 이 폭(rem)보다 좁으면(에이전트 창을 옆에 둘 때) 상세 패널을 연 때와 같은 좁은 표를 쓴다.
const NARROW_TABLE_REM = 51.25

const route = useRoute()
const router = useRouter()
const refreshDataset = useDatasetRefresh()

const tabRoot = useTemplateRef<HTMLElement>('tabRoot')
const { width: tabWidth } = useElementSize(tabRoot)
const isCramped = computed(() => tabWidth.value > 0 && tabWidth.value < NARROW_TABLE_REM * remPx())

const toolbar = ref<InstanceType<typeof DataToolbar> | null>(null)
const card = ref<HTMLElement | null>(null)

const datasetId = computed(() => Number(route.params.datasetId))
const current = computed(() => readDataQuery(route.query))

// 검사마다 등급 (문제 아이콘 · 칠하는 색). 못 읽으면 모두 주의 색
const grades = ref<Partial<Record<CheckKey, Grade>>>({})

// ---------- 목록 한 쪽 ----------

// 읽은 쪽. 아직 없으면 null (회색 줄을 보인다)
const result = ref<RunPageRead | null>(null)
const loading = ref(false)
const loadError = ref<string | null>(null)
let listController: AbortController | null = null

// 목록 요청이 바뀌는 값만 모은 열쇠. 연 대화만 바뀌면 다시 읽지 않는다.
const requestKey = computed(() => JSON.stringify([datasetId.value, toRunQuery(current.value)]))

const rows = computed(() => result.value?.items ?? null)
const total = computed(() => result.value?.total ?? 0)
const canClear = computed(() => hasFilters(current.value) || current.value.page > 1)
const firstNumber = computed(() => (current.value.page - 1) * PAGE_SIZE + 1)
const lastNumber = computed(() => firstNumber.value + (rows.value?.length ?? 0) - 1)
const hasNextPage = computed(() => current.value.page * PAGE_SIZE < total.value)

watch(requestKey, loadRuns, { immediate: true })
// 에이전트가 데이터를 바꾸면 이 쪽을 다시 읽는다.
watch(helperChanged, loadRuns)
watch(datasetId, loadGrades, { immediate: true })
// 머리가 다시 읽히면(검토 · 휴지통에서 바꿈) 등급도 맞춘다.
watch(() => props.dataset.updated_at, loadGrades)

async function loadGrades(): Promise<void> {
  try {
    const overview = await getOverview(datasetId.value)
    grades.value = Object.fromEntries(overview.checks.map((check) => [check.key, check.grade]))
  } catch {
    // 색만 못 맞춘다. 표는 그대로 보인다.
  }
}

async function loadRuns(): Promise<void> {
  listController?.abort()
  const controller = new AbortController()
  listController = controller
  loading.value = true
  loadError.value = null
  try {
    result.value = await listRuns(datasetId.value, toRunQuery(current.value), controller.signal)
  } catch (error) {
    if (isAbortError(error)) return
    result.value = null
    loadError.value = errorMessage(error)
  } finally {
    // 끊긴 요청이면 새 요청이 돌고 있으므로 loading을 그대로 둔다.
    if (!controller.signal.aborted) loading.value = false
  }
}

// ---------- 주소 바꾸기 ----------

/** 거르기를 바꾼다. 결과가 달라지므로 첫 쪽으로 간다. 뒤로 가기로 돌아올 수 있게 기록을 남긴다. */
function changeFilters(patch: Partial<DataFilters>): void {
  void router.push({ query: writeDataQuery({ ...current.value, ...patch, page: 1 }) })
}

function clearFilters(): void {
  changeFilters({ ...NO_FILTERS })
}

async function goToPage(page: number): Promise<void> {
  await router.push({ query: writeDataQuery({ ...current.value, page }) })
  // 아래쪽의 [다음]을 눌렀으면 새 쪽을 위에서부터 보이게 표 머리로 올린다.
  const top = card.value?.getBoundingClientRect().top ?? 0
  if (top < 0) window.scrollTo({ top: window.scrollY + top - PAGE_SCROLL_OFFSET })
}

// 실행을 열고 닫는 것은 기록을 남기지 않는다(J/K로 옮길 때마다 뒤로 가기가 쌓이지 않게).
function setOpenId(runId: number | null): void {
  const next: DataQuery = { ...current.value, runId }
  void router.replace({ query: writeDataQuery(next) })
}

// ---------- 오른쪽 패널 ----------

// 패널에 보일 실행. 목록 줄에는 메시지가 없어 번호로 따로 읽는다.
const openRun = ref<RunRead | null>(null)
const openMissing = ref(false)
let lookupController: AbortController | null = null

const openIndex = computed(() => rows.value?.findIndex((item) => item.id === current.value.runId) ?? -1)
const canPrev = computed(() => openIndex.value > 0)
const canNext = computed(() => rows.value !== null && openIndex.value < rows.value.length - 1)

watch(() => current.value.runId, lookUpRun, { immediate: true })
onBeforeUnmount(() => {
  listController?.abort()
  lookupController?.abort()
})

// 연 실행을 번호로 읽는다. 다른 데이터셋의 번호면 없는 실행이다.
async function lookUpRun(): Promise<void> {
  const runId = current.value.runId
  lookupController?.abort()
  openMissing.value = false
  if (runId === null) {
    openRun.value = null
    return
  }
  const controller = new AbortController()
  lookupController = controller
  if (openRun.value?.id !== runId) openRun.value = null
  try {
    const found = await getRun(runId, controller.signal)
    if (found.dataset_id === datasetId.value) openRun.value = found
    else openMissing.value = true
  } catch (error) {
    if (!isAbortError(error)) openMissing.value = true
  }
}

function open(run: RunListItemRead): void {
  setOpenId(run.id)
}

/** 패널에서 과제를 뺐거나 되살렸다: 이 쪽 · 머리 건수 · 연 실행을 다시 읽는다. */
async function onRunChanged(): Promise<void> {
  void refreshDataset()
  void loadGrades()
  await Promise.all([loadRuns(), lookUpRun()])
}

function close(): void {
  setOpenId(null)
}

// J/K: 이 쪽 안에서 다음·이전 줄을 연다. 아무것도 안 열려 있으면 첫 줄부터.
function step(delta: number): void {
  const list = rows.value
  if (!list?.length) return
  const index = openIndex.value
  const nextIndex = index === -1 ? 0 : Math.min(Math.max(index + delta, 0), list.length - 1)
  const run = list[nextIndex]
  open(run)
  void nextTick(() => {
    const row = document.querySelector(`[data-run-id="${run.id}"]`)
    row?.scrollIntoView({ block: 'nearest' })
  })
}

// ---------- 글쇠 ----------

// 글자를 치는 칸이나 펼친 목록·대화상자 안에서는 글쇠를 가로채지 않는다.
function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return target.closest('input, textarea, select, [contenteditable="true"], [role="menu"], [role="dialog"]') !== null
}

// 한글 자판에서도 되도록 글쇠 위치(code)로 가린다. J = ㅓ, K = ㅏ
useEventListener(window, 'keydown', (event: KeyboardEvent) => {
  const hasModifier = event.metaKey || event.ctrlKey || event.altKey
  if (event.defaultPrevented || hasModifier || isTypingTarget(event.target)) return
  if (event.code === 'KeyJ') step(1)
  else if (event.code === 'KeyK') step(-1)
  else if (event.key === 'Escape' && current.value.runId !== null) close()
  else if (event.key === '/') {
    event.preventDefault()
    toolbar.value?.focusSearch()
  }
})
</script>

<template>
  <div ref="tabRoot" class="px-6 py-5 xl:px-8">
    <DataToolbar ref="toolbar" :filters="current" :dataset="dataset" @change="changeFilters" />

    <div ref="card" class="card data-results mt-3 overflow-clip">
      <div class="flex h-11 items-center gap-2 border-b px-4">
        <Skeleton v-if="!result && !loadError" class="h-5 w-24" />
        <template v-else-if="result">
          <b class="text-title font-semibold">{{ fmt(total) }}건</b>
          <span v-if="!hasFilters(current)" class="text-ui text-muted-foreground">원본 전체</span>
        </template>
        <div v-if="rows?.length && total > PAGE_SIZE" class="ml-auto flex items-center gap-0.5 text-ui text-muted-foreground">
          <span class="mr-1.5">{{ fmt(firstNumber) }}–{{ fmt(lastNumber) }}</span>
          <Button variant="quiet" size="icon-sm" :disabled="current.page <= 1" aria-label="이전 쪽" @click="goToPage(current.page - 1)">
            <ChevronLeft />
          </Button>
          <Button variant="quiet" size="icon-sm" :disabled="!hasNextPage" aria-label="다음 쪽" @click="goToPage(current.page + 1)">
            <ChevronRight />
          </Button>
        </div>
      </div>

      <RunTable
        :rows="rows"
        :loading="loading"
        :error="loadError"
        :open-id="current.runId"
        :narrow="current.runId !== null || isCramped"
        :can-clear="canClear"
        :grades="grades"
        @open="open"
        @clear="clearFilters"
        @retry="loadRuns"
      />

      <div v-if="result && total > 0" class="flex h-11 items-center gap-3 border-t bg-muted/30 px-4 text-ui text-muted-foreground">
        <span v-if="rows?.length">{{ fmt(firstNumber) }}–{{ fmt(lastNumber) }} / 전체 {{ fmt(total) }}</span>
        <span v-else>— / 전체 {{ fmt(total) }}</span>
        <span v-if="current.runId === null" class="ml-3 hidden items-center gap-1.5 xl:inline-flex">
          <span class="kbd">J</span><span class="kbd">K</span>이동
          <span class="ml-2 kbd">/</span>검색
        </span>
        <div class="ml-auto flex items-center gap-1">
          <Button variant="quiet" size="xs" :disabled="current.page <= 1" aria-label="이전 쪽" @click="goToPage(current.page - 1)">
            <ChevronLeft />이전
          </Button>
          <span class="text-subtle-foreground">·</span>
          <Button variant="quiet" size="xs" :disabled="!hasNextPage" aria-label="다음 쪽" @click="goToPage(current.page + 1)">
            다음<ChevronRight />
          </Button>
        </div>
      </div>
    </div>
  </div>

  <Teleport defer to="#dataset-side">
    <RunPanel
      v-if="current.runId !== null"
      :dataset-id="datasetId"
      :run-id="current.runId"
      :run="openRun"
      :missing="openMissing"
      :can-prev="canPrev"
      :can-next="canNext"
      :grades="grades"
      @close="close"
      @step="step"
      @changed="onRunChanged"
    />
  </Teleport>
</template>
