<!--
  코퍼스 탭 (#/retrieval/<id>/corpus): 코퍼스를 세 층(원문 → 조각 → 같은 글)으로 본다.
    요약     원문(정한 방법별) · 문서(원문당 조각) · 같은 글 묶음(접으면 남는 문서) · 원문 속성 칸, 아래 줄에 정답 모양 칩.
             칩을 누르면 그 모양의 질의 목록을 연다.
    목록     [원문 | 질의] · 검색 · 거르기(원문: 정한 방법 · 정렬, 질의: 정답 모양) · 쪽 넘기기. 줄을 누르면 그림에 그린다.
    그림     고른 원문 · 질의 둘레만 그린다(corpus/CorpusGraph). 데이터가 늘어도 그림 크기는 고른 것에 묶인다.
             고른 것이 없으면 목록의 첫 줄을 그린다. 원문 그림 아래에는 그 원문의 정답 질의.
    패널     그림의 조각 · 같은 글을 누르면 문서 패널, [질의 열기]는 질의 패널(#dataset-side).
             문서 패널의 J/K · 위아래는 그림의 조각 차례대로 넘긴다. 연 조각은 그림에서 고리로 보인다.
  넓으면 목록 | 그림을 나란히 두고 그림 카드를 화면에 붙인다. 놓인 칸이 56rem보다 좁으면 그림 → 목록으로 쌓는다.
  목록 · 거르기 · 고른 것 · 패널은 모두 주소 뒤 ?에 있다(corpus/state.ts).
-->
<script setup lang="ts">
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Check,
  GitFork,
  MessageCircleQuestion,
  Search,
  SearchX,
  TriangleAlert,
  X,
} from '@lucide/vue'
import { useEventListener, watchDebounced } from '@vueuse/core'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import FilterToken from '@/system/data/FilterToken.vue'
import { fmt } from '@/system/format'
import { helperChanged } from '@/system/helper/helperSignals'
import { errorMessage, isAbortError } from '@/system/http'
import { Button } from '@/system/ui/button'
import { DropdownMenuItem, DropdownMenuLabel } from '@/system/ui/dropdown-menu'
import { Segmented } from '@/system/ui/segmented'
import { Skeleton } from '@/system/ui/skeleton'

import {
  getOriginGraph,
  getOriginSummary,
  getQueryGraph,
  listAnswerQueries,
  listOrigins,
} from '@/modules/retrieval/api'
import DocumentPanel from '@/modules/retrieval/data/DocumentPanel.vue'
import OriginalReader from '@/modules/retrieval/data/OriginalReader.vue'
import { ANSWER_SHAPE_NAMES, ANSWER_SHAPES } from '@/modules/retrieval/data/filters'
import QueryPanel from '@/modules/retrieval/data/QueryPanel.vue'
import { useDatasetRefresh } from '@/modules/retrieval/datasetRefresh'
import { jobFinished } from '@/modules/retrieval/jobEvents'
import CorpusGraph from '@/modules/retrieval/corpus/CorpusGraph.vue'
import {
  ORIGIN_BY_NAMES,
  ORIGIN_BYS,
  CORPUS_PAGE_SIZE,
  ORIGIN_SORT_NAMES,
  ORIGIN_SORTS,
  readCorpusQuery,
  writeCorpusQuery,
  type CorpusList,
  type CorpusOpen,
  type CorpusPick,
  type CorpusQuery,
} from '@/modules/retrieval/corpus/state'
import type {
  AnswerQueryPageRead,
  AnswerShape,
  DatasetRead,
  OriginGraphRead,
  OriginPageRead,
  OriginRead,
  OriginSummaryRead,
} from '@/modules/retrieval/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

const SEARCH_DELAY_MS = 300
const SEARCH_MAX_LENGTH = 200
const SKELETON_ROWS = 8

const route = useRoute()
const router = useRouter()
const refreshDataset = useDatasetRefresh()

const datasetId = computed(() => Number(route.params.datasetId))
const current = computed(() => readCorpusQuery(route.query))
const maxTokens = computed(() => props.dataset.settings?.doc_max_tokens ?? 512)

function change(patch: Partial<CorpusQuery>, replace = false): void {
  const query = writeCorpusQuery({ ...current.value, ...patch })
  void (replace ? router.replace({ query }) : router.push({ query }))
}

// ---------- 요약 ----------

const summary = ref<OriginSummaryRead | null>(null)
const summaryError = ref<string | null>(null)
let summaryController: AbortController | null = null

async function loadSummary(): Promise<void> {
  summaryController?.abort()
  const controller = new AbortController()
  summaryController = controller
  summaryError.value = null
  try {
    summary.value = await getOriginSummary(datasetId.value, controller.signal)
  } catch (error) {
    if (isAbortError(error)) return
    summaryError.value = errorMessage(error)
  }
}

const shapeTotal = computed(() =>
  Object.values(summary.value?.answer_shapes ?? {}).reduce((sum, count) => sum + (count ?? 0), 0),
)
const perOrigin = computed(() => {
  const found = summary.value
  return found && found.origins ? (found.documents / found.origins).toFixed(1) : '0'
})
// 같은 글을 하나로 접으면 남는 문서 수 (운영 색인의 벡터 수)
const folded = computed(() => {
  const found = summary.value
  return found ? found.documents - found.same_documents + found.same_groups : 0
})
const byText = computed(() => {
  const found = summary.value
  if (!found) return ''
  const parts: [string, number][] = [
    ['원문 칸', found.by_group],
    ['나누기', found.by_split],
    ['하나', found.by_single],
  ]
  return parts
    .filter(([, count]) => count > 0)
    .map(([name, count]) => `${name} ${fmt(count)}`)
    .join(' · ')
})

// ---------- 목록 ----------

const originPage = ref<OriginPageRead | null>(null)
const queryPage = ref<AnswerQueryPageRead | null>(null)
const listLoading = ref(false)
const listError = ref<string | null>(null)
let listController: AbortController | null = null

const isQueries = computed(() => current.value.list === 'queries')
const listKey = computed(() => {
  const { list, q, by, sort, shape, page } = current.value
  return JSON.stringify([datasetId.value, list, q, by, sort, shape, page])
})
const total = computed(() => (isQueries.value ? queryPage.value?.total : originPage.value?.total) ?? 0)
const rowCount = computed(() => (isQueries.value ? queryPage.value?.items.length : originPage.value?.items.length) ?? 0)
const firstNumber = computed(() => (current.value.page - 1) * CORPUS_PAGE_SIZE + 1)
const lastNumber = computed(() => firstNumber.value + rowCount.value - 1)
const hasNextPage = computed(() => current.value.page * CORPUS_PAGE_SIZE < total.value)
const hasFilters = computed(() => Boolean(current.value.q || current.value.by || current.value.shape))

async function loadList(): Promise<void> {
  listController?.abort()
  const controller = new AbortController()
  listController = controller
  listLoading.value = true
  listError.value = null
  const { q, by, sort, shape, page } = current.value
  const paging = { limit: CORPUS_PAGE_SIZE, offset: (page - 1) * CORPUS_PAGE_SIZE }
  try {
    if (isQueries.value) {
      queryPage.value = await listAnswerQueries(datasetId.value, { q: q || null, shape, ...paging }, controller.signal)
    } else {
      originPage.value = await listOrigins(datasetId.value, { q: q || null, by, sort, ...paging }, controller.signal)
    }
  } catch (error) {
    if (isAbortError(error)) return
    if (isQueries.value) queryPage.value = null
    else originPage.value = null
    listError.value = errorMessage(error)
  } finally {
    if (!controller.signal.aborted) listLoading.value = false
  }
}

// 질의 목록의 모양별 수: 검색어를 건 목록이면 그 수, 아니면 요약의 수
const shapeCounts = computed(() => queryPage.value?.counts ?? summary.value?.answer_shapes ?? {})
const listOptions = computed(() => [
  { value: 'origins' as CorpusList, label: `원문 ${fmt(summary.value?.origins ?? 0)}` },
  { value: 'queries' as CorpusList, label: `질의 ${fmt(shapeTotal.value)}` },
])
const listModel = computed({
  get: () => current.value.list,
  set: (list: CorpusList) => {
    if (list === current.value.list) return
    searchText.value = ''
    change({ list, q: '', by: null, shape: null, page: 1 })
  },
})

const searchText = ref(current.value.q)
watch(
  () => current.value.q,
  (q) => {
    if (q !== searchText.value.trim()) searchText.value = q
  },
)
watchDebounced(
  searchText,
  (text) => {
    const q = text.trim()
    if (q !== current.value.q) change({ q, page: 1 }, true)
  },
  { debounce: SEARCH_DELAY_MS },
)

function pickShape(shape: AnswerShape): void {
  searchText.value = ''
  change({ list: 'queries', q: '', shape, by: null, page: 1, pick: null })
}

function goToPage(page: number): void {
  change({ page })
}

function clearFilters(): void {
  searchText.value = ''
  change({ q: '', by: null, shape: null, page: 1 })
}

// ---------- 고른 것 · 그림 ----------

// 고른 것이 없으면 목록의 첫 줄을 그린다(그림이 비지 않게).
const firstPick = computed<CorpusPick | null>(() => {
  if (isQueries.value) {
    const first = queryPage.value?.items[0]
    return first ? { kind: 'query', id: first.id } : null
  }
  const first = originPage.value?.items[0]
  return first ? { kind: 'origin', id: first.id } : null
})
const pick = computed(() => current.value.pick ?? firstPick.value)

const graph = ref<OriginGraphRead | null>(null)
const graphFor = ref<string | null>(null)
const graphError = ref<string | null>(null)
let graphController: AbortController | null = null
const graphKey = computed(() => (pick.value ? `${datasetId.value}:${pick.value.kind}:${pick.value.id}` : null))
const graphLoading = computed(() => graphKey.value !== null && graphFor.value !== graphKey.value && !graphError.value)

async function loadGraph(): Promise<void> {
  graphController?.abort()
  const target = pick.value
  const key = graphKey.value
  if (!target || !key) {
    graph.value = null
    graphFor.value = null
    return
  }
  const controller = new AbortController()
  graphController = controller
  graphError.value = null
  try {
    const found =
      target.kind === 'origin'
        ? await getOriginGraph(datasetId.value, target.id, controller.signal)
        : await getQueryGraph(target.id, controller.signal)
    graph.value = found
    graphFor.value = key
  } catch (error) {
    if (isAbortError(error)) return
    graphError.value = errorMessage(error)
  }
}

const graphMode = computed(() => (pick.value?.kind === 'query' ? 'query' : 'origin'))
const pickedOrigin = computed(() => graph.value?.origins.find((origin) => origin.selected) ?? null)
const readerOpen = ref(false)
const firstPiece = computed(() => graph.value?.chunks.find((chunk) => chunk.origin === pickedOrigin.value?.id)?.document.id)

function pickOrigin(id: number): void {
  change({ pick: { kind: 'origin', id } })
}

function pickQuery(id: number): void {
  change({ pick: { kind: 'query', id } })
}

function isPicked(kind: CorpusPick['kind'], id: number): boolean {
  return pick.value?.kind === kind && pick.value.id === id
}

// ---------- 패널 ----------

function setOpen(open: CorpusOpen | null): void {
  change({ open }, true)
}

function openDocument(id: number): void {
  setOpen({ kind: 'document', id })
}

function openQuery(id: number): void {
  setOpen({ kind: 'query', id })
}

// 문서 패널의 이전 · 다음: 그림의 조각 차례
const chunkIds = computed(() => (graph.value?.chunks ?? []).map((chunk) => chunk.document.id))
const openChunkIndex = computed(() => {
  const open = current.value.open
  return open?.kind === 'document' ? chunkIds.value.indexOf(open.id) : -1
})
const canPrevChunk = computed(() => openChunkIndex.value > 0)
const canNextChunk = computed(() => openChunkIndex.value >= 0 && openChunkIndex.value < chunkIds.value.length - 1)

function stepChunk(delta: number): void {
  const ids = chunkIds.value
  if (!ids.length) return
  const index = openChunkIndex.value
  const next = index === -1 ? 0 : Math.min(Math.max(index + delta, 0), ids.length - 1)
  openDocument(ids[next])
}

function onChanged(): void {
  void refreshDataset()
  void reloadAll()
}

async function reloadAll(): Promise<void> {
  await Promise.all([loadSummary(), loadList(), loadGraph()])
}

watch(datasetId, loadSummary, { immediate: true })
watch(listKey, loadList, { immediate: true })
watch(graphKey, loadGraph, { immediate: true })
watch([helperChanged, () => jobFinished(datasetId.value)], reloadAll)

onBeforeUnmount(() => {
  summaryController?.abort()
  listController?.abort()
  graphController?.abort()
})

useEventListener(window, 'keydown', (event: KeyboardEvent) => {
  const hasModifier = event.metaKey || event.ctrlKey || event.altKey
  if (event.defaultPrevented || hasModifier || current.value.open === null) return
  const target = event.target
  if (
    target instanceof HTMLElement &&
    target.closest('input, textarea, select, [contenteditable="true"], [role="menu"], [role="dialog"]')
  )
    return
  if (event.key === 'Escape') setOpen(null)
  else if (current.value.open.kind === 'document' && event.code === 'KeyJ') stepChunk(1)
  else if (current.value.open.kind === 'document' && event.code === 'KeyK') stepChunk(-1)
})

// ---------- 보이는 글 ----------

function originName(row: { title: string; snippet: string; id: number }): string {
  return row.title || row.snippet || `#${row.id}`
}

function originByText(row: Pick<OriginRead, 'origin_by' | 'group_key'>): string {
  return row.origin_by === 'group' ? `원문 칸 ${row.group_key ?? ''}` : ORIGIN_BY_NAMES[row.origin_by]
}

function shapeTone(shape: AnswerShape | null): string {
  return shape === 'scattered'
    ? 'bg-accent text-accent-foreground shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--primary)_40%,transparent)]'
    : 'text-muted-foreground shadow-[inset_0_0_0_1px_var(--border-strong)]'
}

const TAG_CLASS = 'inline-flex h-5 shrink-0 items-center rounded-md px-1.5 text-meta font-semibold whitespace-nowrap'
const ROW_CLASS = 'block w-full border-b px-4 py-2.5 text-left transition-colors last:border-b-0'
</script>

<template>
  <div class="@container px-6 py-5 xl:px-8">
    <!-- 요약 -->
    <section class="card overflow-hidden" aria-label="코퍼스 세 층" data-card="corpus-summary">
      <div v-if="summaryError" class="flex items-center gap-2 px-4 py-3 text-ui text-danger-ink">
        <TriangleAlert class="size-4" />{{ summaryError }}
      </div>
      <div v-else class="grid grid-cols-4 @max-[40rem]:grid-cols-2">
        <div
          class="min-w-0 border-l px-4 py-3 first:border-l-0 @max-[40rem]:[&:nth-child(3)]:border-l-0 @max-[40rem]:[&:nth-child(n+3)]:border-t"
        >
          <div class="text-meta text-muted-foreground">원문</div>
          <Skeleton v-if="!summary" class="mt-1.5 h-6 w-16" />
          <template v-else>
            <div class="text-title leading-7 font-bold tabular-nums" data-summary="origins">
              {{ fmt(summary.origins) }}
            </div>
            <div class="truncate text-meta text-muted-foreground">{{ byText || '—' }}</div>
          </template>
        </div>
        <div
          class="min-w-0 border-l px-4 py-3 @max-[40rem]:[&:nth-child(3)]:border-l-0 @max-[40rem]:[&:nth-child(n+3)]:border-t"
        >
          <div class="text-meta text-muted-foreground">문서</div>
          <Skeleton v-if="!summary" class="mt-1.5 h-6 w-16" />
          <template v-else>
            <div class="text-title leading-7 font-bold tabular-nums" data-summary="documents">
              {{ fmt(summary.documents) }}
            </div>
            <div class="truncate text-meta text-muted-foreground">
              원문당 {{ perOrigin }} · 가장 많음 {{ fmt(summary.max_parts) }}
            </div>
          </template>
        </div>
        <div
          class="min-w-0 border-l px-4 py-3 @max-[40rem]:[&:nth-child(3)]:border-l-0 @max-[40rem]:[&:nth-child(n+3)]:border-t"
        >
          <div class="text-meta text-muted-foreground">같은 글 묶음</div>
          <Skeleton v-if="!summary" class="mt-1.5 h-6 w-16" />
          <template v-else>
            <div class="text-title leading-7 font-bold tabular-nums" data-summary="same">
              {{ fmt(summary.same_groups) }}
            </div>
            <div class="truncate text-meta text-muted-foreground">
              문서 {{ fmt(summary.same_documents) }} · 접으면 {{ fmt(folded) }}
            </div>
          </template>
        </div>
        <div
          class="min-w-0 border-l px-4 py-3 @max-[40rem]:[&:nth-child(3)]:border-l-0 @max-[40rem]:[&:nth-child(n+3)]:border-t"
        >
          <div class="text-meta text-muted-foreground">원문 속성 칸</div>
          <Skeleton v-if="!summary" class="mt-1.5 h-6 w-16" />
          <template v-else>
            <div class="truncate text-body leading-7 font-semibold" data-summary="attributes">
              {{ summary.attribute_columns.length ? summary.attribute_columns.join(' · ') : '—' }}
            </div>
            <div class="truncate text-meta text-muted-foreground">
              속성 있는 원문 {{ fmt(summary.with_attributes) }} / {{ fmt(summary.origins) }}
            </div>
          </template>
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-2 border-t px-4 py-2.5" data-strip="answer-shapes">
        <span class="mr-1 text-ui font-semibold">정답 모양</span>
        <button
          v-for="shape in ANSWER_SHAPES"
          :key="shape"
          type="button"
          class="inline-flex h-7 items-center gap-1.5 rounded-md border px-2.5 text-ui transition-colors disabled:opacity-50"
          :class="
            isQueries && current.shape === shape
              ? 'border-[color-mix(in_oklab,var(--primary)_45%,transparent)] bg-accent text-accent-foreground'
              : 'border-border bg-card hover:border-border-strong'
          "
          :disabled="!summary?.answer_shapes[shape]"
          :data-shape="shape"
          @click="pickShape(shape)"
        >
          <span class="size-2 rounded-full" :class="shape === 'scattered' ? 'bg-primary' : 'bg-subtle-foreground'" />
          {{ ANSWER_SHAPE_NAMES[shape] }}
          <b class="font-bold tabular-nums">{{ fmt(summary?.answer_shapes[shape] ?? 0) }}</b>
        </button>
        <span class="ml-auto text-meta text-muted-foreground">정답 있는 질의 {{ fmt(shapeTotal) }}</span>
      </div>
    </section>

    <div class="mt-3 grid gap-3 @min-[56rem]:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] @min-[56rem]:items-start">
      <!-- 그림 (넓으면 오른쪽에 붙고, 좁으면 목록 위) -->
      <section
        class="card overflow-hidden @min-[56rem]:sticky @min-[56rem]:top-[64px] @min-[56rem]:order-2 @min-[56rem]:max-h-[calc(100vh-80px)] @min-[56rem]:overflow-y-auto"
        aria-label="세 층 그림"
        data-card="corpus-graph"
      >
        <div class="flex min-h-11 flex-wrap items-center gap-x-2 gap-y-1 border-b px-4 py-2">
          <template v-if="graph && graphMode === 'query' && graph.query">
            <span :class="[TAG_CLASS, 'text-muted-foreground shadow-[inset_0_0_0_1px_var(--border-strong)]']"
              >질의</span
            >
            <span class="min-w-0 truncate text-body font-semibold" data-graph-title>{{ graph.query.text }}</span>
            <span v-if="graph.query.shape" :class="[TAG_CLASS, shapeTone(graph.query.shape)]">{{
              ANSWER_SHAPE_NAMES[graph.query.shape]
            }}</span>
            <span class="text-meta text-muted-foreground"
              >조각 {{ fmt(graph.query.pieces) }} · 원문 {{ fmt(graph.query.origins) }}</span
            >
            <Button
              variant="outline"
              size="xs"
              class="ml-auto"
              data-action="open-query"
              @click="openQuery(graph.query.id)"
            >
              <MessageCircleQuestion />질의 열기
            </Button>
          </template>
          <template v-else-if="graph && pickedOrigin">
            <span :class="[TAG_CLASS, 'text-muted-foreground shadow-[inset_0_0_0_1px_var(--border-strong)]']"
              >원문</span
            >
            <span class="min-w-0 truncate text-body font-semibold" data-graph-title>{{
              originName(pickedOrigin)
            }}</span>
            <span class="font-mono text-meta text-muted-foreground">#{{ pickedOrigin.id }}</span>
            <span class="text-meta text-muted-foreground"
              >{{ originByText(pickedOrigin) }} · 조각 {{ fmt(pickedOrigin.parts) }}</span
            >
            <Button v-if="firstPiece" variant="outline" size="sm" data-action="read-origin" @click="readerOpen = true">
              <BookOpen />원문 읽기
            </Button>
            <OriginalReader v-model:open="readerOpen" :document-id="firstPiece ?? null" />
            <span
              v-for="(value, name) in pickedOrigin.attributes"
              :key="name"
              class="inline-flex h-5 items-center gap-1 rounded-md bg-muted px-1.5 text-meta whitespace-nowrap"
            >
              <span class="text-muted-foreground">{{ name }}</span
              >{{ value }}
            </span>
          </template>
          <Skeleton v-else-if="!graphError && pick" class="h-5 w-56" />
          <span v-else class="text-ui text-muted-foreground">그림</span>
        </div>

        <div v-if="graphError" class="py-12 text-center">
          <span class="mx-auto grid size-10 place-items-center rounded-lg bg-muted"
            ><TriangleAlert class="size-5 text-danger"
          /></span>
          <div class="mt-3 text-body font-semibold">불러오기 실패</div>
          <div class="mt-1 text-ui text-muted-foreground">{{ graphError }}</div>
          <Button variant="outline" size="sm" class="mt-4" @click="loadGraph">다시 불러오기</Button>
        </div>
        <div v-else-if="!pick && (originPage || queryPage) && !rowCount" class="py-12 text-center">
          <span class="mx-auto grid size-10 place-items-center rounded-lg bg-muted"
            ><GitFork class="size-5 text-muted-foreground"
          /></span>
          <div class="mt-3 text-body font-semibold">{{ isQueries ? '질의 없음' : '원문 없음' }}</div>
        </div>
        <div v-else-if="!graph" class="space-y-2 p-4" aria-busy="true">
          <Skeleton v-for="index in 5" :key="index" class="h-7" :style="{ width: `${92 - index * 6}%` }" />
        </div>
        <template v-else>
          <div
            v-if="graphMode === 'query' && !graph.chunks.length"
            class="py-12 text-center text-ui text-muted-foreground"
          >
            정답 없음
          </div>
          <div v-else class="p-4 transition-opacity" :class="{ 'opacity-60': graphLoading }">
            <CorpusGraph
              :graph="graph"
              :mode="graphMode"
              :active-document="current.open?.kind === 'document' ? current.open.id : null"
              @pick-origin="pickOrigin"
              @open-document="openDocument"
            />
          </div>
          <div
            class="flex flex-wrap items-center gap-x-4 gap-y-1 border-t px-4 py-2 text-meta text-muted-foreground"
            data-legend
          >
            <template v-if="graphMode === 'query'">
              <span class="inline-flex items-center gap-1.5"
                ><i class="size-3 rounded-[3px] bg-primary" />판정한 정답</span
              >
              <span class="inline-flex items-center gap-1.5"
                ><i class="size-3 rounded-[3px] border-[1.5px] border-dashed border-primary" />같은 글 · 판정 없음</span
              >
            </template>
            <template v-else>
              <span class="inline-flex items-center gap-1.5"
                ><i class="size-3 rounded-[3px] border-[1.5px] border-primary bg-accent" />고른 원문</span
              >
              <span class="inline-flex items-center gap-1.5"
                ><i class="size-3 rounded-[3px] border border-primary" />다른 문서와 같은 글</span
              >
            </template>
            <span class="inline-flex items-center gap-1.5"
              ><i class="h-0 w-4 border-t-[1.5px] border-dashed border-primary" />같은 글로 모임</span
            >
            <span v-if="graph.hidden_documents" class="ml-auto" data-hidden-documents
              >그리지 않은 같은 글 문서 {{ fmt(graph.hidden_documents) }}</span
            >
          </div>
          <div v-if="graphMode === 'origin' && graph.query_total" class="border-t" data-section="origin-queries">
            <div class="flex h-9 items-center gap-1.5 px-4 text-meta font-semibold text-muted-foreground">
              정답 질의 <span class="count-pill">{{ fmt(graph.query_total) }}</span>
            </div>
            <button
              v-for="query in graph.queries"
              :key="query.id"
              type="button"
              class="flex w-full items-center gap-2 border-t px-4 py-2 text-left text-ui hover:bg-muted/65"
              :data-origin-query="query.id"
              @click="pickQuery(query.id)"
            >
              <span class="min-w-0 flex-1 truncate">{{ query.text }}</span>
              <span v-if="query.shape" :class="[TAG_CLASS, shapeTone(query.shape)]">{{
                ANSWER_SHAPE_NAMES[query.shape]
              }}</span>
            </button>
            <div
              v-if="graph.query_total > graph.queries.length"
              class="border-t px-4 py-2 text-meta text-muted-foreground"
            >
              외 {{ fmt(graph.query_total - graph.queries.length) }}
            </div>
          </div>
        </template>
      </section>

      <!-- 목록 -->
      <section class="card overflow-clip @min-[56rem]:order-1" aria-label="목록" data-card="corpus-list">
        <div class="space-y-2 border-b px-3 py-2.5">
          <div class="flex items-center gap-2">
            <Segmented v-model="listModel" :options="listOptions" label="원문 · 질의" />
            <label
              class="flex h-7 min-w-0 flex-1 items-center gap-1.5 rounded-md border border-input bg-card px-2 shadow-(--shadow-xs) focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/22"
            >
              <Search class="size-3.5 shrink-0 text-muted-foreground" />
              <input
                v-model="searchText"
                type="text"
                class="min-w-0 flex-1 bg-transparent text-ui outline-none placeholder:text-subtle-foreground"
                :placeholder="isQueries ? '질의 검색' : '원문 검색'"
                :aria-label="isQueries ? '질의 검색' : '원문 검색'"
                :maxlength="SEARCH_MAX_LENGTH"
                spellcheck="false"
                autocomplete="off"
                @keydown.esc="searchText = ''"
              />
              <button
                v-if="searchText"
                type="button"
                class="grid size-4 place-items-center text-muted-foreground hover:text-foreground"
                aria-label="검색어 지우기"
                @click="searchText = ''"
              >
                <X class="size-3.5" />
              </button>
            </label>
          </div>
          <div class="flex flex-wrap items-center gap-1.5">
            <template v-if="isQueries">
              <FilterToken
                name="정답"
                :value="current.shape ? ANSWER_SHAPE_NAMES[current.shape] : null"
                @clear="change({ shape: null, page: 1 })"
              >
                <DropdownMenuLabel>정답 모양</DropdownMenuLabel>
                <DropdownMenuItem v-for="shape in ANSWER_SHAPES" :key="shape" @select="change({ shape, page: 1 })">
                  <span class="grid size-4 place-items-center"
                    ><Check v-if="current.shape === shape" class="size-4"
                  /></span>
                  {{ ANSWER_SHAPE_NAMES[shape] }}
                  <span class="ml-auto pl-3 text-meta text-muted-foreground tabular-nums">{{
                    fmt(shapeCounts[shape] ?? 0)
                  }}</span>
                </DropdownMenuItem>
              </FilterToken>
            </template>
            <template v-else>
              <FilterToken
                name="정함"
                :value="current.by ? ORIGIN_BY_NAMES[current.by] : null"
                @clear="change({ by: null, page: 1 })"
              >
                <DropdownMenuLabel>원문을 정한 방법</DropdownMenuLabel>
                <DropdownMenuItem v-for="by in ORIGIN_BYS" :key="by" @select="change({ by, page: 1 })">
                  <span class="grid size-4 place-items-center"><Check v-if="current.by === by" class="size-4" /></span>
                  {{ ORIGIN_BY_NAMES[by] }}
                </DropdownMenuItem>
              </FilterToken>
              <FilterToken
                name="정렬"
                :value="current.sort === 'parts' ? null : ORIGIN_SORT_NAMES[current.sort]"
                @clear="change({ sort: 'parts', page: 1 })"
              >
                <DropdownMenuLabel>정렬</DropdownMenuLabel>
                <DropdownMenuItem v-for="sort in ORIGIN_SORTS" :key="sort" @select="change({ sort, page: 1 })">
                  <span class="grid size-4 place-items-center"
                    ><Check v-if="current.sort === sort" class="size-4"
                  /></span>
                  {{ ORIGIN_SORT_NAMES[sort] }}
                </DropdownMenuItem>
              </FilterToken>
            </template>
            <span class="ml-auto text-meta text-muted-foreground tabular-nums">{{ fmt(total) }}</span>
          </div>
        </div>

        <div v-if="listError" class="py-12 text-center">
          <span class="mx-auto grid size-10 place-items-center rounded-lg bg-muted"
            ><TriangleAlert class="size-5 text-danger"
          /></span>
          <div class="mt-3 text-body font-semibold">불러오기 실패</div>
          <div class="mt-1 px-4 text-ui text-muted-foreground">{{ listError }}</div>
          <Button variant="outline" size="sm" class="mt-4" @click="loadList">다시 불러오기</Button>
        </div>
        <div v-else-if="isQueries ? !queryPage : !originPage" aria-busy="true">
          <div v-for="index in SKELETON_ROWS" :key="index" class="space-y-1.5 border-b px-4 py-3 last:border-b-0">
            <Skeleton class="h-3.5" :style="{ width: `${88 - (index % 4) * 9}%` }" />
            <Skeleton class="h-3 w-1/2" />
          </div>
        </div>
        <div v-else-if="!rowCount" class="py-12 text-center">
          <span class="mx-auto grid size-10 place-items-center rounded-lg bg-muted"
            ><SearchX class="size-5 text-muted-foreground"
          /></span>
          <div class="mt-3 text-body font-semibold">결과 없음</div>
          <Button v-if="hasFilters" variant="outline" size="sm" class="mt-4" @click="clearFilters">조건 지우기</Button>
        </div>
        <div v-else class="transition-opacity" :class="{ 'opacity-60': listLoading }">
          <template v-if="isQueries">
            <button
              v-for="row in queryPage?.items ?? []"
              :key="row.id"
              type="button"
              :class="[
                ROW_CLASS,
                isPicked('query', row.id) ? 'bg-accent shadow-[inset_2px_0_0_var(--primary)]' : 'hover:bg-muted/65',
              ]"
              :aria-current="isPicked('query', row.id) ? 'true' : undefined"
              :data-query-id="row.id"
              @click="pickQuery(row.id)"
            >
              <span class="line-clamp-2 text-ui">{{ row.text }}</span>
              <span class="mt-1 flex items-center gap-2 text-meta text-muted-foreground">
                <span v-if="row.shape" :class="[TAG_CLASS, shapeTone(row.shape)]">{{
                  ANSWER_SHAPE_NAMES[row.shape]
                }}</span>
                조각 {{ fmt(row.pieces) }} · 원문 {{ fmt(row.origins) }}
              </span>
            </button>
          </template>
          <template v-else>
            <button
              v-for="row in originPage?.items ?? []"
              :key="row.id"
              type="button"
              :class="[
                ROW_CLASS,
                isPicked('origin', row.id) ? 'bg-accent shadow-[inset_2px_0_0_var(--primary)]' : 'hover:bg-muted/65',
              ]"
              :aria-current="isPicked('origin', row.id) ? 'true' : undefined"
              :data-origin-id="row.id"
              @click="pickOrigin(row.id)"
            >
              <span class="flex min-w-0 items-baseline gap-1.5">
                <span class="truncate text-ui font-semibold">{{ originName(row) }}</span>
                <span class="shrink-0 font-mono text-meta text-muted-foreground">#{{ row.id }}</span>
              </span>
              <span class="mt-0.5 block truncate text-meta text-muted-foreground">
                {{ originByText(row) }} · 조각 {{ fmt(row.parts)
                }}<template v-if="row.same_body"> · 같은 글 {{ fmt(row.same_body) }}</template
                ><template v-if="row.queries"> · 정답 질의 {{ fmt(row.queries) }}</template>
              </span>
            </button>
          </template>
        </div>

        <div
          v-if="total > CORPUS_PAGE_SIZE"
          class="flex h-10 items-center gap-1 border-t bg-muted/30 px-3 text-meta text-muted-foreground"
        >
          <span>{{ fmt(firstNumber) }}–{{ fmt(lastNumber) }} / {{ fmt(total) }}</span>
          <Button
            variant="quiet"
            size="icon-sm"
            class="ml-auto"
            :disabled="current.page <= 1"
            aria-label="이전 쪽"
            @click="goToPage(current.page - 1)"
          >
            <ChevronLeft />
          </Button>
          <Button
            variant="quiet"
            size="icon-sm"
            :disabled="!hasNextPage"
            aria-label="다음 쪽"
            @click="goToPage(current.page + 1)"
          >
            <ChevronRight />
          </Button>
        </div>
      </section>
    </div>
  </div>

  <Teleport defer to="#dataset-side">
    <QueryPanel
      v-if="current.open?.kind === 'query'"
      :query-id="current.open.id"
      :can-prev="false"
      :can-next="false"
      @close="setOpen(null)"
      @step="() => {}"
      @changed="onChanged"
      @open-document="openDocument"
    />
    <DocumentPanel
      v-else-if="current.open?.kind === 'document'"
      :document-id="current.open.id"
      :can-prev="canPrevChunk"
      :can-next="canNextChunk"
      :max-tokens="maxTokens"
      @close="setOpen(null)"
      @step="stepChunk"
      @changed="onChanged"
      @open-query="openQuery"
      @open-document="openDocument"
    />
  </Teleport>
</template>
