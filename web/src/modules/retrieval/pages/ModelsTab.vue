<!--
  검색 모델 모드 · 버전 탭 (#/retrieval/<id>/models): 이 데이터셋으로 학습한 검색 버전들의 리더보드(분류와 같은 부품).
  같은 데이터(지문)로 학습한 버전끼리 지표(nDCG@10 · Recall@10 · MRR@10, 주 지표 nDCG@10) 순서대로 한 줄씩 세운다.
    위      데이터 n · 베이스 모델 n · [체크포인트 n · 남길 수 k](KeepFilesDialog) · [버전 | 질의] · [그림]
    버전      결론(BoardSummary: 1위 · 권함) → 그림(BoardChart) → 리더보드 표(BoardTable) + 아래 '베이스' 줄
            (같은 데이터 지문 · 같은 베이스 모델을 학습 없이 잰 점수, 흐리게 · 순위 없음 · 견주기에 들지 않음)
    질의    버전 N개가 평가 질의마다 1위를 맞혔는지(ItemBoard: k/N · 판정 의심 · 흔들림, ?by=items)
    버전 줄    누르면 버전 페이지(#/retrieval/<id>/models/<번호>), 돌아오면 그 줄을 고른 채(?model=)
    오른쪽  (#dataset-side) 두 버전 견주기(ComparePanel, ?compare=<앞 버전>,<뒤 버전>) · 질의 패널(ItemPanel: 1위 문서를 정답으로 · 데이터에서 열기)
  보는 데이터 묶음은 ?data=, 없으면 고른 버전의 묶음, 그것도 없으면 가장 최근 묶음. Esc는 오른쪽 패널을 닫는다.
  버전은 모델 그래프(GET /api/v1/models/graph)에서, 베이스 줄은 학습 상태(GET …/training의 bases)에서 읽는다.
-->
<script setup lang="ts">
import { Archive, ChartScatter, GraduationCap } from '@lucide/vue'
import { useEventListener } from '@vueuse/core'
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'

import { fmt } from '@/system/format'
import { type BoardSort, boardColumns, defaultSort, mainColumn, topOf, valueOf } from '@/system/models/board'
import BoardChart from '@/system/models/BoardChart.vue'
import BoardSummary from '@/system/models/BoardSummary.vue'
import BoardTable, { type BoardReferenceRow } from '@/system/models/BoardTable.vue'
import ComparePanel from '@/system/models/ComparePanel.vue'
import ItemBoard from '@/system/models/ItemBoard.vue'
import ItemPanel from '@/system/models/ItemPanel.vue'
import KeepFilesDialog from '@/system/models/KeepFilesDialog.vue'
import { useAgreement } from '@/system/models/useAgreement'
import type { VersionItemRead, VersionItemsRead } from '@/system/types'
import { Button } from '@/system/ui/button'
import { Segmented } from '@/system/ui/segmented'
import { Skeleton } from '@/system/ui/skeleton'

import { useDatasetRefresh } from '@/modules/retrieval/datasetRefresh'
import { useBoard } from '@/modules/retrieval/training/useBoard'
import { useTraining } from '@/modules/retrieval/training/useTraining'
import { versionTools } from '@/modules/retrieval/training/versionTools'
import type { DatasetRead } from '@/modules/retrieval/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 베이스 줄의 표시 · 둘째 줄
const BASE_TAG = '베이스'
const BASE_LINE = '학습 안 함 · 같은 평가 질의'

const BY_OPTIONS = [
  { value: 'versions', label: '버전' },
  { value: 'items', label: versionTools.itemName },
]

const route = useRoute()
const router = useRouter()
const refreshDataset = useDatasetRefresh()
const { state, refresh } = useTraining(() => props.dataset.id)
const { graph, error, versions, byId, groups } = useBoard(() => props.dataset.id)
const tools = computed(() => versionTools)

// 고른 버전: ?model=<번호>
const picked = computed(() => {
  const asked = Number(route.query.model)
  return versions.value.find((version) => version.number === asked) ?? null
})

// 보는 데이터 묶음: ?data= → 고른 버전의 묶음 → 가장 최근 묶음
const group = computed(() => {
  const asked = typeof route.query.data === 'string' ? route.query.data : null
  return (
    groups.value.find((item) => item.key === asked) ??
    groups.value.find((item) => item.versions.some((version) => version.id === picked.value?.id)) ??
    groups.value[0] ??
    null
  )
})
// 베이스 줄: 보는 데이터 묶음과 같은 지문의 베이스 점수(베이스 모델마다 하나)
const referenceRows = computed<BoardReferenceRow[]>(() =>
  (state.value?.bases ?? [])
    .filter((item) => item.data_key === group.value?.key)
    .map((item) => ({
      key: `${item.base_model}:${item.data_key}`,
      name: item.base_model,
      tag: BASE_TAG,
      line: BASE_LINE,
      board: item.metrics.board ?? [],
    })),
)
// 고른 버전이 보는 묶음의 판일 때만 리더보드 표에서 고른 줄로 친다
const pickedInGroup = computed(() =>
  picked.value && group.value?.versions.some((version) => version.id === picked.value?.id) ? picked.value : null,
)

const sort = ref<BoardSort>({ column: '', dir: 'desc' })
const fold = ref(false)
const extras = ref<string[]>([])
const base = ref<string | null>(null)
const showChart = ref(false)
// 견주기: 고르는 중인지 · 고른 버전들(버전 번호가 아니라 id)
const comparing = ref(false)
const chosen = ref<number[]>([])
// 데이터 묶음을 바꾸면 정렬은 그 데이터의 주 지표로, 베이스 모델 거르기 · 견주기 고르기는 비운다
watch(
  () => group.value?.key,
  () => {
    const columns = group.value ? boardColumns(group.value.versions) : []
    if (!columns.includes(sort.value.column)) sort.value = defaultSort(group.value?.versions ?? [])
    base.value = null
    comparing.value = false
    chosen.value = []
  },
  { immediate: true },
)

const top = computed(() => (group.value ? topOf(group.value, byId.value) : null))
const { verdicts, error: agreementError } = useAgreement(group, top, tools)

// 체크포인트: 남은 버전 수 · 이 데이터셋에 정한 남길 수(바꾸면 학습 상태 → 버전들을 다시 읽는다)
const keepOpen = ref(false)
const withFiles = computed(() => versions.value.filter((version) => version.has_files).length)
const keepCount = computed(() => state.value?.plan.keep_files ?? null)

const headText = computed(() =>
  [
    `데이터 ${fmt(groups.value.length)}`,
    `베이스 모델 ${fmt(new Set(versions.value.map((version) => version.base_model)).size)}`,
  ].join(' · '),
)

// ---------- 견주기 ----------

// 견주는 두 버전: ?compare=<앞 버전 번호>,<뒤 버전 번호> (이 데이터 묶음의 다 학습한 버전만)
const comparePair = computed(() => {
  const asked = typeof route.query.compare === 'string' ? route.query.compare.split(',').map(Number) : []
  const find = (number: number | undefined) =>
    group.value?.versions.find((version) => version.number === number && version.status === 'done')
  const [first, second] = [find(asked[0]), find(asked[1])]
  return first && second && first.id !== second.id ? { a: first, b: second } : null
})

function setComparing(on: boolean): void {
  comparing.value = on
  chosen.value = []
}

// 둘까지 고른다. 셋째를 고르면 가장 먼저 고른 버전이 빠진다.
function choose(id: number): void {
  if (chosen.value.includes(id)) chosen.value = chosen.value.filter((item) => item !== id)
  else chosen.value = [...chosen.value, id].slice(-2)
}

// 앞 버전은 점수가 높은 버전(네 칸의 '앞 버전만 맞힘'이 그 버전 기준)
function openCompare(first: number, second: number): void {
  const pair = [first, second].map((id) => byId.value.get(id)).filter((item) => item !== undefined)
  pair.sort((x, y) => (y.score ?? 0) - (x.score ?? 0) || x.number - y.number)
  if (pair.length !== 2) return
  void router.replace({
    query: { ...route.query, compare: pair.map((version) => version.number).join(','), model: undefined },
  })
  setComparing(false)
}

function runCompare(): void {
  const [first, second] = chosen.value
  if (first !== undefined && second !== undefined) openCompare(first, second)
}

// ---------- 고르기 ----------

// 줄 · 점을 누르면 그 버전의 페이지(지표 · 라벨별 · 혼동 · 평가 결과 · 학습 · 파일). 돌아오면 그 줄을 고른 채다(?model=).
function pick(id: number): void {
  const version = byId.value.get(id)
  if (!version) return
  void router.replace({ query: { ...route.query, model: String(version.number), compare: undefined } })
  void router.push({ name: 'retrieval-model', params: { datasetId: props.dataset.id, number: version.number } })
}

function chooseGroup(key: string): void {
  void router.replace({ query: { ...route.query, data: key, model: undefined, compare: undefined } })
}

function closePanel(): void {
  pickedItem.value = null
  void router.replace({ query: { ...route.query, model: undefined, compare: undefined } })
}

// ---------- 질의로 보기 ----------

const by = computed({
  get: () => (route.query.by === 'items' ? 'items' : 'versions'),
  set: (value: string) => {
    pickedItem.value = null
    void router.replace({
      query: { ...route.query, by: value === 'items' ? 'items' : undefined, model: undefined, compare: undefined },
    })
  },
})
const itemKind = ref('wrong')
const itemSet = ref('eval')
const itemReload = ref(0)
const pickedItem = ref<{ item: VersionItemRead; labels: VersionItemsRead['labels'] } | null>(null)
// 칸이 될 버전들: 이 데이터의 다 학습한 버전, 리더보드 순위 차례(주 지표 큰 것부터)
const rankedVersions = computed(() => {
  const members = group.value?.versions ?? []
  const column = mainColumn(members)
  return members
    .filter((version) => version.status === 'done' && valueOf(version, column) !== null)
    .sort((a, b) => (valueOf(b, column) as number) - (valueOf(a, column) as number) || a.number - b.number)
})
watch(
  () => [group.value?.key, itemSet.value],
  () => {
    pickedItem.value = null
  },
)

function pickItem(item: VersionItemRead, labels: VersionItemsRead['labels']): void {
  pickedItem.value = pickedItem.value?.item.record_id === item.record_id ? null : { item, labels }
}

// 1위 문서를 정답으로 붙이면 데이터가 바뀌므로 머리(수정 시각)도 다시 읽는다
function relabeled(label: string): void {
  if (pickedItem.value)
    pickedItem.value = { ...pickedItem.value, item: { ...pickedItem.value.item, current_label: label } }
  itemReload.value += 1
  void refreshDataset()
}

useEventListener(window, 'keydown', (event: KeyboardEvent) => {
  if (event.key !== 'Escape' || event.defaultPrevented) return
  if (pickedItem.value || picked.value || comparePair.value) closePanel()
})
</script>

<template>
  <div class="max-w-[1320px] space-y-3 px-6 py-6 xl:px-8" data-models-versions>
    <div v-if="error" class="card p-4 text-ui text-danger-ink">{{ error }}</div>
    <Skeleton v-else-if="!graph" class="h-72 w-full rounded-xl" />
    <section
      v-else-if="!versions.length"
      class="card flex flex-col items-center gap-3 px-6 py-10 text-center text-ui text-muted-foreground"
      data-models-empty
    >
      <h2 class="text-[19px] font-bold text-foreground">아직 학습한 모델이 없습니다</h2>
      <p>지금 문서로 검색을 시험할 수 있습니다. 학습을 마치면 여기에 버전별 점수가 표시됩니다.</p>
      <Button v-if="dataset.document_count" size="lg" as-child>
        <RouterLink :to="{ name: 'retrieval-models-preview', params: { datasetId: dataset.id } }">검색 시험</RouterLink>
      </Button>
      <Button variant="outline" size="lg" as-child>
        <RouterLink :to="{ name: 'retrieval-training', params: { datasetId: dataset.id } }"
          ><GraduationCap />학습 계획 열기</RouterLink
        >
      </Button>
    </section>
    <template v-else>
      <div class="flex flex-wrap items-center gap-x-3 gap-y-2" data-board-head>
        <span class="text-ui text-muted-foreground">{{ headText }}</span>
        <Button
          variant="ghost"
          size="sm"
          class="text-muted-foreground"
          data-action="keep-files"
          @click="keepOpen = true"
        >
          <Archive />체크포인트 {{ fmt(withFiles)
          }}<template v-if="keepCount !== null"> · 남길 수 {{ fmt(keepCount) }}</template>
        </Button>
        <span class="ml-auto" />
        <Segmented v-model="by" :options="BY_OPTIONS" label="버전 · 질의" data-action="board-by" />
        <Button
          v-if="by === 'versions'"
          variant="outline"
          :class="{ 'border-primary bg-accent text-accent-foreground hover:bg-accent': showChart }"
          :aria-pressed="showChart"
          data-action="board-chart"
          @click="showChart = !showChart"
        >
          <ChartScatter />그림
        </Button>
      </div>

      <ItemBoard
        v-if="by === 'items'"
        v-model:kind="itemKind"
        v-model:set="itemSet"
        :tools="versionTools"
        :dataset-id="dataset.id"
        :versions="rankedVersions"
        :picked="pickedItem?.item.record_id ?? null"
        :reload-key="itemReload"
        @pick="pickItem"
      />
      <template v-else-if="group">
        <BoardSummary
          :group="group"
          :by-id="byId"
          :can-compare="true"
          :verdicts="verdicts"
          :error="agreementError"
          @pick="pick"
        />
        <BoardChart
          v-if="showChart"
          :group="group"
          :by-id="byId"
          :verdicts="verdicts"
          :picked="comparePair ? null : (pickedInGroup?.id ?? null)"
          @pick="pick"
        />
        <BoardTable
          v-model:sort="sort"
          v-model:fold="fold"
          v-model:extras="extras"
          v-model:base="base"
          :group="group"
          :groups="groups"
          :by-id="byId"
          :picked="comparePair ? null : (pickedInGroup?.id ?? null)"
          :can-compare="true"
          :comparing="comparing"
          :chosen="comparePair && !comparing ? [comparePair.a.id, comparePair.b.id] : chosen"
          :reference-rows="referenceRows"
          @pick="pick"
          @group="chooseGroup"
          @comparing="setComparing"
          @choose="choose"
          @compare="runCompare"
        />
      </template>
    </template>
  </div>

  <KeepFilesDialog v-model:open="keepOpen" :dataset-id="dataset.id" :dataset-name="dataset.name" @saved="refresh" />

  <Teleport defer to="#dataset-side">
    <ItemPanel
      v-if="by === 'items' && pickedItem"
      :key="`item-${pickedItem.item.record_id}`"
      :item="pickedItem.item"
      :labels="pickedItem.labels"
      :versions="rankedVersions"
      :tools="versionTools"
      :dataset-id="dataset.id"
      :is-eval="itemSet === 'eval'"
      @close="pickedItem = null"
      @changed="relabeled"
    />
    <ComparePanel
      v-else-if="by === 'versions' && comparePair"
      :key="`compare-${comparePair.a.id}-${comparePair.b.id}`"
      :a="comparePair.a"
      :b="comparePair.b"
      :by-id="byId"
      :tools="versionTools"
      @close="closePanel"
    />
  </Teleport>
</template>
