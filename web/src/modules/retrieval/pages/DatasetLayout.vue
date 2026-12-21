<!-- 데이터셋을 불러오고 공통 작업 메뉴에 유형별 상태와 도구를 연결한다. -->
<script setup lang="ts">
import { Ellipsis, House, SearchX, Settings2, Split, Stamp, TextSearch, Trash2, TriangleAlert } from '@lucide/vue'
import { useIntervalFn } from '@vueuse/core'
import { computed, onBeforeUnmount, onMounted, provide, ref, watch } from 'vue'
import { RouterLink, RouterView, useRoute, useRouter } from 'vue-router'

import { isConnected } from '@/system/readiness'

import { helperChanged, isHelperOpen, setHelperOpen, toggleHelper } from '@/system/helper/helperSignals'
import HelperPanel from '@/system/helper/HelperPanel.vue'
import { helperEnter, helperLeave } from '@/system/helper/helperMotion'
import { dateTimeText, fmt } from '@/system/format'
import { ApiError, errorMessage, isAbortError } from '@/system/http'
import DatasetHeader from '@/system/layout/DatasetHeader.vue'
import DatasetJobs from '@/system/layout/DatasetJobs.vue'
import TopBar from '@/system/layout/TopBar.vue'
import { loadedItems, startLoadedPolling } from '@/system/models/loaded'
import { Button } from '@/system/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/system/ui/dropdown-menu'
import { Skeleton } from '@/system/ui/skeleton'

import { getDataset, listSuggestions } from '@/modules/retrieval/api'
import DatasetDeleteDialog from '@/modules/retrieval/DatasetDeleteDialog.vue'
import { provideDatasetRefresh, RETRIEVAL_GUIDE } from '@/modules/retrieval/datasetRefresh'
import { loadDatasets } from '@/modules/retrieval/datasets'
import ExportDialog from '@/modules/retrieval/ExportDialog.vue'
import { RETRIEVAL_PLAN_STEPS, retrievalHelperApi } from '@/modules/retrieval/helperApi'
import { jobFinished } from '@/modules/retrieval/jobEvents'
import RepeatsDialog from '@/modules/retrieval/RepeatsDialog.vue'
import SettingsDialog from '@/modules/retrieval/SettingsDialog.vue'
import StageNo from '@/modules/retrieval/StageNo.vue'
import { TRAINING_PLAN_STEPS, trainingHelperApi } from '@/modules/retrieval/training/trainingHelperApi'
import { trainingClock, useTraining } from '@/modules/retrieval/training/useTraining'
import { scoreText } from '@/modules/retrieval/training/words'
import type { DatasetRead } from '@/modules/retrieval/types'
import { provideWorkspace } from '@/modules/retrieval/workspace'

interface DatasetTab {
  key: string
  name: string
  routeName: string
  count?: (dataset: DatasetRead) => number
}

// 학습 · 모델 모드의 탭. 탭 안의 다른 화면(버전 페이지)은 alsoRoutes
interface ModeTab {
  key: 'run' | 'preview' | 'versions' | 'try' | 'eval'
  name: string
  routeName: string
  alsoRoutes?: string[]
}

// 데이터셋 화면의 모드(주소의 meta.mode, 없으면 데이터)
type DatasetMode = 'data' | 'training' | 'models'

const TABS: DatasetTab[] = [
  { key: 'work', name: '수정 및 검토', routeName: 'retrieval-work' },
  { key: 'activity', name: '작업 이력', routeName: 'retrieval-activity' },
  { key: 'diagnosis', name: '진단', routeName: 'retrieval-diagnosis' },
  { key: 'data', name: '데이터', routeName: 'retrieval-data' },
  { key: 'knowledge', name: '지식 정리', routeName: 'retrieval-knowledge' },
  { key: 'suggestions', name: '수정 제안', routeName: 'retrieval-suggestions' },
  { key: 'corpus', name: '원문 · 문서 관리', routeName: 'retrieval-corpus' },
  { key: 'splits', name: '분할', routeName: 'retrieval-splits', count: (dataset) => dataset.split_count },
  { key: 'trash', name: '휴지통', routeName: 'retrieval-trash', count: (dataset) => dataset.trash_count },
  { key: 'imports', name: '가져온 기록', routeName: 'retrieval-imports' },
]

const TRAINING_TABS: ModeTab[] = [{ key: 'run', name: '진행', routeName: 'retrieval-training' }]
const MODEL_TABS: ModeTab[] = [
  { key: 'preview', name: '검색 시험', routeName: 'retrieval-models-preview' },
  { key: 'versions', name: '버전', routeName: 'retrieval-models', alsoRoutes: ['retrieval-model'] },
  { key: 'try', name: '학습 모델 써 보기', routeName: 'retrieval-models-try' },
  { key: 'eval', name: '평가', routeName: 'retrieval-models-eval' },
]
const MODE_TABS: Record<
  Exclude<DatasetMode, 'data'>,
  { tabs: ModeTab[]; label: string; crumb: string; path: string }
> = {
  training: { tabs: TRAINING_TABS, label: '학습 화면', crumb: '학습', path: 'training' },
  models: { tabs: MODEL_TABS, label: '모델 화면', crumb: '모델', path: 'models' },
}

// 모드 바꾸기의 학습 칸 시간을 다시 그리는 간격(밀리초)
const CLOCK_MS = 30_000

const route = useRoute()
const router = useRouter()

const datasetId = computed(() => Number(route.params.datasetId))
const dataset = ref<DatasetRead | null>(null)
const notFound = ref(false)
const loadError = ref<string | null>(null)
const deleteOpen = ref(false)
const settingsOpen = ref(false)
const exportOpen = ref(false)
const preferredFormat = ref<'corpus' | 'beir' | null>(null)
// 제안 탭 옆: 판단을 기다리는 제안 수. 모르면 null
const openSuggestions = ref<number | null>(null)
let controller: AbortController | null = null

// 반복 구간 고르기 창: 주소의 ?repeats=1이 열림이다(진단의 검사 줄이 이 주소로 온다).
const repeatsOpen = computed({
  get: () => route.query.repeats === '1',
  set: (isOpen: boolean) => {
    const { repeats: _repeats, ...rest } = route.query
    void router.replace({ query: isOpen ? { ...rest, repeats: '1' } : rest })
  },
})

const mode = computed<DatasetMode>(() =>
  route.meta.mode === 'training' || route.meta.mode === 'models' ? route.meta.mode : 'data',
)
const isTraining = computed(() => mode.value === 'training')
const isModels = computed(() => mode.value === 'models')
const modeTabs = computed(() => (mode.value === 'data' ? null : MODE_TABS[mode.value]))
const training = useTraining(() => datasetId.value)
const now = ref(Date.now())
useIntervalFn(() => (now.value = Date.now()), CLOCK_MS)
const currentTab = computed(
  () =>
    [...TABS, ...TRAINING_TABS, ...MODEL_TABS].find(
      (tab) => tab.routeName === route.name || ('alsoRoutes' in tab && tab.alsoRoutes?.includes(String(route.name))),
    ) ?? null,
)

const crumbs = computed(() => {
  const home = { label: '검색 데이터셋', icon: TextSearch, to: '/datasets?type=retrieval' }
  if (notFound.value) return [home, { label: '없는 데이터셋' }]
  const name = dataset.value?.name ?? '…'
  const tabName = currentTab.value?.name
  const datasetCrumb = { label: name, to: tabName ? `/retrieval/${datasetId.value}` : undefined }
  if (modeTabs.value) {
    const { crumb, path, tabs } = modeTabs.value
    const modeCrumb = { label: crumb, to: `/retrieval/${datasetId.value}/${path}` }
    if (route.name === 'retrieval-model') {
      const versionsCrumb = { label: '버전', to: `/retrieval/${datasetId.value}/models` }
      return [home, datasetCrumb, modeCrumb, versionsCrumb, { label: `#${route.params.number}` }]
    }
    return [home, datasetCrumb, modeCrumb, { label: tabName ?? tabs[0].name }]
  }
  return tabName ? [home, datasetCrumb, { label: tabName }] : [home, datasetCrumb]
})

const doneModels = computed(() => (training.state.value?.models ?? []).filter((model) => model.status === 'done'))
const loadedHere = computed(() => loadedItems.value.filter((item) => item.dataset_id === datasetId.value))
const evalCount = computed(() => training.state.value?.plan.eval_queries ?? null)
const modeCounts = computed<Record<ModeTab['key'], number | null>>(() => ({
  run: null,
  preview: null,
  versions: training.state.value ? training.state.value.models.length : null,
  try: loadedHere.value.length || null,
  eval: null,
}))

const helperApi = computed(() => (isTraining.value ? trainingHelperApi : retrievalHelperApi))
const helperSteps = computed(() => {
  if (isTraining.value) return TRAINING_PLAN_STEPS
  return isConnected('llm') ? RETRIEVAL_PLAN_STEPS : []
})
const helperTitle = computed(() => (isTraining.value ? '학습 에이전트' : 'TADA 에이전트'))

watch(datasetId, loadDataset, { immediate: true })
watch(dataset, loadCounts, { immediate: true })
watch([helperChanged, () => jobFinished(datasetId.value)], () => void refreshDataset())
onMounted(() => window.addEventListener('keydown', onKeydown))
onMounted(startLoadedPolling)
onBeforeUnmount(() => {
  controller?.abort()
  window.removeEventListener('keydown', onKeydown)
})

/** ⌘J(맥) · Ctrl+J: 에이전트 창을 열고 닫는다. */
function onKeydown(event: KeyboardEvent): void {
  const isToggle = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'j'
  // 모델 모드에는 에이전트가 없다
  if (!isToggle || notFound.value || isModels.value) return
  event.preventDefault()
  toggleHelper()
}

/** 제안 대기 수. 못 읽으면 배지를 뗀다. */
async function loadCounts(): Promise<void> {
  const current = dataset.value
  // 질의가 없는 문서 전용 데이터에는 질의별 판정 제안도 없다.
  if (!current?.query_count) {
    openSuggestions.value = null
    return
  }
  const id = current.id
  try {
    const page = await listSuggestions(id, { limit: 1 })
    if (current === dataset.value) openSuggestions.value = Object.values(page.pending_counts).reduce((a, b) => a + b, 0)
  } catch {
    if (current === dataset.value) openSuggestions.value = null
  }
}

async function loadDataset(): Promise<void> {
  controller?.abort()
  const current = new AbortController()
  controller = current
  dataset.value = null
  notFound.value = false
  loadError.value = null
  try {
    dataset.value = await getDataset(datasetId.value, current.signal)
  } catch (error) {
    if (isAbortError(error)) return
    const isMissing = error instanceof ApiError && error.status === 404
    if (isMissing) notFound.value = true
    else loadError.value = errorMessage(error)
  }
}

/** 머리 · 탭의 수와 사이드바 목록을 다시 읽는다. 보이는 것은 그대로 두고 바꿔 끼운다. */
async function refreshDataset(): Promise<void> {
  const id = datasetId.value
  void loadDatasets()
  try {
    const fresh = await getDataset(id)
    if (id === datasetId.value) dataset.value = fresh
  } catch {
    // 수만 못 바꾼다. 다음에 머리를 읽을 때 맞춰진다.
  }
}

provideDatasetRefresh(refreshDataset)
const memory = provideWorkspace(datasetId)
watch(() => route.fullPath, (path) => {
  if (route.name === 'retrieval-data' || route.name === 'retrieval-corpus') memory.returnTo = path
}, { immediate: true })
provide(RETRIEVAL_GUIDE, {
  training: training.state,
  openExport(format) {
    preferredFormat.value = format
    exportOpen.value = true
  },
  openSettings() {
    settingsOpen.value = true
  },
})

function onDeleted(): void {
  void loadDatasets()
  void router.push('/')
}
function openExportDialog() {
  preferredFormat.value = null
  exportOpen.value = true
}
</script>

<template>
  <TopBar :crumbs="crumbs" />

  <div v-if="notFound" class="page">
    <section class="card flex flex-col items-center px-6 py-12 text-center" aria-label="없는 데이터셋">
      <span class="grid size-11 place-items-center rounded-xl bg-muted">
        <SearchX class="size-5 text-muted-foreground" />
      </span>
      <div class="mt-3 text-title font-semibold">없는 데이터셋</div>
      <div class="mt-1 font-mono text-meta text-muted-foreground">#{{ route.params.datasetId }}</div>
      <Button variant="outline" class="mt-5" as-child>
        <RouterLink to="/"><House />홈으로</RouterLink>
      </Button>
    </section>
  </div>

  <div v-else-if="loadError" class="page">
    <section class="card flex h-28 items-center justify-center gap-3 text-ui" aria-label="데이터셋 오류">
      <TriangleAlert class="size-4 text-danger" />
      <span class="font-medium">데이터셋</span>
      <span class="font-semibold text-danger-ink">오류</span>
      <span class="text-muted-foreground">{{ loadError }}</span>
      <Button variant="outline" size="sm" @click="loadDataset">다시 불러오기</Button>
    </section>
  </div>

  <div v-else class="flex flex-1 items-start" data-helper-region>
    <div class="dataset-workspace min-w-0 flex-1" data-kind="retrieval">
      <template v-if="dataset">
        <DatasetHeader
          :key="dataset.id"
          kind="retrieval"
          :dataset="dataset"
          :tabs="TABS.map((t) => ({ ...t, count: t.count?.(dataset!) }))"
          :model-tabs="MODEL_TABS.map((t) => ({ ...t, count: modeCounts[t.key] ?? undefined }))"
          :busy="trainingClock(training.state.value, now)"
          :pending="openSuggestions"
          has-map
          remember-list
          :documents-first="!!dataset.document_count && !dataset.query_count"
          @export="openExportDialog"
        >
          <template #badges><DatasetJobs :dataset-id="dataset.id" /> </template>
          <template #facts>
            <div
              v-if="isTraining"
              class="flex flex-wrap items-center gap-x-2 gap-y-1 [&>span:first-child]:hidden"
              data-training-facts
            >
              <span class="text-border-strong">/</span>
              <span
                >버전 <b class="font-semibold text-foreground">{{ fmt(doneModels.length) }}</b></span
              >
              <template v-if="training.bestModel.value">
                <span class="text-border-strong">/</span>
                <span>
                  가장 좋은
                  <b class="font-semibold text-foreground"
                    >#{{ training.bestModel.value.number }} · nDCG@10 {{ scoreText(training.bestModel.value.score) }}</b
                  >
                </span>
              </template>
              <template v-if="evalCount !== null">
                <span class="text-border-strong">/</span>
                <span
                  >평가 질의 <b class="font-semibold text-foreground">{{ fmt(evalCount) }}</b></span
                >
              </template>
            </div>
            <div
              v-else-if="isModels"
              class="flex flex-wrap items-center gap-x-2 gap-y-1 [&>span:first-child]:hidden"
              data-models-facts
            >
              <span class="text-border-strong">/</span>
              <span
                >버전 <b class="font-semibold text-foreground">{{ fmt(modeCounts.versions ?? 0) }}</b></span
              >
              <template v-if="training.bestModel.value">
                <span class="text-border-strong">/</span>
                <span>
                  가장 좋은
                  <b class="font-semibold text-foreground"
                    >#{{ training.bestModel.value.number }} · nDCG@10 {{ scoreText(training.bestModel.value.score) }}</b
                  >
                </span>
              </template>
              <template v-if="loadedHere.length">
                <span class="text-border-strong">/</span>
                <RouterLink
                  :to="{ name: 'retrieval-models-try', params: { datasetId }, query: { model: loadedHere[0].number } }"
                  class="inline-flex h-[18px] items-center gap-1 rounded-[5px] bg-muted px-1.5 text-[11px] font-semibold text-muted-foreground hover:text-foreground"
                  data-head-loaded
                >
                  <span
                    class="size-1.5 rounded-full"
                    :class="loadedHere[0].phase === 'ok' ? 'bg-success' : 'bg-primary'"
                  />
                  {{ loadedHere[0].phase_text }} #{{ loadedHere[0].number }} · {{ loadedHere[0].device }}
                </RouterLink>
              </template>
            </div>
            <div v-else class="flex flex-wrap items-center gap-x-2 gap-y-1 [&>span:first-child]:hidden">
              <template v-if="dataset.entry_stage">
                <span class="text-border-strong">/</span>
                <span class="inline-flex items-center gap-1"
                  >시작 단계 <StageNo :no="dataset.entry_stage" size="xs"
                /></span>
              </template>
              <span class="text-border-strong">/</span>
              <span
                >질의 <b class="font-semibold text-foreground">{{ fmt(dataset.query_count) }}</b></span
              >
              <span class="text-border-strong">/</span>
              <span
                >문서 <b class="font-semibold text-foreground">{{ fmt(dataset.document_count) }}</b></span
              >
              <span class="text-border-strong">/</span>
              <span>
                정답 <b class="font-semibold text-foreground">{{ fmt(dataset.positive_count) }}</b> · 오답
                <b class="font-semibold text-foreground">{{ fmt(dataset.negative_count) }}</b>
              </span>
              <span class="text-border-strong">/</span>
              <span
                >수정 <b class="font-semibold text-foreground">{{ dateTimeText(dataset.updated_at) }}</b></span
              >
              <template v-if="training.bestModel.value">
                <span class="text-border-strong">/</span>
                <span>
                  모델
                  <b class="font-semibold text-foreground"
                    >#{{ training.bestModel.value.number }} · nDCG@10 {{ scoreText(training.bestModel.value.score) }}</b
                  >
                </span>
              </template>
            </div>
          </template>
          <template #menu>
            <DropdownMenu>
              <DropdownMenuTrigger as-child>
                <Button
                  variant="quiet"
                  size="icon-sm"
                  class="shrink-0"
                  aria-label="데이터셋 메뉴"
                  data-action="dataset-menu"
                >
                  <Ellipsis />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" class="min-w-44">
                <DropdownMenuItem v-if="dataset.settings" data-action="open-settings" @select="settingsOpen = true">
                  <Settings2 />설정
                </DropdownMenuItem>
                <DropdownMenuItem
                  v-if="dataset.query_count"
                  data-action="open-split"
                  @select="router.push({ name: 'retrieval-splits', params: { datasetId: dataset.id } })"
                >
                  <Split />분할
                </DropdownMenuItem>
                <DropdownMenuItem v-if="dataset.document_count" data-action="open-repeats" @select="repeatsOpen = true">
                  <Stamp />반복 구간
                </DropdownMenuItem>
                <DropdownMenuItem class="text-danger-ink" data-action="open-dataset-delete" @select="deleteOpen = true">
                  <Trash2 />데이터셋 지우기
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </template>
        </DatasetHeader>
        <DatasetDeleteDialog v-model:open="deleteOpen" :dataset="dataset" @deleted="onDeleted" />
        <SettingsDialog
          v-if="dataset.settings"
          v-model:open="settingsOpen"
          :dataset-id="dataset.id"
          :settings="dataset.settings"
          @saved="refreshDataset"
        />
        <ExportDialog v-model:open="exportOpen" :dataset="dataset" :preferred-format="preferredFormat" />
        <RepeatsDialog v-model:open="repeatsOpen" :dataset-id="dataset.id" @changed="refreshDataset" />
      </template>
      <div v-else class="page space-y-5" aria-busy="true">
        <Skeleton class="h-8 w-48" /><Skeleton class="h-14 w-full" />
      </div>

      <RouterView v-if="dataset" v-slot="{ Component }">
        <component :is="Component" :dataset="dataset" />
      </RouterView>
    </div>
    <div id="dataset-side" class="sticky top-[52px] z-20 self-start max-sm:z-45" />
    <!-- 사람이 열고 닫으면 창이 부드럽게 붙고 떨어진다(system/helper/helperMotion.ts) -->
    <Transition :css="false" @enter="helperEnter" @leave="helperLeave">
      <HelperPanel
        v-if="isHelperOpen && dataset && !isModels"
        :key="isTraining ? 'training' : 'data'"
        :dataset-id="datasetId"
        :api="helperApi"
        :plan-steps="helperSteps"
        :title="helperTitle"
        @close="setHelperOpen(false)"
      />
    </Transition>
  </div>
</template>
