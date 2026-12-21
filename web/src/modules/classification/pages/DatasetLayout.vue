<!-- 데이터셋을 불러오고 공통 작업 메뉴에 유형별 상태와 도구를 연결한다. -->
<script setup lang="ts">
import { Ellipsis, House, SearchX, Split, Tags, Trash2, TriangleAlert } from '@lucide/vue'
import { useIntervalFn } from '@vueuse/core'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { RouterLink, RouterView, useRoute, useRouter } from 'vue-router'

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

import { CLASSIFICATION_PLAN_STEPS, classificationHelperApi } from '@/modules/classification/helperApi'
import { analysisFinished } from '@/modules/classification/analysisEvents'
import { getDataset, getMap } from '@/modules/classification/api'
import DatasetDeleteDialog from '@/modules/classification/DatasetDeleteDialog.vue'
import ExportDialog from '@/modules/classification/ExportDialog.vue'
import { provideDatasetRefresh } from '@/modules/classification/datasetRefresh'
import { loadDatasets } from '@/modules/classification/datasets'
import { TRAINING_PLAN_STEPS, trainingHelperApi } from '@/modules/classification/training/trainingHelperApi'
import { trainingClock, useTraining } from '@/modules/classification/training/useTraining'
import { scoreText } from '@/modules/classification/training/words'
import type { DatasetRead } from '@/modules/classification/types'

// 데이터셋 화면의 탭. count는 탭 이름 옆의 건수
interface DatasetTab {
  key: string
  name: string
  routeName: string
  count?: (dataset: DatasetRead) => number
}

// 학습 · 모델 모드의 탭. 건수는 학습 상태에서 읽는다(modeCounts). 탭 안의 다른 화면(버전 페이지)은 alsoRoutes
interface ModeTab {
  key: 'run' | 'versions' | 'try' | 'eval'
  name: string
  routeName: string
  alsoRoutes?: string[]
}

// 데이터셋 화면의 모드(주소의 meta.mode, 없으면 데이터)
type DatasetMode = 'data' | 'training' | 'models'

const TABS: DatasetTab[] = [
  { key: 'work', name: '수정 및 검토', routeName: 'classification-work' },
  { key: 'activity', name: '작업 이력', routeName: 'classification-activity' },
  { key: 'diagnosis', name: '진단', routeName: 'classification-diagnosis' },
  {
    key: 'data',
    name: '데이터',
    routeName: 'classification-data',
    count: (dataset) => dataset.record_count,
  },
  { key: 'suggestions', name: '수정 제안', routeName: 'classification-suggestions' },
  {
    key: 'labels',
    name: '라벨',
    routeName: 'classification-labels',
    count: (dataset) => dataset.label_count,
  },
  {
    key: 'splits',
    name: '분할',
    routeName: 'classification-splits',
    count: (dataset) => dataset.split_count,
  },
  {
    key: 'trash',
    name: '휴지통',
    routeName: 'classification-trash',
    count: (dataset) => dataset.trash_count,
  },
  { key: 'imports', name: '가져온 기록', routeName: 'classification-imports' },
]

const TRAINING_TABS: ModeTab[] = [{ key: 'run', name: '진행', routeName: 'classification-training' }]

const MODEL_TABS: ModeTab[] = [
  { key: 'versions', name: '버전', routeName: 'classification-models', alsoRoutes: ['classification-model'] },
  { key: 'try', name: '써 보기', routeName: 'classification-models-try' },
  { key: 'eval', name: '평가', routeName: 'classification-models-eval' },
]

// 모드 칸 머리 · 탭 줄 이름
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
const exportOpen = ref(false)
// 제안 탭 이름 옆: 판단을 기다리는 오라벨 의심 수. 뜻 분석이 없거나 못 읽었으면 null
const openSuggestions = ref<number | null>(null)
let controller: AbortController | null = null

const mode = computed<DatasetMode>(() =>
  route.meta.mode === 'training' || route.meta.mode === 'models' ? route.meta.mode : 'data',
)
const isTraining = computed(() => mode.value === 'training')
const isModels = computed(() => mode.value === 'models')
// 학습 · 모델 모드의 탭 줄(데이터 모드면 null)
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
// 탭이 지금 화면인지(탭 안의 다른 화면 포함)

const crumbs = computed(() => {
  const home = { label: '분류 데이터셋', icon: Tags, to: '/datasets?type=classification' }
  if (notFound.value) return [home, { label: '없는 데이터셋' }]
  const name = dataset.value?.name ?? '…'
  const tabName = currentTab.value?.name
  const datasetCrumb = { label: name, to: tabName ? `/classification/${datasetId.value}` : undefined }
  if (modeTabs.value) {
    const { crumb, path, tabs } = modeTabs.value
    const modeCrumb = { label: crumb, to: `/classification/${datasetId.value}/${path}` }
    if (route.name === 'classification-model') {
      const versionsCrumb = { label: '버전', to: `/classification/${datasetId.value}/models` }
      return [home, datasetCrumb, modeCrumb, versionsCrumb, { label: `#${route.params.number}` }]
    }
    return [home, datasetCrumb, modeCrumb, { label: tabName ?? tabs[0].name }]
  }
  return tabName ? [home, datasetCrumb, { label: tabName }] : [home, datasetCrumb]
})

const doneModels = computed(() => (training.state.value?.models ?? []).filter((model) => model.status === 'done'))
// 틀린 것 · 평가셋 탭이 먼저 보이는 버전: 가장 좋은 버전 → 가장 최근에 끝난 버전
const shownModel = computed(() => training.bestModel.value ?? doneModels.value[0] ?? null)
// 이 데이터셋에서 메모리에 로드한 버전(머리의 '로드됨' · 써 보기 탭의 수)
const loadedHere = computed(() => loadedItems.value.filter((item) => item.dataset_id === datasetId.value))
// 학습 머리의 평가셋 수(데이터 쪽 분할)
const evalCount = computed(() => shownModel.value?.eval_count ?? training.state.value?.plan.eval_rows ?? null)
const modeCounts = computed<Record<ModeTab['key'], number | null>>(() => {
  return {
    run: null,
    // 버전: 학습한 모든 버전(멈춤 · 실패 포함, 버전 표에 보이는 수)
    versions: training.state.value ? training.state.value.models.length : null,
    // 써 보기: 이 데이터셋에서 로드한 버전 수(없으면 숨김)
    try: loadedHere.value.length || null,
    // 평가: 수를 붙이지 않는다(칸 수는 표에서 본다)
    eval: null,
  }
})

const helperApi = computed(() => (isTraining.value ? trainingHelperApi : classificationHelperApi))
const helperSteps = computed(() => (isTraining.value ? TRAINING_PLAN_STEPS : CLASSIFICATION_PLAN_STEPS))
const helperTitle = computed(() => (isTraining.value ? '학습 에이전트' : 'TADA 에이전트'))

watch(datasetId, loadDataset, { immediate: true })
watch([datasetId, () => analysisFinished(datasetId.value)], loadSuggestionCount, { immediate: true })
// 에이전트가 데이터를 바꾸면 머리 · 탭의 건수와 제안 대기 수를 다시 읽는다.
watch(helperChanged, () => void refreshDataset())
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

/** 제안 대기 수를 뜻 분석 상태에서 읽는다. 못 읽으면 배지를 뗀다(탭은 그대로 쓸 수 있다). */
async function loadSuggestionCount(): Promise<void> {
  const id = datasetId.value
  try {
    const state = await getMap(id)
    if (id === datasetId.value) openSuggestions.value = state.checks?.suspects.open ?? null
  } catch {
    if (id === datasetId.value) openSuggestions.value = null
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

/** 머리 · 탭의 건수와 사이드바 목록을 다시 읽는다. 지금 보이는 것은 그대로 두고 바꿔 끼운다(탭을 다시 그리지 않게). */
async function refreshDataset(): Promise<void> {
  const id = datasetId.value
  void loadDatasets()
  try {
    const fresh = await getDataset(id)
    // 읽는 사이 다른 데이터셋으로 옮겼으면 버린다.
    if (id === datasetId.value) dataset.value = fresh
  } catch {
    // 건수만 못 바꾼다. 다음에 머리를 읽을 때 맞춰진다.
  }
  void loadSuggestionCount()
}

provideDatasetRefresh(refreshDataset)

function onDeleted(): void {
  void loadDatasets()
  void router.push('/')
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
    <div class="dataset-workspace min-w-0 flex-1" data-kind="classification">
      <template v-if="dataset">
        <DatasetHeader
          :key="dataset.id"
          kind="classification"
          :dataset="dataset"
          :tabs="TABS.map((t) => ({ ...t, count: t.count?.(dataset!) }))"
          :model-tabs="MODEL_TABS.map((t) => ({ ...t, count: modeCounts[t.key] ?? undefined }))"
          :busy="trainingClock(training.state.value, now)"
          :pending="openSuggestions"
          has-map
          @export="exportOpen = true"
        >
          <template #badges><DatasetJobs :dataset-id="dataset.id" @finished="refreshDataset" /> </template>
          <template #facts>
            <div
              v-if="isTraining"
              class="flex flex-wrap items-center gap-x-2 gap-y-1 [&>span:first-child]:hidden"
              data-training-facts
            >
              <span class="text-border-strong">/</span>
              <span
                >모델 <b class="font-semibold text-foreground">{{ fmt(doneModels.length) }}</b></span
              >
              <template v-if="training.bestModel.value">
                <span class="text-border-strong">/</span>
                <span>
                  가장 좋은
                  <b class="font-semibold text-foreground">
                    #{{ training.bestModel.value.number }} · F1 {{ scoreText(training.bestModel.value.score) }}
                  </b>
                </span>
              </template>
              <template v-if="evalCount !== null">
                <span class="text-border-strong">/</span>
                <span
                  >평가셋 <b class="font-semibold text-foreground">{{ fmt(evalCount) }}</b></span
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
                  <b class="font-semibold text-foreground">
                    #{{ training.bestModel.value.number }} · F1 {{ scoreText(training.bestModel.value.score) }}
                  </b>
                </span>
              </template>
              <template v-if="loadedHere.length">
                <span class="text-border-strong">/</span>
                <RouterLink
                  :to="{
                    name: 'classification-models-try',
                    params: { datasetId },
                    query: { model: loadedHere[0].number },
                  }"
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
              <span class="text-border-strong">/</span>
              <span
                >문장 <b class="font-semibold text-foreground">{{ fmt(dataset.record_count) }}</b></span
              >
              <span class="text-border-strong">/</span>
              <span
                >라벨 <b class="font-semibold text-foreground">{{ fmt(dataset.label_count) }}</b></span
              >
              <span class="text-border-strong">/</span>
              <span
                >수정 <b class="font-semibold text-foreground">{{ dateTimeText(dataset.updated_at) }}</b></span
              >
              <template v-if="training.bestModel.value">
                <span class="text-border-strong">/</span>
                <span>
                  모델
                  <b class="font-semibold text-foreground">
                    #{{ training.bestModel.value.number }} · F1 {{ scoreText(training.bestModel.value.score) }}
                  </b>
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
                <DropdownMenuItem
                  data-action="open-split"
                  @select="router.push({ name: 'classification-splits', params: { datasetId: dataset.id } })"
                >
                  <Split />분할
                </DropdownMenuItem>
                <DropdownMenuItem class="text-danger-ink" data-action="open-dataset-delete" @select="deleteOpen = true">
                  <Trash2 />데이터셋 지우기
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </template>
        </DatasetHeader>
        <DatasetDeleteDialog v-model:open="deleteOpen" :dataset="dataset" @deleted="onDeleted" />
        <ExportDialog v-model:open="exportOpen" :dataset="dataset" />
      </template>
      <div v-else class="page space-y-5" aria-busy="true">
        <Skeleton class="h-8 w-48" /><Skeleton class="h-14 w-full" />
      </div>

      <RouterView v-if="dataset" v-slot="{ Component }">
        <component :is="Component" :dataset="dataset" />
      </RouterView>
    </div>
    <div id="dataset-side" class="sticky top-[52px] z-20 self-start" />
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
