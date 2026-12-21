<!-- 목적에 맞는 다음 작업과 세부 검사. 검사 단계와 작업 목적은 별개로 바꿀 수 있다. -->
<script setup lang="ts">
import { Clock, FileText, Layers, LoaderCircle, MessageCircleQuestion, Pickaxe, RefreshCw, TriangleAlert } from '@lucide/vue'
import { computed, inject, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'

import { openConnectionSettings } from '@/system/connections/connections'
import { isConnected, readiness } from '@/system/readiness'
import { useDatasetJobs } from '@/system/datasetJobs'
import CheckGroup from '@/system/diagnosis/CheckGroup.vue'
import { helperChanged } from '@/system/helper/helperSignals'
import { clockText, fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { pushToast } from '@/system/toasts'
import { Button } from '@/system/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/system/ui/dialog'
import { Skeleton } from '@/system/ui/skeleton'

import { getOverview, mine, remine } from '@/modules/retrieval/api'
import { RETRIEVAL_GUIDE } from '@/modules/retrieval/datasetRefresh'
import { miningCounts, recommendedGoal, savedGoal, type Goal } from '@/modules/retrieval/diagnosis/guidance'
import BinCard from '@/modules/retrieval/diagnosis/BinCard.vue'
import { CHECK_WORDS, toCheck } from '@/modules/retrieval/diagnosis/checks'
import StatusCard from '@/modules/retrieval/diagnosis/StatusCard.vue'
import { jobFinished } from '@/modules/retrieval/jobEvents'
import { shortModelName, useAnalysis } from '@/modules/retrieval/map/analysis'
import StageNo from '@/modules/retrieval/StageNo.vue'
import type { DatasetRead, OverviewRead } from '@/modules/retrieval/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 읽는 동안 보일 회색 줄 수
const SKELETON_ROWS = 5

// 넘어가기가 '지금'일 때 보일 단계: 질의 만들기 → 2, 오답 찾기 · 내보내기 → 3
const STAGE_OF_MOVE = { generate: 2, mine: 3, export: 3 } as const

// 단계 카드 머리의 아이콘 (1 문서 · 2 질의 · 3 하드 네거티브)
const STAGE_ICONS: Record<number, typeof Clock> = { 1: FileText, 2: MessageCircleQuestion, 3: Layers }

// 검사가 없을 때 단계 카드의 빈 줄
const EMPTY_TEXT: Record<number, string> = { 1: '문서를 가져오면 검사할 수 있습니다.', 2: '질문과 정답을 가져오거나 TADA 에이전트로 질문을 만드세요.', 3: '먼저 질문에 정답 문서를 연결하세요.' }

const route = useRoute()
const router = useRouter()

const datasetId = computed(() => Number(route.params.datasetId))
const guide = inject(RETRIEVAL_GUIDE)!
const choice = ref<Goal | null>(null)
const overview = ref<OverviewRead | null>(null)
const recommendation = computed(() => recommendedGoal({
  shape: props.dataset.shape,
  query_count: overview.value?.query_count ?? props.dataset.query_count,
  negative_count: overview.value?.negative_count ?? props.dataset.negative_count,
}))
const goal = computed(() => choice.value ?? recommendation.value)
const preference = computed(() => `dent.retrieval.goal.${datasetId.value}`)
watch(preference, (key) => {
  choice.value = null
  try {
    choice.value = savedGoal(localStorage.getItem(key))
  } catch { /* 저장소를 사용할 수 없으면 현재 탭에서만 기억한다. */ }
}, { immediate: true })

function chooseGoal(value: Goal) {
  choice.value = value
  try {
    localStorage.setItem(preference.value, value)
  } catch { /* 저장할 수 없어도 선택은 유지한다. */ }
  if (route.query.stage) void router.replace({ query: { ...route.query, stage: undefined } })
}

const analysis = useAnalysis(datasetId)
const loadError = ref<string | null>(null)
let controller: AbortController | null = null

const checks = computed(() => (overview.value ? overview.value.checks.map((check) => toCheck(check, datasetId.value)) : []))

// 고른 단계: 주소 ?stage= → 없으면 지금 단계(넘어가기면 그 다음 단계) → 입구
const selected = computed(() => {
  const asked = Number(route.query.stage)
  if ([1, 2, 3].includes(asked)) return asked
  if (goal.value === 'index' || !overview.value?.query_count) return 1
  if (goal.value === 'evaluation') return 2
  const current = overview.value?.flow.current
  if (typeof current === 'number') return current
  if (typeof current === 'string') return STAGE_OF_MOVE[current]
  return overview.value?.flow.entry ?? 1
})
const stage = computed(() => overview.value?.flow.stages.find((item) => item.no === selected.value) ?? null)
const stageChecks = computed(() =>
  checks.value.filter((_check, index) => overview.value!.checks[index].stage === selected.value),
)
const stageUnit = computed(() => (selected.value === 1 ? '문서' : selected.value === 2 ? '질의' : '오답'))

watch(datasetId, loadOverview, { immediate: true })
// 에이전트 · 작업이 데이터를 바꾸면 조용히 다시 읽는다(회색 막대 없이 숫자만 바꿔 끼운다).
watch([helperChanged, () => jobFinished(datasetId.value), () => props.dataset.updated_at], () => {
  if (!overview.value || overview.value.dataset_id !== datasetId.value) return
  void refreshOverview()
  void analysis.reload()
})
// 뜻 분석이 끝나면 진단(기준 검색 점수 · 뜻 검사)이 바뀐다.
watch(
  () => analysis.state.value?.done?.id,
  (next, previous) => {
    if (previous !== undefined && next !== previous) void refreshOverview()
  },
)
onBeforeUnmount(() => controller?.abort())

const details = ref<HTMLElement | null>(null)

async function selectStage(no: number): Promise<void> {
  await router.replace({ query: { ...route.query, stage: String(no) } })
  await nextTick()
  details.value?.scrollIntoView({ block: 'nearest' })
}

async function refreshOverview(): Promise<void> {
  controller?.abort()
  const current = new AbortController()
  controller = current
  try {
    const fresh = await getOverview(datasetId.value, current.signal)
    if (!current.signal.aborted && fresh.dataset_id === datasetId.value) overview.value = fresh
  } catch {
    // 못 읽으면 앞의 값을 그대로 둔다.
  }
}

async function loadOverview(): Promise<void> {
  controller?.abort()
  const current = new AbortController()
  controller = current
  overview.value = null
  loadError.value = null
  try {
    overview.value = await getOverview(datasetId.value, current.signal)
  } catch (error) {
    if (isAbortError(error)) return
    loadError.value = errorMessage(error)
  }
}

// ---------- 오답 찾기 · 다시 찾기 (3단계 카드) ----------

// 찾는 중: 이 데이터셋의 오답 찾기 작업이 기다리거나 도는 동안(다른 화면에서 돌아와도 보인다). 요청을 보내는 동안도.
const datasetJobs = useDatasetJobs(datasetId)
const mineJob = computed(() => datasetJobs.activeOf('retrieval', 'mine'))
const startingMine = ref(false)
const mining = computed(() => startingMine.value || mineJob.value !== null)
const remineOpen = ref(false)
const connected = computed(() => isConnected('embedding'))
const autoRemine = computed(() => (overview.value?.unmined_documents ?? 0) > 0)
const counts = computed(() => miningCounts(
  props.dataset.settings?.negative_pool ?? 20,
  props.dataset.settings?.negatives ?? 7,
  guide.training.value?.plan.settings.negatives,
))
const riskChecks = computed(() => overview.value?.checks.filter(
  (check) => check.grade !== 'good' && ['false_negative', 'same_negative', 'missing', 'conflict', 'no_positive'].includes(check.key),
) ?? [])
const canMine = computed(() => connected.value && !!overview.value?.positive_count && (overview.value?.document_count ?? 0) >= 2)

/** 오답 찾기(모자란 질의만) 또는 다시 찾기(찾은 오답을 떼고 처음부터) 작업을 넣는다. 끝나면 알림이 온다. */
async function startMining(again: boolean): Promise<void> {
  startingMine.value = true
  try {
    await (again ? remine(datasetId.value) : mine(datasetId.value))
    remineOpen.value = false
    await datasetJobs.refresh()
  } catch (error) {
    pushToast({ tone: 'fail', title: '오답 찾기', detail: errorMessage(error), actions: [] })
  } finally {
    startingMine.value = false
  }
}

// 분포 카드의 사실
const answerShapeTotal = computed(() => overview.value?.answer_shapes.reduce((sum, bin) => sum + bin.count, 0) ?? 0)

/** 정답 모양 칸 → 데이터 탭의 그 모양 질의 (분포가 학습에 쓰는 질의로 세므로 같은 상태로 거른다). */
function openAnswerShape(answer: string): void {
  void router.push({ name: 'retrieval-data', params: { datasetId: datasetId.value }, query: { answer, status: 'included' } })
}

const firstRankTotal = computed(() => overview.value?.first_rank.reduce((sum, bin) => sum + bin.count, 0) ?? 0)
const targetModel = computed(() =>
  props.dataset.settings?.target_model ?? readiness.value?.models.find((model) => model.role === 'embedding')?.model ?? null,
)
</script>

<template>
  <div class="max-w-[1320px] space-y-3 px-6 py-6 xl:px-8">
    <section v-if="loadError" class="card flex h-28 items-center justify-center gap-3 text-ui" aria-label="진단 오류">
      <TriangleAlert class="size-4 text-danger" />
      <span class="font-medium">진단</span>
      <span class="font-semibold text-danger-ink">오류</span>
      <span class="text-muted-foreground">{{ loadError }}</span>
      <Button variant="outline" size="sm" @click="loadOverview">다시 불러오기</Button>
    </section>

    <template v-else-if="!overview">
      <section class="card overflow-hidden" aria-busy="true" aria-label="진단 계산 중">
        <div class="flex items-center gap-8 border-b px-6 py-5">
          <div>
            <div class="caps">종합 상태</div>
            <div class="mt-1.5 flex items-center gap-2.5 text-muted-foreground">
              <LoaderCircle class="size-7 animate-spin" />
              <span class="text-kpi font-bold tracking-[-0.03em]">진단 중</span>
            </div>
          </div>
        </div>
        <div class="h-14" />
      </section>
      <section class="card overflow-hidden" aria-busy="true">
        <div v-for="index in SKELETON_ROWS" :key="index" class="flex h-[54px] items-center gap-6 border-b px-5 last:border-b-0">
          <Skeleton class="h-5 w-12" />
          <Skeleton class="h-4 w-24" />
          <Skeleton class="ml-auto h-6 w-14" />
          <Skeleton class="h-5 w-28" />
        </div>
      </section>
    </template>

    <template v-else>
      <StatusCard
        :dataset-id="datasetId"
        :overview="overview"
        :checks="checks"
        :analysis="analysis"
        :selected="selected"
        :goal="goal"
        :recommendation="recommendation"
        @choose="chooseGoal"
        @select="selectStage"
      />

      <div ref="details" class="scroll-mt-16 space-y-3">
        <section v-if="selected === 3 && overview.query_count" class="card space-y-2 px-5 py-4 text-ui" data-mining-guide>
          <div class="flex flex-wrap items-center gap-2">
            <h2 class="mr-auto text-body font-semibold">정답과 비슷하지만 답이 아닌 문서 찾기</h2>
            <Button v-if="dataset.settings" type="button" size="sm" variant="outline" @click="guide.openSettings()">찾기 설정</Button>
            <Button v-if="!connected" type="button" size="sm" variant="outline" @click="openConnectionSettings">임베딩 연결</Button>
            <Button v-if="!canMine" size="sm" as-child>
              <RouterLink :to="{ name: 'retrieval-data', params: { datasetId }, query: { view: 'queries' } }">질문별 직접 판정</RouterLink>
            </Button>
          </div>
          <p class="text-muted-foreground">
            질문마다 오답 후보를 <b class="text-foreground">최대 {{ counts.pool }}개</b>까지 모읍니다.
            진단 기준은 <b class="text-foreground">{{ counts.target }}개</b>이고
            <template v-if="counts.used !== undefined">현재 학습 계획에서는 <b class="text-foreground">{{ counts.used }}개</b>씩 씁니다.</template>
            <template v-else>학습에 쓰는 수는 학습 계획에서 정합니다.</template>
            문서 수와 유사도 조건에 따라 덜 모일 수 있습니다.
          </p>
          <p v-if="!connected">자동으로 찾으려면 임베딩을 연결하세요. 직접 지정한 오답도 학습에 사용할 수 있습니다.</p>
          <p v-else-if="!canMine">문서가 2개 이상이고 정답이 연결된 질문이 있어야 오답을 찾을 수 있습니다.</p>
          <p v-else-if="autoRemine" class="text-warning-ink">
            새 문서 {{ fmt(overview.unmined_documents) }}개가 있어 이전에 자동으로 찾은 오답을 교체합니다. 원본과 직접 판정한 오답은 유지합니다.
          </p>
          <p v-else>
            <b>오답 찾기</b>는 정답이 있는 질문에 부족한 후보를 더합니다.
            <template v-if="overview.negative_count"><b>다시 찾기</b>는 이전에 자동으로 찾은 오답만 교체합니다.</template>
          </p>
          <p v-if="riskChecks.length" class="text-warning-ink">
            먼저 확인할 항목 ·
            {{ riskChecks.map((check) => CHECK_WORDS[check.key]?.name ?? check.key).join(' · ') }}
          </p>
          <p class="text-muted-foreground">
            자동으로 찾은 문서에도 정답이 섞일 수 있습니다.
            <template v-if="!isConnected('decision_model')">판정 모델이 연결되지 않아 거짓 오답을 자동으로 확인할 수 없습니다.</template>
            <RouterLink class="font-semibold text-accent-foreground underline" :to="{ name: 'retrieval-data', params: { datasetId }, query: { view: 'queries' } }">질문별 검토</RouterLink>
          </p>
        </section>
        <CheckGroup
          v-if="stageChecks.length && stage"
          :icon="STAGE_ICONS[selected]"
          :name="stage.name"
          :checks="stageChecks"
          :words="CHECK_WORDS"
          :data-stage-card="selected"
        >
          <template v-if="selected === 3 && overview.query_count && canMine" #actions>
            <Button
              type="button"
              variant="outline"
              size="sm"
              :disabled="mining"
              data-action="mine"
              @click="autoRemine ? (remineOpen = true) : startMining(false)"
            >
              <LoaderCircle v-if="mineJob" class="animate-spin" /><Pickaxe v-else />{{ mineJob ? '찾는 중' : autoRemine ? '오답 다시 찾기' : '오답 찾기' }}
            </Button>
            <Button
              v-if="overview.negative_count && !autoRemine"
              type="button"
              variant="quiet"
              size="sm"
              :disabled="mining"
              data-action="remine"
              @click="remineOpen = true"
            >
              <RefreshCw />다시 찾기
            </Button>
          </template>
          <template #facts>
            <StageNo :no="selected" size="xs" />
            <span>{{ stageUnit }} <b class="font-semibold text-foreground">{{ fmt(stage.count) }}</b></span>
            <span class="text-border-strong">·</span>
            <span>{{ stageChecks.length }}종</span>
            <span class="text-border-strong">·</span>
            <span class="whitespace-nowrap">진단 <b class="font-semibold text-foreground">{{ clockText(overview.computed_at) }}</b></span>
            <template v-if="selected === 3 && targetModel">
              <span class="text-border-strong">·</span>
              <span class="whitespace-nowrap">임베딩 모델 <b class="font-semibold text-foreground">{{ shortModelName(targetModel) }}</b></span>
            </template>
          </template>
        </CheckGroup>
        <section v-else-if="stage" class="card overflow-hidden" :aria-label="stage.name" :data-stage-card="selected">
          <div class="flex min-h-11 items-center gap-2.5 border-b px-[18px]">
            <StageNo :no="selected" size="xs" />
            <h2 class="text-body font-semibold">{{ stage.name }}</h2>
            <span class="text-meta text-muted-foreground">{{ stageUnit }} {{ fmt(stage.count) }}</span>
          </div>
          <div class="flex h-14 items-center justify-center gap-2 text-ui text-subtle-foreground">
            <Clock class="size-4" />{{ EMPTY_TEXT[selected] }}
          </div>
        </section>
      </div>

      <div class="pt-3">
        <div class="mb-3 flex items-center gap-2">
          <span class="caps">분포</span>
          <span class="h-px flex-1 bg-border" />
        </div>
        <div class="@container">
          <div class="grid gap-4 @min-[880px]:grid-cols-2">
            <BinCard v-if="overview.query_count" title="첫 정답 순위" :bins="overview.first_rank">
              <template #facts>
                <template v-if="overview.kpi">
                  기준 검색 <b class="font-semibold text-foreground">{{ shortModelName(analysis.state.value?.model ?? null) }}</b>
                  · 질의 <b class="font-semibold text-foreground">{{ fmt(firstRankTotal) }}</b>
                </template>
                <template v-else>뜻 분석 뒤</template>
                <span
                  v-if="analysis.state.value?.outdated"
                  class="ml-1 inline-flex h-5 items-center rounded-md px-1.5 text-meta font-semibold text-warning-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--warning)_45%,transparent)]"
                  data-first-rank-outdated
                >분석 이후 변경</span>
              </template>
            </BinCard>
            <BinCard v-if="overview.query_count" title="질의당 오답" :bins="overview.negatives_per_query">
              <template #facts>
                진단 기준 <b class="font-semibold text-foreground">{{ counts.target }}개</b> · 후보 최대 {{ counts.pool }}개
              </template>
            </BinCard>
            <BinCard v-if="overview.query_count" title="질의 유형" :bins="overview.query_types">
              <template #facts>질의 <b class="font-semibold text-foreground">{{ fmt(overview.query_count) }}</b></template>
            </BinCard>
            <BinCard title="문서 길이" :bins="overview.document_lengths">
              <template #facts>
                문서 <b class="font-semibold text-foreground">{{ fmt(overview.document_count) }}</b>
                · 최대 <b class="font-semibold text-foreground">{{ dataset.settings?.doc_max_tokens ?? 512 }}토큰</b>
              </template>
            </BinCard>
            <BinCard v-if="overview.query_count" title="판정 출처" :bins="overview.judgment_sources">
              <template #facts>
                정답 <b class="font-semibold text-foreground">{{ fmt(overview.positive_count) }}</b>
                · 오답 <b class="font-semibold text-foreground">{{ fmt(overview.negative_count) }}</b>
              </template>
            </BinCard>
            <BinCard
              v-if="overview.answer_shapes.length"
              title="정답 모양"
              :bins="overview.answer_shapes"
              data-card="answer-shapes"
              @pick="openAnswerShape"
            >
              <template #facts>질의 <b class="font-semibold text-foreground">{{ fmt(answerShapeTotal) }}</b></template>
            </BinCard>
          </div>
        </div>
      </div>
    </template>
    <Dialog v-model:open="remineOpen">
      <DialogContent class="w-[min(420px,calc(100vw-32px))] max-w-none gap-0 overflow-hidden bg-card p-0 shadow-(--shadow-pop) sm:max-w-none">
        <DialogHeader class="flex-row items-center gap-2 border-b px-5 py-3.5 pr-12 text-left">
          <RefreshCw class="size-4 text-muted-foreground" />
          <DialogTitle class="text-title font-semibold">오답 다시 찾기</DialogTitle>
          <DialogDescription class="sr-only">찾은 오답을 떼고 지금 설정으로 다시 찾는다</DialogDescription>
        </DialogHeader>
        <div class="space-y-4 px-5 py-4">
          <dl class="grid grid-cols-[84px_minmax(0,1fr)] gap-x-2.5 gap-y-1.5 text-ui">
            <dt class="text-muted-foreground">교체 대상</dt>
            <dd>자동으로 찾은 오답만 제거한 뒤 다시 찾습니다. 원본과 직접 판정한 오답은 유지합니다.</dd>
            <dt class="text-muted-foreground">찾기 설정</dt>
            <dd>
              {{ dataset.settings?.mine_rank_from ?? 10 }}~{{ dataset.settings?.mine_rank_to ?? 200 }}위 · 질문당 후보 최대 {{ counts.pool }}개
              <template v-if="counts.used !== undefined"> · 학습에는 {{ counts.used }}개 사용</template>
            </dd>
          </dl>
          <div class="flex justify-end gap-2 pt-1">
            <Button type="button" variant="outline" @click="remineOpen = false">취소</Button>
            <Button type="button" :disabled="mining" data-action="remine-go" @click="startMining(true)">
              <LoaderCircle v-if="mining" class="animate-spin" /><RefreshCw v-else />다시 찾기
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  </div>
</template>
