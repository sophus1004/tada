<!--
  채점기 검증 탭 (#/evaluation/<id>/validation): 채점기를 믿어도 되는지 한 장에 모은다(이 모듈에만 있는 탭).
    네 수       사람과 일치(기준 ≥ 85%) · 순서 바꾸면 뒤집힘(≤ 5%) · 보정 오차(ECE) · 사람끼리 일치(채점기가 넘기 어려운 상한)
    질문마다    질문 · 판정 · 견줌 · 사람 일치 · 뒤집힘 · 자주 틀린 도구 (단계 판정은 사람 정답에서 끌어낸 단계 답과 견준다)
    혼동 표     과제 성공: 채점기 × 사람 (같음 · 채점기가 놓침 · 채점기가 과함)
    넘기기      확신 낮은 것부터 사람에게 넘긴 몫 → 남은 판정의 오류(곡선) · 지금 넘길 범위로 넘기는 몫 · 남은 오류
                · 넘길 범위 고르기(데이터셋 설정에 바로 저장, 진단의 '정답 없는 어려운 판정'도 이 범위를 쓴다)
    보정        확률 칸마다 판정 수 · 평균 확률 · 실제 성공 몫
  채점기는 분석의 판정 모델(두 순서로 물음), 없으면 가져온 점수. 둘 다 없으면 빈 칸과 [분석 만들기].
  숫자는 GET …/validation 한 번. 분석이 끝나거나 작업 · 에이전트가 데이터를 바꾸면 다시 읽는다.
-->
<script setup lang="ts">
import { ArrowRight, Gauge, LoaderCircle, Plug, Scale, Table2, TriangleAlert } from '@lucide/vue'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'

import { openConnectionSettings } from '@/system/connections/connections'
import { GRADES, type Grade } from '@/system/diagnosis/grades'
import { helperChanged, notifyHelperChanged } from '@/system/helper/helperSignals'
import { fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { isConnected } from '@/system/readiness'
import { Button } from '@/system/ui/button'
import { Segmented, type SegmentedOption } from '@/system/ui/segmented'
import { Skeleton } from '@/system/ui/skeleton'

import { useAnalysis } from '@/modules/evaluation/analysis'
import { getValidation, updateSettings } from '@/modules/evaluation/api'
import { QUESTION_NAMES, percent } from '@/modules/evaluation/checks'
import { useDatasetRefresh } from '@/modules/evaluation/datasetRefresh'
import AnalysisAction from '@/modules/evaluation/diagnosis/AnalysisAction.vue'
import { jobFinished } from '@/modules/evaluation/jobEvents'
import type { DatasetRead, ValidationRead } from '@/modules/evaluation/types'

const props = defineProps<{
  dataset: DatasetRead
}>()

// 등급 경계 (백엔드 rules.CHECKS의 지표와 같다)
const AGREEMENT_GOOD = 0.85
const AGREEMENT_WARN = 0.7
const FLIP_GOOD = 0.05
const FLIP_WARN = 0.1
const RATER_GOOD = 0.8
const RATER_WARN = 0.6

// 고를 넘길 범위 (에이전트 실행 설정과 같다)
const BANDS: [number, number][] = [
  [0.35, 0.65],
  [0.25, 0.75],
  [0.15, 0.85],
]

// 곡선 그림의 크기(viewBox) · 안쪽 여백
const CHART_WIDTH = 520
const CHART_HEIGHT = 180
const CHART_PAD = 28

const route = useRoute()
const refreshDataset = useDatasetRefresh()
const datasetId = computed(() => Number(route.params.datasetId))
const analysis = useAnalysis(datasetId)
const validation = ref<ValidationRead | null>(null)
const loadError = ref<string | null>(null)
const savingBand = ref(false)
const bandError = ref<string | null>(null)
let controller: AbortController | null = null

const canAnalyze = computed(() => isConnected('embedding') || isConnected('decision_model') || props.dataset.reference_count > 0)

/** 아래로 떨어지면 나쁜 지표의 등급. */
function floorGrade(value: number | null, good: number, warn: number): Grade | null {
  if (value === null) return null
  return value >= good ? 'good' : value >= warn ? 'warn' : 'bad'
}

/** 올라가면 나쁜 지표의 등급. */
function ceilingGrade(value: number | null, good: number, warn: number): Grade | null {
  if (value === null) return null
  return value <= good ? 'good' : value <= warn ? 'warn' : 'bad'
}

interface Kpi {
  key: string
  name: string
  value: string
  grade: Grade | null
  note: string
}

const kpis = computed<Kpi[]>(() => {
  const found = validation.value
  if (!found) return []
  return [
    {
      key: 'agreement',
      name: '사람과 일치',
      value: found.agreement === null ? '—' : percent(found.agreement, 0),
      grade: floorGrade(found.agreement, AGREEMENT_GOOD, AGREEMENT_WARN),
      note: `기준 ≥ ${percent(AGREEMENT_GOOD, 0)} · ${fmt(found.compared)}건`,
    },
    {
      key: 'flip',
      name: '순서 바꾸면 뒤집힘',
      value: found.flip_rate === null ? '—' : percent(found.flip_rate, 0),
      grade: ceilingGrade(found.flip_rate, FLIP_GOOD, FLIP_WARN),
      note: found.judge === 'decision_model' ? `기준 ≤ ${percent(FLIP_GOOD, 0)}` : '판정 모델만 잼',
    },
    {
      key: 'ece',
      name: '보정 오차',
      value: found.calibration_error === null ? '—' : found.calibration_error.toFixed(2),
      grade: null,
      note: 'ECE · 확률 10칸',
    },
    {
      key: 'rater',
      name: '사람끼리 일치',
      value: found.rater_agreement === null ? '—' : percent(found.rater_agreement, 0),
      grade: floorGrade(found.rater_agreement, RATER_GOOD, RATER_WARN),
      note: found.rater_agreement === null ? '겹쳐 본 실행 10건 넘을 때' : '채점기 상한',
    },
  ]
})

// 곡선의 점 (x 넘긴 몫 0~1 · y 남은 오류 0~가장 큰 오류)
const chart = computed(() => {
  const points = validation.value?.curve ?? []
  if (!points.length) return null
  const top = Math.max(0.05, ...points.map((point) => point.error))
  const x = (share: number) => CHART_PAD + share * (CHART_WIDTH - CHART_PAD * 2)
  const y = (error: number) => CHART_HEIGHT - CHART_PAD - (error / top) * (CHART_HEIGHT - CHART_PAD * 2)
  const line = points.map((point) => `${x(point.handoff).toFixed(1)},${y(point.error).toFixed(1)}`).join(' ')
  const band = validation.value?.band ?? null
  return {
    line,
    top,
    marker: band ? { x: x(band.handoff), y: y(band.error) } : null,
    x0: x(0),
    x1: x(1),
    y0: y(0),
    yTop: y(top),
  }
})

const bandOptions = computed<SegmentedOption<string>[]>(() =>
  BANDS.map(([low, high]) => ({ value: `${low}-${high}`, label: `${low.toFixed(2)} ~ ${high.toFixed(2)}` })),
)
const band = computed({
  get: () => `${props.dataset.settings.handoff_low}-${props.dataset.settings.handoff_high}`,
  set: (value: string) => void saveBand(value),
})

// 혼동 표 줄
const confusion = computed(() => {
  const found = validation.value?.confusion
  if (!found) return []
  return [
    { judge: '성공', cells: [{ count: found.judge_success_human_success, note: '같음', bad: false }, { count: found.judge_success_human_fail, note: '채점기가 과함', bad: true }] },
    { judge: '실패', cells: [{ count: found.judge_fail_human_success, note: '채점기가 놓침', bad: true }, { count: found.judge_fail_human_fail, note: '같음', bad: false }] },
  ]
})

watch(datasetId, load, { immediate: true })
watch(
  () => analysis.state.value?.done?.id,
  (next, previous) => {
    if (previous !== undefined && next !== previous) void refresh()
  },
)
watch([() => jobFinished(datasetId.value), helperChanged, () => props.dataset.updated_at], () => void refresh())
onBeforeUnmount(() => controller?.abort())

async function load(): Promise<void> {
  controller?.abort()
  const current = new AbortController()
  controller = current
  validation.value = null
  loadError.value = null
  try {
    validation.value = await getValidation(datasetId.value, current.signal)
  } catch (error) {
    if (isAbortError(error)) return
    loadError.value = errorMessage(error)
  }
}

async function refresh(): Promise<void> {
  try {
    validation.value = await getValidation(datasetId.value)
  } catch {
    // 못 읽으면 앞의 값을 그대로 둔다.
  }
}

async function saveBand(value: string): Promise<void> {
  const [low, high] = value.split('-').map(Number)
  savingBand.value = true
  bandError.value = null
  try {
    await updateSettings(datasetId.value, { handoff_low: low, handoff_high: high })
    await refreshDataset()
    notifyHelperChanged()
    await refresh()
  } catch (error) {
    bandError.value = errorMessage(error)
  } finally {
    savingBand.value = false
  }
}

function tone(grade: Grade | null): string {
  return grade ? GRADES[grade].textClass : 'text-foreground'
}
</script>

<template>
  <div class="max-w-[1320px] space-y-3 px-6 py-6 xl:px-8" data-validation>
    <section v-if="loadError" class="card flex h-28 items-center justify-center gap-3 text-ui" aria-label="검증 오류">
      <TriangleAlert class="size-4 text-danger" />
      <span class="font-semibold text-danger-ink">오류</span>
      <span class="text-muted-foreground">{{ loadError }}</span>
      <Button variant="outline" size="sm" @click="load">다시 불러오기</Button>
    </section>

    <section v-else-if="!validation" class="card space-y-3 p-5" aria-busy="true">
      <Skeleton class="h-6 w-56" />
      <Skeleton class="h-16 w-full" />
    </section>

    <section v-else-if="!validation.judge" class="card flex flex-col items-center gap-3 px-6 py-12 text-center" data-validation-empty>
      <span class="grid size-11 place-items-center rounded-xl bg-muted"><Scale class="size-5 text-muted-foreground" /></span>
      <div class="text-title font-semibold">채점기 없음</div>
      <div class="text-ui text-muted-foreground">판정 모델(분석) · 가져온 점수 칸</div>
      <div class="flex flex-wrap items-center justify-center gap-2">
        <AnalysisAction
          :state="analysis.state.value"
          :progress="analysis.progress.value"
          :sending="analysis.sending.value"
          :action-error="analysis.actionError.value"
          :connected="canAnalyze"
          @start="analysis.start"
          @cancel="analysis.cancel"
        />
        <Button v-if="!isConnected('decision_model')" type="button" variant="outline" size="sm" @click="openConnectionSettings"><Plug />연결 설정</Button>
      </div>
    </section>

    <template v-else>
      <section class="card overflow-hidden" aria-label="네 수">
        <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1.5 border-b py-1.5 pr-3.5 pl-[18px]">
          <h2 class="inline-flex items-center gap-2 text-body font-semibold"><Gauge class="size-4 text-muted-foreground" />채점기</h2>
          <span class="text-meta text-muted-foreground">
            <b class="font-semibold text-foreground" data-validation-judge>{{ validation.judge_name }}</b>
            · {{ validation.judge === 'decision_model' ? '두 순서로 물음' : '가져온 점수 ≥ 0.5 성공' }}
            · 사람 정답과 견줌 <b class="font-semibold text-foreground">{{ fmt(validation.compared) }}</b>
          </span>
          <span class="ml-auto">
            <AnalysisAction
              :state="analysis.state.value"
              :progress="analysis.progress.value"
              :sending="analysis.sending.value"
              :action-error="analysis.actionError.value"
              :connected="canAnalyze"
              rebuild
              @start="analysis.start"
              @cancel="analysis.cancel"
            />
          </span>
        </div>
        <div class="grid divide-y @container sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
          <div v-for="kpi in kpis" :key="kpi.key" class="px-5 py-4" :data-kpi="kpi.key">
            <div class="text-ui text-muted-foreground">{{ kpi.name }}</div>
            <div class="text-kpi font-semibold tracking-[-0.02em] tabular-nums" :class="tone(kpi.grade)">{{ kpi.value }}</div>
            <div class="text-meta text-muted-foreground">{{ kpi.note }}</div>
          </div>
        </div>
      </section>

      <div class="grid items-start gap-3 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <section class="card overflow-hidden" aria-label="질문마다" data-validation-questions>
          <div class="flex min-h-11 items-center gap-2.5 border-b px-[18px]">
            <h2 class="text-body font-semibold">질문마다</h2>
            <span class="text-meta text-muted-foreground">판정 {{ fmt(validation.questions.reduce((sum, item) => sum + item.judged, 0)) }}</span>
          </div>
          <table class="w-full table-fixed text-ui">
            <colgroup>
              <col />
              <col class="w-[72px]" />
              <col class="w-[72px]" />
              <col class="w-[80px]" />
              <col class="w-[72px]" />
              <col class="w-[128px]" />
            </colgroup>
            <thead>
              <tr class="text-meta text-muted-foreground">
                <th class="h-8 px-[18px] text-left font-semibold">질문</th>
                <th class="px-2 text-right font-semibold">판정</th>
                <th class="px-2 text-right font-semibold">견줌</th>
                <th class="px-2 text-right font-semibold">사람 일치</th>
                <th class="px-2 text-right font-semibold">뒤집힘</th>
                <th class="px-[18px] text-left font-semibold">자주 틀린 도구</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in validation.questions" :key="item.question" class="border-t" :data-question="item.question">
                <td class="h-10 px-[18px] font-medium">{{ QUESTION_NAMES[item.question] }}</td>
                <td class="px-2 text-right tabular-nums">{{ fmt(item.judged) }}</td>
                <td class="px-2 text-right tabular-nums">{{ fmt(item.compared) }}</td>
                <td class="px-2 text-right font-semibold tabular-nums" :class="tone(floorGrade(item.agreement, AGREEMENT_GOOD, AGREEMENT_WARN))">
                  {{ item.agreement === null ? '—' : percent(item.agreement, 0) }}
                </td>
                <td class="px-2 text-right tabular-nums" :class="tone(ceilingGrade(item.flip_rate, FLIP_GOOD, FLIP_WARN))">
                  {{ item.flip_rate === null ? '—' : percent(item.flip_rate, 0) }}
                </td>
                <td class="truncate px-[18px] font-mono text-meta text-muted-foreground">
                  {{ item.top_tool ? `${item.top_tool} ${fmt(item.top_tool_count)}` : '—' }}
                </td>
              </tr>
              <tr v-if="!validation.questions.length" class="border-t">
                <td colspan="6" class="h-12 text-center text-subtle-foreground">—</td>
              </tr>
            </tbody>
          </table>
        </section>

        <section class="card overflow-hidden" aria-label="혼동 표" data-validation-confusion>
          <div class="flex min-h-11 items-center gap-2.5 border-b px-[18px]">
            <h2 class="text-body font-semibold">과제 성공</h2>
            <span class="text-meta text-muted-foreground">채점기 × 사람</span>
          </div>
          <table class="w-full table-fixed text-ui">
            <thead>
              <tr class="text-meta text-muted-foreground">
                <th class="h-8 w-[30%] px-[18px] text-left font-semibold" />
                <th class="px-2 text-left font-semibold">사람 · 성공</th>
                <th class="px-2 text-left font-semibold">사람 · 실패</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in confusion" :key="row.judge" class="border-t">
                <td class="h-14 px-[18px] text-muted-foreground">채점기 · {{ row.judge }}</td>
                <td v-for="(cell, index) in row.cells" :key="index" class="px-2">
                  <b class="text-title font-semibold tabular-nums" :class="cell.bad && cell.count ? 'text-warning-ink' : ''">{{ fmt(cell.count) }}</b>
                  <span class="ml-1.5 text-meta text-muted-foreground">{{ cell.note }}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </section>
      </div>

      <section class="card overflow-hidden" aria-label="사람에게 넘기기" data-validation-curve>
        <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1.5 border-b py-1.5 pr-3.5 pl-[18px]">
          <h2 class="text-body font-semibold">사람에게 넘기기</h2>
          <span class="text-meta text-muted-foreground">확신 낮은 것부터</span>
          <span class="ml-auto inline-flex items-center gap-2">
            <span class="text-meta text-muted-foreground">넘길 범위</span>
            <Segmented v-model="band" :options="bandOptions" label="넘길 범위" :disabled="savingBand" data-field="validation-band" />
            <LoaderCircle v-if="savingBand" class="size-3.5 animate-spin text-muted-foreground" />
          </span>
        </div>
        <div class="grid gap-4 p-[18px] lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
          <svg v-if="chart" :viewBox="`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`" class="h-auto w-full" role="img" aria-label="넘긴 몫에 따른 남은 오류">
            <line :x1="chart.x0" :y1="chart.y0" :x2="chart.x1" :y2="chart.y0" stroke="var(--border-strong)" />
            <line :x1="chart.x0" :y1="chart.yTop" :x2="chart.x0" :y2="chart.y0" stroke="var(--border-strong)" />
            <text :x="chart.x0" :y="CHART_HEIGHT - 8" font-size="11" fill="var(--muted-foreground)">0%</text>
            <text :x="chart.x1 - 30" :y="CHART_HEIGHT - 8" font-size="11" fill="var(--muted-foreground)">100%</text>
            <text :x="4" :y="chart.yTop + 4" font-size="11" fill="var(--muted-foreground)">{{ percent(chart.top, 0) }}</text>
            <polyline :points="chart.line" fill="none" stroke="var(--primary)" stroke-width="2" stroke-linejoin="round" />
            <template v-if="chart.marker">
              <line :x1="chart.marker.x" :y1="chart.yTop" :x2="chart.marker.x" :y2="chart.y0" stroke="var(--primary)" stroke-dasharray="3 3" />
              <circle :cx="chart.marker.x" :cy="chart.marker.y" r="4" fill="var(--primary)" />
            </template>
          </svg>
          <div v-else class="flex h-32 items-center justify-center text-ui text-subtle-foreground">확률 있는 판정 없음</div>
          <dl v-if="validation.band" class="grid grid-cols-[96px_minmax(0,1fr)] content-start gap-x-3 gap-y-2 text-ui" data-validation-band>
            <dt class="text-muted-foreground">넘길 범위</dt>
            <dd class="font-semibold tabular-nums">{{ validation.band.low.toFixed(2) }} ~ {{ validation.band.high.toFixed(2) }}</dd>
            <dt class="text-muted-foreground">넘기는 몫</dt>
            <dd class="font-semibold tabular-nums">{{ percent(validation.band.handoff, 0) }} · {{ fmt(validation.band.count) }}건</dd>
            <dt class="text-muted-foreground">남은 오류</dt>
            <dd class="font-semibold tabular-nums">{{ percent(validation.band.error) }}</dd>
            <dt class="text-muted-foreground">정답 없는 판정</dt>
            <dd>
              <Button variant="outline" size="xs" as-child>
                <RouterLink :to="{ name: 'evaluation-review', params: { datasetId }, query: { check: 'unlabeled_hard' } }">검토<ArrowRight /></RouterLink>
              </Button>
            </dd>
          </dl>
          <span v-if="bandError" class="text-ui text-danger-ink">{{ bandError }}</span>
        </div>
      </section>

      <section class="card overflow-hidden" aria-label="보정" data-validation-calibration>
        <div class="flex min-h-11 items-center gap-2.5 border-b px-[18px]">
          <h2 class="inline-flex items-center gap-2 text-body font-semibold"><Table2 class="size-4 text-muted-foreground" />보정</h2>
          <span class="text-meta text-muted-foreground">채점기 '성공' 확률 · 실제 성공 몫</span>
        </div>
        <table class="w-full table-fixed text-ui">
          <thead>
            <tr class="text-meta text-muted-foreground">
              <th class="h-8 px-[18px] text-left font-semibold">확률</th>
              <th class="px-2 text-right font-semibold">판정</th>
              <th class="px-2 text-right font-semibold">평균 확률</th>
              <th class="px-[18px] text-right font-semibold">실제 성공</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="bin in validation.calibration" :key="bin.low" class="border-t">
              <td class="h-9 px-[18px] tabular-nums">{{ bin.low.toFixed(1) }} ~ {{ bin.high.toFixed(1) }}</td>
              <td class="px-2 text-right tabular-nums">{{ fmt(bin.count) }}</td>
              <td class="px-2 text-right tabular-nums">{{ percent(bin.predicted, 0) }}</td>
              <td class="px-[18px] text-right font-semibold tabular-nums">{{ percent(bin.actual, 0) }}</td>
            </tr>
            <tr v-if="!validation.calibration.length" class="border-t">
              <td colspan="4" class="h-12 text-center text-subtle-foreground">—</td>
            </tr>
          </tbody>
        </table>
      </section>
    </template>
  </div>
</template>
