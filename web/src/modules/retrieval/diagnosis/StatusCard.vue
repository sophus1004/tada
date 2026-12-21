<!-- 목적별 다음 작업과 검사 요약, 단계별 검사 바로가기, 뜻 분석·에이전트 연결 상태 -->
<script setup lang="ts">
import { ArrowRight, Bot, ListOrdered, Plug, SignalHigh, Sparkles, Target } from '@lucide/vue'
import { computed } from 'vue'
import { RouterLink } from 'vue-router'

import { openConnectionSettings } from '@/system/connections/connections'
import { GRADE_ORDER, GRADES, overallStatus, type Check } from '@/system/diagnosis/grades'
import { isHelperOpen, setHelperOpen } from '@/system/helper/helperSignals'
import { dateTimeText } from '@/system/format'
import { isConnected } from '@/system/readiness'
import { Button } from '@/system/ui/button'

import GoalGuide from '@/modules/retrieval/diagnosis/GoalGuide.vue'
import { relevantStage, type Goal } from '@/modules/retrieval/diagnosis/guidance'
import FlowLine from '@/modules/retrieval/diagnosis/FlowLine.vue'
import type { Analysis } from '@/modules/retrieval/map/analysis'
import AnalysisAction from '@/modules/retrieval/map/AnalysisAction.vue'
import type { OverviewRead } from '@/modules/retrieval/types'

const props = defineProps<{
  datasetId: number
  overview: OverviewRead
  checks: Check[]
  analysis: Analysis
  // 고른 단계
  selected: number
  goal: Goal
  recommendation: Goal
}>()

const emit = defineEmits<{
  select: [stage: number]
  choose: [goal: Goal]
}>()

const { state, progress, sending, actionError } = props.analysis

const relevant = computed(() =>
  props.checks.filter((_check, index) => relevantStage(props.goal, props.overview.checks[index].stage)),
)
const overall = computed(() => overallStatus(relevant.value))
const embeddingConnected = computed(() => isConnected('embedding'))
const llmConnected = computed(() => isConnected('llm'))

const generation = computed(() => props.overview.flow.moves.find((move) => move.key === 'generate' && move.state === 'todo'))
const kpi = computed(() => props.overview.kpi)

function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : value.toFixed(3)
}
</script>

<template>
  <section class="@container card overflow-hidden" aria-label="종합 상태">
    <GoalGuide
      :overview="overview"
      :checks="checks"
      :goal="goal"
      :recommendation="recommendation"
      @choose="emit('choose', $event)"
      @select="emit('select', $event)"
    />
    <div class="flex flex-wrap items-center gap-x-8 gap-y-4 px-6 py-5">
      <div class="min-w-0">
        <div class="caps">{{ goal === 'index' ? '문서 검사' : goal === 'evaluation' ? '문서·질문 검사' : '전체 검사' }}</div>
        <div class="mt-1 flex items-center gap-2.5" :class="GRADES[overall.grade].textClass">
          <component :is="GRADES[overall.grade].icon" class="size-7" :class="GRADES[overall.grade].iconClass" />
          <span class="text-kpi font-bold tracking-[-0.03em] whitespace-nowrap" data-overall>{{ !relevant.length ? '검사 대기' : overall.grade === 'good' ? '검사 통과' : '확인 필요' }}</span>
        </div>
      </div>

      <div class="flex divide-x" aria-label="등급별 검사 수">
        <div v-for="grade in GRADE_ORDER" :key="grade" class="px-5 first:pl-0">
          <div class="flex items-center gap-1.5 text-ui" :class="overall.counts[grade] ? 'text-foreground' : 'text-muted-foreground'">
            <component
              :is="GRADES[grade].icon"
              class="size-3.5"
              :class="overall.counts[grade] ? GRADES[grade].iconClass : 'text-subtle-foreground'"
            />
            {{ GRADES[grade].name }}
          </div>
          <div class="text-kpi font-semibold tracking-[-0.02em]" :class="overall.counts[grade] ? GRADES[grade].textClass : 'text-subtle-foreground'">
            {{ overall.counts[grade] }}
          </div>
        </div>
      </div>

      <div class="hidden w-px self-stretch bg-border @min-[56rem]:block" />
      <div v-if="goal !== 'index' && overview.query_count" class="grid grid-cols-[auto_auto_auto] gap-x-6" aria-label="기준 검색 점수" data-kpi>
        <div>
          <div class="flex items-center gap-1.5 text-ui text-muted-foreground">
            <Target class="size-3.5" />Recall@10
            <span v-if="kpi?.baseline_recall_at_10 !== null && kpi?.baseline_recall_at_10 !== undefined" class="text-meta">
              · 전 {{ percent(kpi.baseline_recall_at_10) }}
            </span>
          </div>
          <div class="text-kpi font-semibold tracking-[-0.02em]" :class="kpi ? '' : 'text-subtle-foreground'">
            {{ percent(kpi?.recall_at_10) }}
          </div>
        </div>
        <div>
          <div class="flex items-center gap-1.5 text-ui text-muted-foreground">
            <ListOrdered class="size-3.5" />MRR@10
            <span v-if="kpi?.baseline_mrr_at_10 !== null && kpi?.baseline_mrr_at_10 !== undefined" class="text-meta">
              · 전 {{ percent(kpi.baseline_mrr_at_10) }}
            </span>
          </div>
          <div class="text-kpi font-semibold tracking-[-0.02em]" :class="kpi ? '' : 'text-subtle-foreground'">
            {{ percent(kpi?.mrr_at_10) }}
          </div>
        </div>
        <!-- 판정 등급(1~3)을 이득으로 본 순위 점수 (BEIR의 주 지표) -->
        <div>
          <div class="flex items-center gap-1.5 text-ui text-muted-foreground">
            <SignalHigh class="size-3.5" />nDCG@10
            <span v-if="kpi?.baseline_ndcg_at_10 !== null && kpi?.baseline_ndcg_at_10 !== undefined" class="text-meta">
              · 전 {{ percent(kpi.baseline_ndcg_at_10) }}
            </span>
          </div>
          <div class="text-kpi font-semibold tracking-[-0.02em]" :class="kpi?.ndcg_at_10 != null ? '' : 'text-subtle-foreground'" data-ndcg>
            {{ percent(kpi?.ndcg_at_10) }}
          </div>
        </div>
      </div>

      <div class="hidden w-px self-stretch bg-border @min-[56rem]:block" />
      <dl class="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 text-ui">
        <dt class="text-muted-foreground">검사</dt>
        <dd class="font-semibold" data-check-count>{{ relevant.length }}종</dd>
        <dt class="text-muted-foreground">진단</dt>
        <dd class="font-semibold">{{ dateTimeText(overview.computed_at) }}</dd>
      </dl>
    </div>

    <FlowLine :flow="overview.flow" :goal="goal" :selected="selected" @select="emit('select', $event)" />

    <div
      class="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1.5 border-t bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] py-1.5 pr-3.5 pl-6 text-meta text-muted-foreground"
      data-analysis-line
    >
      <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
        <Sparkles class="size-3.5" /><b class="text-ui font-semibold text-foreground">뜻 분석</b>
        · 임베딩
        <span class="size-1.5 rounded-full" :class="embeddingConnected ? 'bg-success' : 'ring-[1.5px] ring-subtle-foreground ring-inset'" />
        {{ embeddingConnected ? '연결됨' : '미연결' }}
      </span>
      <span v-if="!embeddingConnected">임베딩을 연결하면 비슷한 문서와 오답을 찾을 수 있습니다.</span>
      <span v-else-if="state?.outdated" class="text-warning-ink">분석 이후 데이터가 바뀌어 점수가 달라질 수 있습니다.</span>
      <span class="ml-auto flex flex-wrap items-center gap-2">
        <AnalysisAction
          :state="state"
          :progress="progress"
          :sending="sending"
          :action-error="actionError"
          :connected="embeddingConnected"
          facts
          rebuild
          @start="analysis.start"
          @cancel="analysis.cancel"
        />
        <Button v-if="state?.done" variant="outline" size="sm" as-child>
          <RouterLink :to="{ name: 'retrieval-data', params: { datasetId }, query: { view: 'map' } }">
            의미 지도<ArrowRight />
          </RouterLink>
        </Button>
        <Button v-if="!embeddingConnected" type="button" variant="outline" size="sm" @click="openConnectionSettings">
          <Plug />연결 설정
        </Button>
      </span>
    </div>

    <div
      class="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1.5 border-t bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] py-1.5 pr-3.5 pl-6 text-meta text-muted-foreground"
      data-helper-line
    >
      <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
        <Bot class="size-3.5" /><b class="text-ui font-semibold text-foreground">에이전트</b>
        · LLM
        <span class="size-1.5 rounded-full" :class="llmConnected ? 'bg-success' : 'ring-[1.5px] ring-subtle-foreground ring-inset'" />
        {{ llmConnected ? '연결됨' : '미연결' }}
      </span>
      <span class="text-border-strong">·</span>
      <span v-if="goal === 'training' && llmConnected && generation" class="min-w-0">{{ generation.text }} 후 질문을 만듭니다.</span>
      <span v-else class="min-w-0">
        {{ llmConnected ? '먼저 할 일을 제안하고, 허락한 작업을 실행합니다.' : '연결 없이도 깨진 글자와 정답과 동일한 오답을 규칙으로 정리할 수 있습니다.' }}
      </span>
      <Button
        type="button"
        variant="outline"
        size="sm"
        class="ml-auto"
        :aria-pressed="isHelperOpen"
        data-action="open-helper"
        @click="setHelperOpen(true)"
      >
        <Bot />{{ llmConnected ? '에이전트 열기' : '규칙 정리 열기' }}
      </Button>
      <Button v-if="!llmConnected" type="button" variant="outline" size="sm" @click="openConnectionSettings">
        <Plug />연결 설정
      </Button>
    </div>
  </section>
</template>
