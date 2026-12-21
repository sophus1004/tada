<!-- 사용자가 선택한 목적에 맞춰 현재 데이터와 학습 계획에서 바로 할 수 있는 한 가지 작업을 안내한다. -->
<script setup lang="ts">
import { ArrowRight } from '@lucide/vue'
import { computed, inject, shallowRef, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'

import { useDatasetJobs } from '@/system/datasetJobs'
import type { Check } from '@/system/diagnosis/grades'
import { fmt } from '@/system/format'
import { helperStarted, setHelperOpen } from '@/system/helper/helperSignals'
import { isConnected } from '@/system/readiness'
import type { HelperRunRead } from '@/system/types'
import { Button } from '@/system/ui/button'

import { getHelper } from '@/modules/retrieval/api'
import { RETRIEVAL_GUIDE } from '@/modules/retrieval/datasetRefresh'
import { checkWords } from '@/modules/retrieval/diagnosis/checks'
import { GOALS, nextStep, type Goal } from '@/modules/retrieval/diagnosis/guidance'
import type { OverviewRead } from '@/modules/retrieval/types'

const props = defineProps<{
  overview: OverviewRead
  checks: Check[]
  goal: Goal
  recommendation: Goal
}>()
const emit = defineEmits<{ choose: [goal: Goal]; select: [stage: number] }>()
const router = useRouter()
const guide = inject(RETRIEVAL_GUIDE)!
const plan = computed(() => guide.training.value?.plan)
const llm = computed(() => isConnected('llm'))
const embedding = computed(() => isConnected('embedding'))
const datasetId = computed(() => props.overview.dataset_id)
const { activeOf } = useDatasetJobs(datasetId)
const helper = shallowRef<HelperRunRead | null>(null)

// 허락 대기 중에는 실행 중인 작업이 없다. 에이전트가 닫혀 있어도 최근 실행을 확인한다.
watch(
  [() => props.overview, helperStarted, () => activeOf('retrieval', 'helper')?.id],
  async ([overview], _, onCleanup) => {
    const controller = new AbortController()
    onCleanup(() => controller.abort())
    if (helper.value?.dataset_id !== overview.dataset_id) helper.value = null
    try {
      const { run } = await getHelper(overview.dataset_id, controller.signal)
      if (!controller.signal.aborted) helper.value = run
    } catch {
      if (!controller.signal.aborted) helper.value = null
    }
  },
  { immediate: true },
)

const helperActive = computed(() => helper.value?.status === 'asking' || helper.value?.status === 'running')
const trainingProgress = computed(() => {
  const state = guide.training.value
  if (state?.run?.status !== 'running') return null
  if (!state.run.steps.some((s) => s.status === 'running' && s.key.startsWith('train-'))) return null
  const progress = state.progress
  return progress?.total && progress.done !== null ? `${fmt(progress.done)} / ${fmt(progress.total)}스텝` : null
})
const next = computed(() =>
  nextStep({
    goal: props.goal,
    documents: props.overview.document_count,
    queries: props.overview.query_count,
    leaks: props.overview.split.leak_groups,
    checks: props.overview.checks,
    training: guide.training.value,
    helper: helper.value,
    llm: llm.value,
    embedding: embedding.value,
  }),
)
const stepLabel = computed(() => {
  const issue = next.value.issue
  if (!issue) return next.value.button
  const count = issue.view_count ? ` ${fmt(issue.view_count)}건` : ''
  return `${checkWords(issue.key).name}${count} 확인`
})
const showAddQueries = computed(() => {
  if (props.goal === 'index' || helperActive.value || next.value.action === 'add') return false
  return plan.value?.synthetic_eval || next.value.action === 'helper' ||
    (props.goal === 'training' && next.value.action === 'split' && !props.overview.split.leak_groups)
})

function go(name: string) {
  void router.push({ name, params: { datasetId: props.overview.dataset_id } })
}

function proceed() {
  const step = next.value
  switch (step.action) {
    case 'review': {
      const target = props.checks.find((check) => check.key === step.issue?.key)?.view
      if (target) void router.push(target.to)
      else emit('select', step.issue?.stage ?? 1)
      return
    }
    case 'helper':
      return setHelperOpen(true)
    case 'add':
      return go('retrieval-add')
    case 'split':
      return go('retrieval-splits')
    case 'train':
      return go('retrieval-training')
    case 'evaluate':
      return go('retrieval-models-eval')
    case 'models':
      return go('retrieval-models')
    case 'preview':
      return go('retrieval-models-preview')
    case 'beir':
      return guide.openExport(step.action)
    case 'mine':
      return emit('select', 3)
  }
}
</script>

<template>
  <div class="space-y-3 border-b px-6 py-4" data-goal-guide>
    <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="작업 목적">
      <span class="mr-2 text-ui font-semibold">작업 목적</span>
      <button
        v-for="(label, key) in GOALS"
        :key="key"
        type="button"
        class="rounded-lg border px-3 py-1.5 text-ui font-semibold transition-colors"
        :class="
          goal === key ? 'border-primary bg-accent text-accent-foreground' : 'text-muted-foreground hover:bg-muted'
        "
        :aria-pressed="goal === key"
        :data-goal="key"
        @click="emit('choose', key)"
      >
        {{ label }}<span v-if="recommendation === key" class="ml-1 text-meta text-primary">추천</span>
      </button>
    </div>
    <div class="flex flex-wrap items-center gap-3">
      <div class="min-w-0 flex-[1_1_21rem] space-y-1" aria-live="polite">
        <p class="text-body font-semibold" data-next-title>{{ next.title }}</p>
        <p class="text-ui text-muted-foreground">
          문서 {{ fmt(overview.document_count) }}개
          <template v-if="trainingProgress"> · 학습 {{ trainingProgress }}</template>
          <template v-else-if="goal === 'index' && overview.document_count">
            · 질문 파일이나 학습 없이 원문을 확인하고 색인용 ZIP을 받을 수 있습니다.
          </template>
          <template v-else-if="overview.query_count">
            · 질문 {{ fmt(overview.query_count) }}개
            <template v-if="plan">
              · 학습 {{ fmt(plan.train_queries) }}개 · 검증 {{ fmt(plan.dev_queries) }}개 · 평가
              {{ fmt(plan.eval_queries) }}개</template
            >
            <template v-if="!embedding && plan?.short_negatives && goal === 'training'">
              · 오답이 부족하면 학습 시 무작위 문서로 채웁니다.</template
            >
          </template>
          <template v-else-if="overview.document_count"> · 질문 0개 · 질문 파일은 AI 연결 없이 추가할 수 있습니다.</template>
        </p>
        <p
          v-if="helper && (helper.changed || helper.held || helper.status !== 'done')"
          class="text-ui text-muted-foreground"
          data-helper-summary
        >
          {{ helperActive ? '에이전트' : '최근 에이전트 실행' }}
          <template v-if="helper.status === 'stopped'"> 중단</template>
          <template v-else-if="helper.status === 'failed'"> 실패</template>
          · 변경 {{ fmt(helper.changed) }}건 · 보류 {{ fmt(helper.held) }}건
          <button v-if="!helperActive" type="button" class="ml-1 text-primary hover:underline" @click="setHelperOpen(true)">
            내역 확인
          </button>
        </p>
        <p v-if="goal === 'training' && guide.training.value?.data_changed" class="text-ui text-warning-ink">
          가장 좋은 모델을 학습한 뒤 데이터가 바뀌었습니다. 이전 점수는 당시 데이터 기준입니다.
        </p>
        <p v-if="goal !== 'index' && plan?.synthetic_eval" class="text-ui text-warning-ink">
          평가 질문 중 {{ fmt(plan.synthetic_eval) }}개는 AI가 만들었습니다. 실제 사용자 질문으로도 확인하세요.
        </p>
      </div>
      <Button type="button" data-view="primary" :data-next="next.action" @click="proceed">
        {{ stepLabel }}<ArrowRight />
      </Button>
    </div>
    <div v-if="overview.document_count" class="flex flex-wrap gap-2">
      <Button variant="outline" size="sm" as-child>
        <RouterLink :to="{ name: 'retrieval-knowledge', params: { datasetId } }">핵심 사실과 충돌 확인</RouterLink>
      </Button>
      <Button v-if="goal === 'index'" variant="outline" size="sm" as-child>
        <RouterLink :to="{ name: 'retrieval-corpus', params: { datasetId } }">원문 보기</RouterLink>
      </Button>
      <Button v-if="next.action !== 'preview'" variant="outline" size="sm" @click="go('retrieval-models-preview')">
        {{ embedding ? '원문 검색 시험' : '본문 찾기' }}
      </Button>
      <Button v-if="showAddQueries" variant="outline" size="sm" @click="go('retrieval-add')">
        {{ plan?.synthetic_eval ? '실제 질문 가져오기' : '질문 가져오기' }}
      </Button>
      <Button v-if="goal === 'index'" variant="outline" size="sm" @click="guide.openExport('corpus')">
        색인용 문서 받기
      </Button>
      <Button
        v-if="goal === 'evaluation' && overview.query_count && next.action !== 'beir'"
        variant="outline"
        size="sm"
        @click="guide.openExport('beir')"
      >
        평가 파일 받기
      </Button>
      <Button v-if="next.action === 'mine'" variant="outline" size="sm" @click="go('retrieval-training')">
        학습 계획 열기
      </Button>
    </div>
  </div>
</template>
