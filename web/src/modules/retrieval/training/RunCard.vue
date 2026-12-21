<!--
  검색 학습 상태 카드 (학습 모드 · 진행 탭 맨 위, 진단의 종합 상태와 같은 틀):
    왼쪽      학습: 도는 중이면 걸린 분 · 끝났으면 끝남 · 멈춤 · 실패
    수        이 실행의 nDCG@10 · 베이스(같은 데이터 · 학습 없이) · 전체 최고
    오른쪽    장치 · 평가 질의 · 시작 시각, [멈추기] 또는 [새 학습]
    아래 줄   계획 → 메모리 확인 → 베이스 재기(처음 한 번) → 학습 #n → 결과 정리 (지금 칸 강조)
-->
<script setup lang="ts">
import ModelDecision from '@/modules/retrieval/training/ModelDecision.vue'
import {
  ArrowRight,
  Boxes,
  CircleCheck,
  CircleDashed,
  LoaderCircle,
  OctagonAlert,
  Pause,
  Plus,
  Target,
  TriangleAlert,
} from '@lucide/vue'
import { computed } from 'vue'

import { dateTimeText, fmt } from '@/system/format'
import { Button } from '@/system/ui/button'

import { trainingClock } from '@/modules/retrieval/training/useTraining'
import { deltaText, scoreText } from '@/modules/retrieval/training/words'
import type { TrainedModelRead, TrainingStateRead } from '@/modules/retrieval/types'

const props = defineProps<{
  state: TrainingStateRead
  model: TrainedModelRead | null
  // 지금 시각(밀리초). 부모가 1초마다 바꿔 걸린 분을 다시 그린다.
  now: number
  busy: boolean
}>()

const emit = defineEmits<{
  stop: []
  restart: []
}>()

const run = computed(() => props.state.run)
const running = computed(() => run.value?.status === 'running')
const best = computed(() => props.state.models.find((model) => model.number === props.state.best) ?? null)
const validation = computed(() => Number(props.model?.settings.dev_queries ?? 0))
// 기본 계획은 매번 새로 계산된다. 사용한 분할과 베이스는 해당 버전의 기록에서만 읽는다.
const baseScore = computed(() => {
  const current = props.model
  if (!current) return null
  return (
    current.metrics.base?.ndcg_at_10 ??
    props.state.bases.find((item) => item.data_key === current.data_key && item.base_model === current.base_model)
      ?.metrics.ndcg_at_10 ??
    null
  )
})
const gain = computed(() => deltaText(props.model?.score, baseScore.value))

const status = computed(() => {
  if (running.value)
    return {
      word: run.value?.stop_requested ? '중단 중' : '진행 중',
      icon: LoaderCircle,
      tone: 'text-primary',
      spin: true,
    }
  const value = run.value?.status ?? props.model?.status
  if (value === 'failed') return { word: '실패', icon: OctagonAlert, tone: 'text-danger-ink', spin: false }
  if (value === 'stopped') return { word: '멈춤', icon: TriangleAlert, tone: 'text-warning-ink', spin: false }
  if (value === 'done') return { word: '완료', icon: CircleCheck, tone: 'text-success-ink', spin: false }
  return { word: '아직 없음', icon: CircleDashed, tone: 'text-muted-foreground', spin: false }
})

// 도는 단계(실행의 단계 열쇠: probe · base · train-n · report)
const nowKey = computed(() => {
  const current = (run.value?.steps ?? []).find((step) => step.status === 'running')
  if (!running.value) return null
  if (!current) return run.value?.steps[0]?.status === 'todo' ? 'plan' : null
  const key = String(current.key)
  return key.startsWith('train-') ? 'train' : key
})
const trainSteps = computed(() => {
  const progress = props.state.progress
  if (nowKey.value !== 'train' || !progress?.total || progress.done === null) return ''
  return ` · ${fmt(progress.done)} / ${fmt(progress.total)}스텝`
})
// 단계 칸: 베이스 재기는 이번 실행에 그 단계가 있을 때만
const stages = computed(() => {
  const keys = (run.value?.steps ?? []).map((step) => String(step.key))
  return [
    { key: 'plan', name: '계획 확인' },
    { key: 'probe', name: '메모리 확인' },
    ...(keys.includes('base') ? [{ key: 'base', name: '베이스 재기' }] : []),
    { key: 'train', name: '학습' + trainSteps.value },
    { key: 'report', name: '결과 정리' },
  ]
})
</script>

<template>
  <section class="@container card overflow-hidden" aria-label="학습 상태" data-training-status>
    <div class="flex flex-wrap items-center gap-x-8 gap-y-4 px-6 py-5">
      <div class="min-w-0">
        <div class="caps">
          최근 학습<template v-if="model"> #{{ model.number }}</template>
        </div>
        <div class="mt-1 flex items-center gap-2.5" :class="status.tone">
          <component :is="status.icon" class="size-7" :class="status.spin ? 'animate-spin' : ''" :stroke-width="2" />
          <span class="text-kpi font-bold tracking-[-0.03em] whitespace-nowrap" data-training-word>{{
            status.word
          }}</span>
        </div>
        <div v-if="running" class="text-meta text-muted-foreground">경과 {{ trainingClock(state, now) }}</div>
        <div v-else-if="run?.error" class="mt-0.5 max-w-[22rem] text-meta text-muted-foreground">{{ run.error }}</div>
      </div>
      <div class="hidden w-px self-stretch bg-border @min-[56rem]:block" />
      <div class="flex flex-wrap gap-x-6 gap-y-3" data-kpi>
        <div>
          <div class="flex items-center gap-1.5 text-ui text-muted-foreground">
            <Target class="size-3.5" />이번 nDCG@10
          </div>
          <div class="text-kpi font-semibold tracking-[-0.02em]">{{ scoreText(model?.score) }}</div>
          <div v-if="gain" class="text-meta text-muted-foreground">
            학습 전 대비 {{ gain === '=' ? '변화 없음' : gain }}
          </div>
        </div>
        <div>
          <div class="flex items-center gap-1.5 text-ui text-muted-foreground">학습 전 점수</div>
          <div class="text-kpi font-semibold tracking-[-0.02em] text-muted-foreground">{{ scoreText(baseScore) }}</div>
        </div>
        <div>
          <div class="flex items-center gap-1.5 text-ui text-muted-foreground">
            <Boxes class="size-3.5" />검증된 대표 모델
          </div>
          <div class="text-kpi font-semibold tracking-[-0.02em]">{{ scoreText(best?.score) }}</div>
          <div v-if="best" class="text-meta text-muted-foreground">
            #{{ best.number }}<template v-if="model && model.data_key !== best.data_key"> · 데이터 다름</template>
          </div>
        </div>
      </div>
      <div class="hidden w-px self-stretch bg-border @min-[56rem]:block" />
      <dl class="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 text-ui">
        <dt class="text-muted-foreground">장치</dt>
        <dd class="font-semibold">
          {{ model?.device ?? (state.progress?.params.device as string | undefined) ?? '—' }}
        </dd>
        <dt class="text-muted-foreground">질문 수</dt>
        <dd v-if="model" class="font-semibold" data-training-counts>
          학습 {{ fmt(model.train_count - validation) }} · 검증 {{ fmt(validation) }} · 평가 {{ fmt(model.eval_count) }}
        </dd>
        <dd v-else class="text-muted-foreground">{{ running ? '준비 중' : '—' }}</dd>
        <dt class="text-muted-foreground">시작</dt>
        <dd class="font-semibold">{{ dateTimeText(run?.created_at) || '—' }}</dd>
      </dl>
      <div class="ml-auto flex flex-wrap gap-2 @max-[51.25rem]:ml-0 @max-[51.25rem]:w-full">
        <Button
          v-if="running"
          variant="ghost"
          size="lg"
          :disabled="busy || run?.stop_requested"
          data-action="training-stop"
          @click="emit('stop')"
        >
          <Pause />{{ run?.stop_requested ? '멈추는 중' : '멈추기' }}
        </Button>
        <Button v-else size="lg" data-action="training-new" @click="emit('restart')"><Plus />새 학습</Button>
      </div>
    </div>

    <div v-if="!running && model?.status === 'done'" class="px-4 pb-3">
      <ModelDecision :comparison="model.metrics.comparison" />
    </div>
    <div v-if="running" class="border-t" data-flow-line>
      <div class="flex flex-wrap items-center gap-y-2 px-[18px] py-3">
        <template v-for="(stage, index) in stages" :key="stage.key">
          <span
            class="inline-flex h-[34px] items-center gap-[7px] rounded-full border pr-[13px] pl-1.5 text-ui whitespace-nowrap"
            :class="
              nowKey === stage.key
                ? 'border-[color-mix(in_oklab,var(--primary)_55%,var(--border))] bg-accent text-foreground shadow-[0_0_0_2px_color-mix(in_oklab,var(--primary)_30%,transparent)]'
                : 'border-border bg-card text-muted-foreground'
            "
            :data-loop-stage="stage.key"
          >
            <span
              class="inline-grid size-[22px] place-items-center rounded-full text-[11.5px] font-bold"
              :class="nowKey === stage.key ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground'"
              >{{ index + 1 }}</span
            >
            <b class="font-[650]">{{ stage.name }}</b>
          </span>
          <span
            v-if="index < stages.length - 1"
            class="flex min-w-8 flex-1 items-center gap-2 px-2 text-meta text-muted-foreground"
          >
            <span class="h-px min-w-3 flex-1 bg-border-strong" /><ArrowRight class="size-3.5" /><span
              class="h-px min-w-3 flex-1 bg-border-strong"
            />
          </span>
        </template>
      </div>
    </div>
  </section>
</template>
