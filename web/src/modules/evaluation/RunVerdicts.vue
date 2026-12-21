<!--
  실행 하나의 판정 요약 (검토 오른쪽 · 데이터 탭 패널): 이름: 값 줄들.
    사람 정답   성공 · 실패(틀린 단계 · 실패 유형) · 평가자. 없으면 '판정 전'(평가자들이 갈렸으면 '갈림')
    평가자      가져온 평가자 · 화면의 '검토'마다 가장 최근 판정
    채점기      분석의 판정 모델 또는 가져온 점수: 과제 성공 · 확률 · 처음 '아니오'인 단계 · 순서 뒤집힘
    LLM         에이전트가 두 순서로 본 판정 (두 번이 같으면 합의, 다르면 갈림)
-->
<script setup lang="ts">
import { computed } from 'vue'

import { CHOICE_WORDS, JUDGE_WORDS, QUESTION_NAMES, stepLabel } from '@/modules/evaluation/checks'
import type { GoldRead, RunRead, SuggestRead } from '@/modules/evaluation/types'

const props = defineProps<{
  run: RunRead
}>()

function goldText(gold: GoldRead): string {
  if (gold.outcome === 'success') return '성공'
  const failure = gold.failure ? QUESTION_NAMES[gold.failure] : ''
  return ['실패', stepLabel(gold.step), failure].filter(Boolean).join(' · ')
}

// 채점기는 단계 판정 가운데 처음 '아니오'인 단계를, LLM은 스스로 고른 틀린 단계를 준다.
function suggestText(suggest: SuggestRead): string {
  const parts = [suggest.outcome ? CHOICE_WORDS[suggest.outcome] : '—']
  if (suggest.probability !== null) parts.push(suggest.probability.toFixed(2))
  if (suggest.step !== null) {
    parts.push(suggest.judge === 'llm' ? stepLabel(suggest.step) : `처음 아니오 ${stepLabel(suggest.step)}`)
  }
  if (suggest.failure) parts.push(QUESTION_NAMES[suggest.failure])
  return parts.join(' · ')
}

// 사람 정답이 없을 때의 까닭: 평가자들이 갈렸는지
const goldMissing = computed(() => {
  const outcomes = new Set(props.run.raters.map((rater) => rater.outcome))
  return outcomes.size > 1 ? '갈림 · 판정 전' : '판정 전'
})
const judgeName = computed(() => (props.run.suggest?.judge ? JUDGE_WORDS[props.run.suggest.judge] ?? props.run.suggest.judge : '채점기'))
</script>

<template>
  <dl class="grid grid-cols-[72px_minmax(0,1fr)] gap-x-2.5 gap-y-1.5 text-ui" data-run-verdicts>
    <dt class="text-muted-foreground">사람 정답</dt>
    <dd v-if="run.gold" class="font-semibold" :class="run.gold.outcome === 'fail' ? 'text-danger-ink' : 'text-success-ink'" data-gold>
      {{ goldText(run.gold) }}
      <span class="font-normal text-muted-foreground"> · {{ run.gold.rater ?? '규칙' }}</span>
    </dd>
    <dd v-else class="font-semibold text-warning-ink" data-gold>{{ goldMissing }}</dd>

    <template v-if="run.raters.length > 1 || (run.raters.length === 1 && !run.gold)">
      <dt class="text-muted-foreground">평가자</dt>
      <dd class="grid gap-0.5">
        <span v-for="rater in run.raters" :key="`${rater.rater}-${rater.at}`" class="truncate">
          <b class="font-semibold">{{ rater.rater ?? '—' }}</b> · {{ goldText(rater) }}
        </span>
      </dd>
    </template>

    <dt class="text-muted-foreground">{{ judgeName }}</dt>
    <dd v-if="run.suggest" class="truncate" data-suggest>
      {{ suggestText(run.suggest) }}
      <span v-if="run.suggest.flipped" class="font-semibold text-warning-ink"> · 순서 뒤집힘</span>
    </dd>
    <dd v-else class="text-subtle-foreground">—</dd>

    <template v-if="run.llm">
      <dt class="text-muted-foreground">LLM</dt>
      <dd class="truncate" data-llm>
        {{ suggestText(run.llm) }}
        <span class="font-semibold" :class="run.llm.flipped ? 'text-warning-ink' : 'text-success-ink'"> · {{ run.llm.flipped ? '갈림' : '두 순서 같음' }}</span>
      </dd>
    </template>
  </dl>
</template>
