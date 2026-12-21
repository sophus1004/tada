<!-- 학습 전후의 차이와 대표 모델 선정 조건을 안내한다. -->
<script setup lang="ts">
import type { TrainedMetrics } from '@/modules/retrieval/types'
defineProps<{ comparison?: TrainedMetrics['comparison'] }>()
</script>

<template>
  <div class="mt-3 space-y-1 rounded-lg border p-3 text-ui leading-relaxed">
    <b :class="comparison?.verified ? 'text-primary' : 'text-warning-ink'">
      {{ comparison?.verified ? '대표 모델 후보 · 성능 개선 확인' : '대표 모델 채택 보류' }}
    </b>
    <p v-if="!comparison">이전 버전에는 비교 기록이 없습니다. 직접 선택해 시험할 수 있습니다.</p>
    <template v-else>
      <p>같은 질문 {{ comparison.paired }}개로 학습 전과 비교했습니다. 순위 점수가 오른 질문 {{ comparison.wins }}개 · 내려간 질문 {{ comparison.losses }}개</p>
      <p v-for="reason in comparison.reasons" :key="reason">{{ reason }}</p>
      <details class="text-meta text-muted-foreground">
        <summary class="cursor-pointer">대표 모델 선정 기준</summary>
        평가에만 쓰는 비합성 질문 30개 이상으로 비교합니다. 중복, 분할 누수, 입력 잘림이 없어야 합니다.
        질문별 nDCG@10 차이의 평균과 95% 근사 구간의 하한이 모두 0보다 크고 Recall@10이 유지되거나 올라야 합니다.
        <span v-if="comparison.lower != null">이번 하한 {{ comparison.lower.toFixed(4) }}</span>
      </details>
    </template>
  </div>
</template>
