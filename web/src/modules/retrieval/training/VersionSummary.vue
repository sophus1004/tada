<!--
  고른 검색 버전 한 장 (학습 모드 · 진행 탭의 오른쪽): 베이스 모델 #버전 · 지표 셋(베이스 대비) · 정답 순위 칸 · [버전 페이지].
  자세한 것(묶음별 · 평가 결과 · 학습 · 파일)은 모델 모드의 버전 페이지에서 본다.
-->
<script setup lang="ts">
import ModelDecision from '@/modules/retrieval/training/ModelDecision.vue'
import { ArrowRight } from '@lucide/vue'
import { computed } from 'vue'
import { RouterLink } from 'vue-router'

import { fileSize, fmt } from '@/system/format'
import { shortBase } from '@/system/models/board'
import { Button } from '@/system/ui/button'

import { clock, deltaText, RANK_BUCKETS, scoreText } from '@/modules/retrieval/training/words'
import type { TrainedModelRead } from '@/modules/retrieval/types'

const props = defineProps<{
  datasetId: number
  model: TrainedModelRead
}>()

const metrics = computed(() => props.model.metrics)
function hits(ranks: typeof metrics.value.rank_buckets): number | null {
  return ranks ? (ranks['1'] ?? 0) + (ranks['2-3'] ?? 0) + (ranks['4-10'] ?? 0) : null
}
const found = computed(() => hits(metrics.value.rank_buckets))
const comparison = computed(() => {
  const before = hits(metrics.value.base?.rank_buckets)
  if (before === null || found.value === null) return ''
  const difference = found.value - before
  if (!difference) return '학습 전과 같은 수입니다.'
  return `학습 전보다 ${fmt(Math.abs(difference))}개 ${difference > 0 ? '더' : '덜'} 찾았습니다.`
})
const items = computed(() => [
  { name: 'nDCG@10', value: metrics.value.ndcg_at_10, base: metrics.value.base?.ndcg_at_10 },
  { name: 'Recall@10', value: metrics.value.recall_at_10, base: metrics.value.base?.recall_at_10 },
  { name: 'MRR@10', value: metrics.value.mrr_at_10, base: metrics.value.base?.mrr_at_10 },
])
</script>

<template>
  <section class="card p-5" aria-label="고른 버전" data-version-summary>
    <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
      <b class="text-title font-semibold">{{ shortBase(model.base_model) }} #{{ model.number }}</b>
      <span class="text-meta tabular-nums text-muted-foreground">
        {{ clock(model.metrics.seconds) }} · {{ model.device
        }}<template v-if="model.metrics.peak_bytes"> · {{ fileSize(model.metrics.peak_bytes) }}</template>
      </span>
      <Button variant="outline" size="sm" class="ml-auto" as-child>
        <RouterLink
          :to="{ name: 'retrieval-model', params: { datasetId, number: model.number } }"
          data-action="open-version"
          >버전 페이지<ArrowRight
        /></RouterLink>
      </Button>
    </div>
    <ModelDecision v-if="model.status === 'done'" :comparison="metrics.comparison" />
    <div v-if="model.status === 'done' && found !== null" class="mt-4 rounded-lg bg-muted p-3 text-ui">
      평가 질문 {{ fmt(model.eval_count) }}개 중 <b>{{ fmt(found) }}개</b>에서 정답을 상위 10개 안에 찾았습니다.
      {{ comparison }}
      <RouterLink
        v-if="found < model.eval_count"
        class="font-semibold text-accent-foreground hover:underline"
        :to="{ name: 'retrieval-model', params: { datasetId, number: model.number }, query: { result: 'miss' } }"
      >
        놓친 {{ fmt(model.eval_count - found) }}개 검토
      </RouterLink>
    </div>
    <div v-if="model.status === 'done'" class="mt-4 grid grid-cols-3 gap-3">
      <span v-for="item in items" :key="item.name" class="grid gap-0.5">
        <span class="text-meta text-muted-foreground">{{ item.name }}</span>
        <b class="text-[26px] leading-tight font-semibold tabular-nums">{{ scoreText(item.value) }}</b>
        <span v-if="item.base !== undefined" class="text-meta tabular-nums text-muted-foreground"
          >베이스 {{ scoreText(item.base) }} · {{ deltaText(item.value, item.base) }}</span
        >
      </span>
    </div>
    <p v-else class="mt-4 text-ui text-muted-foreground">
      {{ model.error ?? (model.status === 'running' ? '학습 중' : '끝나지 않음') }}
    </p>
    <div
      v-if="metrics.rank_buckets"
      class="mt-3 flex flex-wrap gap-x-3 gap-y-1 text-meta tabular-nums text-muted-foreground"
      data-rank-buckets
    >
      <span>평가 질의 {{ fmt(model.eval_count) }}</span>
      <span
        v-for="bucket in RANK_BUCKETS"
        :key="bucket.key"
        :class="bucket.miss && (metrics.rank_buckets[bucket.key] ?? 0) > 0 ? 'font-semibold text-danger-ink' : ''"
      >
        {{ bucket.name }} {{ fmt(metrics.rank_buckets[bucket.key] ?? 0) }}
      </span>
    </div>
  </section>
</template>
