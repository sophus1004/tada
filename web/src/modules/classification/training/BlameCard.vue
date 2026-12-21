<!--
  고른 버전이 틀린 것 세 칸 (학습 모드 · 진행 탭): 누가 고칠지로 나눈다.
    데이터 탓  라벨이 틀린 듯(모델 ≥ 0.9 · 판정 모델 같음) → 데이터 에이전트가 라벨을 고친다
    모델 탓    라벨은 맞음 · 모델이 틀림 → 다음 학습이 어려운 예로 배운다
    애매       모델 · 판정 모델이 엇갈림 → 사람 확인
  칸마다 수 · 확신이 큰 보기 한 문장(지금 라벨 → 모델) · 그 칸만 보기(버전 페이지, 가장 좋은 버전이면 데이터 탭의 거르기).
  아래 줄: 모자란 라벨(교차 검증 예측 재현율 낮음 · 문장 적음).
-->
<script setup lang="ts">
import { ArrowRight, Brain, CircleHelp, CornerDownRight, Database, GraduationCap, Split, Tag } from '@lucide/vue'
import { computed } from 'vue'
import { RouterLink } from 'vue-router'

import { fmt } from '@/system/format'

import { BUCKETS } from '@/modules/classification/training/words'
import type { ModelBucket, TrainedModelDetailRead } from '@/modules/classification/types'

const props = defineProps<{
  datasetId: number
  model: TrainedModelDetailRead
  // 가장 좋은 버전인지(데이터 탭의 '모델' 거르기가 이 버전의 칸을 쓴다)
  isBest: boolean
}>()

const ICONS: Record<ModelBucket, typeof Tag> = { data: Tag, model: Brain, unsure: CircleHelp }
const WHO_ICONS = { 데이터: Database, 학습: GraduationCap, 사람: CircleHelp }

const counts = computed(() => props.model.metrics.counts ?? { data: 0, model: 0, unsure: 0 })
const total = computed(() => counts.value.data + counts.value.model + counts.value.unsure)

function routeOf(bucket: ModelBucket) {
  if (props.isBest) {
    return { name: 'classification-data', params: { datasetId: props.datasetId }, query: { model: bucket } }
  }
  return {
    name: 'classification-model',
    params: { datasetId: props.datasetId, number: props.model.number },
    query: { set: 'cv', result: 'wrong', bucket },
  }
}
</script>

<template>
  <section class="card overflow-hidden" aria-label="틀린 것" data-blame-card>
    <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-2 pr-3.5 pl-[18px]">
      <h2 class="inline-flex items-center gap-2 text-body font-semibold"><Split class="size-4 text-muted-foreground" />#{{ model.number }}가 틀린 것</h2>
      <span class="text-meta text-muted-foreground">평가셋 밖 {{ fmt(total) }} · 교차 검증 · 누가 고칠지로 나눔</span>
    </div>
    <div class="grid @container" style="grid-template-columns: repeat(3, minmax(0, 1fr))">
      <RouterLink
        v-for="(bucket, index) in BUCKETS"
        :key="bucket.key"
        :to="routeOf(bucket.key)"
        class="grid content-start gap-2 p-4 hover:bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))]"
        :class="index > 0 ? 'border-l' : ''"
        :data-bucket="bucket.key"
      >
        <span class="flex items-center gap-1.5 text-ui font-semibold"><component :is="ICONS[bucket.key]" class="size-4 text-muted-foreground" />{{ bucket.name }}</span>
        <span class="text-meta text-muted-foreground">{{ bucket.meaning }}</span>
        <span class="flex items-baseline gap-1">
          <span class="text-kpi font-[650] tracking-[-0.02em]" :class="counts[bucket.key] ? 'text-warning-ink' : 'text-subtle-foreground'">{{ fmt(counts[bucket.key]) }}</span>
          <span class="text-body text-muted-foreground">문장</span>
        </span>
        <span class="flex items-center gap-1.5 text-meta text-muted-foreground">
          <CornerDownRight class="size-3.5" />
          <span class="inline-flex h-[18px] items-center gap-[3px] rounded-[5px] bg-accent px-1.5 text-[11px] font-semibold whitespace-nowrap text-accent-foreground">
            <component :is="WHO_ICONS[bucket.who]" class="size-[11px]" />{{ bucket.who === '사람' ? '사람 확인' : `${bucket.who} 에이전트` }}
          </span>
        </span>
        <span v-if="model.samples[bucket.key]?.[0]" class="rounded-md bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] px-2.5 py-2 text-ui">
          <span class="line-clamp-2">{{ model.samples[bucket.key][0].text }}</span>
          <span class="mt-1 flex flex-wrap items-center gap-1.5 text-meta text-muted-foreground">
            지금 {{ model.samples[bucket.key][0].label }}<ArrowRight class="size-3" />모델 {{ model.samples[bucket.key][0].predicted }}
            {{ model.samples[bucket.key][0].predicted_prob.toFixed(2) }}
          </span>
        </span>
        <span v-if="counts[bucket.key]" class="flex items-center gap-1 text-meta font-semibold text-accent-foreground">
          {{ fmt(counts[bucket.key]) }}문장 보기<ArrowRight class="size-3" />
        </span>
      </RouterLink>
    </div>
    <div v-if="model.metrics.lack?.length" class="flex flex-wrap items-center gap-x-2 gap-y-1 border-t px-4 py-2 text-ui" data-lack>
      <span class="font-semibold">모자람</span>
      <span v-for="row in model.metrics.lack" :key="row.label" class="text-muted-foreground">
        {{ row.label }} <b class="font-semibold text-foreground">재현 {{ (row.recall * 100).toFixed(0) }}%</b> · 문장 {{ fmt(row.count) }}
      </span>
      <span class="text-meta text-muted-foreground">· 새 문장은 데이터 에이전트의 '라벨 균형'</span>
    </div>
  </section>
</template>
