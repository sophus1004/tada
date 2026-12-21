<!-- 모든 검사 단계에 직접 접근할 수 있는 목록. 선택한 검사와 처리 완료를 별도로 표시한다. -->
<script setup lang="ts">
import { computed } from 'vue'

import { fmt } from '@/system/format'
import { relevantStage, type Goal } from '@/modules/retrieval/diagnosis/guidance'
import type { FlowRead } from '@/modules/retrieval/types'

const props = defineProps<{ flow: FlowRead; selected: number; goal: Goal }>()
defineEmits<{ select: [stage: number] }>()

const names: Record<number, string> = { 1: '문서', 2: '질문과 정답', 3: '비슷한 오답' }
const stages = computed(() => props.flow.stages.map((stage) => ({
  ...stage,
  label: names[stage.no] ?? stage.name,
  optional: !relevantStage(props.goal, stage.no),
  note: stage.open_count
    ? `확인할 검사 ${stage.open_count}개`
    : stage.state === 'wait' ? '데이터 대기' : stage.state === 'done' ? '검사 통과' : '검사 보기',
})))
</script>

<template>
  <div class="grid gap-2 border-t px-5 py-3 @min-[42rem]:grid-cols-3" data-flow-line role="group" aria-label="항목별 검사">
    <button
      v-for="stage in stages"
      :key="stage.no"
      type="button"
      class="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-lg border px-3 py-2 text-left text-ui"
      :class="stage.no === selected ? 'border-primary bg-accent text-accent-foreground' : 'hover:bg-muted'"
      :aria-pressed="stage.no === selected"
      :data-stage="stage.no"
      @click="$emit('select', stage.no)"
    >
      <span class="font-semibold">{{ stage.no }}. {{ stage.label }} {{ fmt(stage.count) }}개</span>
      <span v-if="stage.optional" class="ml-auto text-meta text-muted-foreground">
        선택 검사<template v-if="stage.open_count"> · {{ stage.open_count }}개 확인</template>
      </span>
      <span v-else class="ml-auto text-meta" :class="stage.open_count ? 'text-warning-ink' : 'text-muted-foreground'">{{ stage.note }}</span>
    </button>
  </div>
</template>
