<!-- 문서가 실제로 전송되기 전 사용자가 범위와 사용량을 확인하는 단계 -->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Sparkles } from '@lucide/vue'
import { openConnectionSettings } from '@/system/connections/connections'
import { fmt } from '@/system/format'
import { errorMessage } from '@/system/http'
import { Button } from '@/system/ui/button'
import { knowledgeApi, type Plan, type Scope } from './api'

const props = defineProps<{ datasetId: number; documentId?: number; pageIds?: number[]; busy: boolean }>()
defineEmits<{ start: [plan: Plan] }>()
const mode = ref(props.documentId || props.pageIds ? 'selected' : 'sample')
const start = ref(1)
const count = ref(5)
const calls = ref(30)
const error = ref('')
const retry = ref(0)
const plan = ref<Plan>()
const scope = computed<Scope>(() => ({
  limit: mode.value === 'all' ? null : mode.value === 'range' ? count.value : 5,
  offset: mode.value === 'range' ? start.value - 1 : 0,
  document_id: mode.value === 'selected' ? props.documentId ?? null : null,
  document_ids: mode.value === 'selected' ? props.pageIds : undefined,
  max_calls: calls.value,
}))
watch([scope, retry], ([options], _, onCleanup) => {
  const controller = new AbortController()
  plan.value = undefined
  error.value = ''
  const timer = setTimeout(async () => {
    try {
      const next = await knowledgeApi(props.datasetId).plan(options, controller.signal)
      if (!controller.signal.aborted) plan.value = next
    } catch (e) {
      if (!controller.signal.aborted) error.value = errorMessage(e)
    }
  }, 200)
  onCleanup(() => { clearTimeout(timer); controller.abort() })
}, { immediate: true })
</script>
<template>
  <section class="card space-y-4 p-5">
    <div>
      <h3 class="text-title font-semibold">어떤 문서를 정리할까요?</h3>
      <p class="mt-1 text-muted-foreground">먼저 문서 몇 개로 같은 내용과 다른 조건을 비교해 보세요. 실행할 때마다 검토본을 따로 남깁니다.</p>
    </div>
    <div class="flex flex-wrap gap-2">
      <Button v-for="(name, key) in { ...(documentId || pageIds ? { selected: pageIds ? '목록에서 고른 페이지' : '선택한 문서' } : {}), sample: '처음 5개', range: '범위 지정', all: '전체 문서' }"
        :key="key" variant="outline" :aria-pressed="mode === key" :class="mode === key && 'border-primary bg-accent text-primary'"
        @click="mode = key">{{ name }}</Button>
    </div>
    <div v-if="mode === 'range'" class="flex flex-wrap items-center gap-3">
      <label>문서 번호순으로 <input v-model.number="start" class="w-20 rounded-md border px-2 py-1" type="number" min="1" /> 번째부터</label>
      <label><input v-model.number="count" class="w-20 rounded-md border px-2 py-1" type="number" min="1" max="10000" /> 개</label>
    </div>
    <div v-if="plan" class="space-y-2 rounded-lg bg-muted/60 p-4" aria-live="polite">
      <p class="font-semibold">전체 {{ fmt(plan.total) }}개 중 {{ fmt(plan.documents) }}개 · 본문 {{ fmt(plan.characters) }}자 · AI 요청 약 {{ fmt(plan.estimated_calls) }}회</p>
      <p v-if="plan.skipped" class="text-warning-ink">원문 위치를 확인할 수 없는 구간 {{ fmt(plan.skipped) }}개는 건너뜁니다.</p>
      <p v-if="!plan.units" class="text-warning-ink">이 범위에 확인 가능한 본문이 없습니다. 범위를 바꾸거나 문서를 추가하세요.</p>
      <template v-if="plan.model">
        <p class="break-all">{{ plan.model }} · {{ plan.provider }} · {{ plan.host }}</p>
        <p class="text-muted-foreground">제목, 본문과 속성을 위 모델에 보냅니다. {{ plan.provider === 'chatgpt' ? 'ChatGPT 구독 사용량이 차감됩니다.' : '외부 유료 모델은 API 비용이 발생할 수 있습니다.' }}</p>
        <details v-if="plan.sample?.length">
          <summary class="cursor-pointer font-medium text-primary">보낼 내용 미리보기</summary>
          <p v-if="plan.scope.document_ids" class="mt-1 break-words">문서 번호 · {{ plan.scope.document_ids.join(', ') }}</p>
          <div v-for="(sample,i) in plan.sample" :key="i" class="mt-2 break-words">
            <b>{{ sample.title || '제목 없음' }}</b> · {{ sample.quote }}
            <p v-for="(value,field) in sample.attributes" :key="field" class="text-meta">{{ field }} · {{ value }}</p>
          </div>
        </details>
      </template>
      <p v-else>설정에서 언어 모델(LLM)을 연결한 뒤 다시 확인하세요.</p>
    </div>
    <p v-else-if="error" role="alert" class="text-danger-ink">{{ error }}</p>
    <p v-else role="status">문서 범위를 확인하고 있습니다.</p>
    <div class="flex flex-wrap items-center gap-2">
      <label>AI 요청 상한 <input v-model.number="calls" class="w-20 rounded-md border px-2 py-1" type="number" min="1" max="1000" /> 회</label>
      <Button variant="quiet" size="sm" @click="openConnectionSettings">모델 설정</Button>
      <Button variant="quiet" size="sm" @click="retry++">다시 확인</Button>
      <Button class="ml-auto" :disabled="busy || !plan?.units || !plan?.model || plan.estimated_calls > calls" @click="plan && $emit('start',plan)">
        <Sparkles />AI로 초안 만들기
      </Button>
    </div>
    <p v-if="plan && plan.estimated_calls > calls" class="text-warning-ink">예상 요청이 상한을 넘습니다. 범위를 줄이거나 상한을 올려 주세요.</p>
    <p class="text-meta text-muted-foreground">추출한 사실 수와 재시도에 따라 요청 수가 달라집니다. 상한에 도달하면 미완성 초안은 저장하지 않습니다. 큰 자료는 나누어 비교하므로 관계를 놓칠 수 있습니다.</p>
  </section>
</template>
