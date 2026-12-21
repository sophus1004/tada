<!-- 같은 검색 시점에서 원문 검색, 사실 결합, 질문 분해의 차이를 따로 비교한다. -->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { BookOpen, Pencil } from '@lucide/vue'
import { Button } from '@/system/ui/button'
import { fmt } from '@/system/format'
import OriginalReader from '@/modules/retrieval/data/OriginalReader.vue'
import { excerpt } from '@/modules/retrieval/data/passage'
import { groupedEvidence, matchText } from '@/modules/retrieval/preview'
import type { SearchPassage, SearchPreviewHitRead, SearchPreviewRead } from '@/modules/retrieval/types'
import SearchComparison from './SearchComparison.vue'

const props = defineProps<{ result: SearchPreviewRead; previous?: SearchPreviewRead; datasetId: number }>()
defineEmits<{ edit: [parts: string[]] }>()
const view = ref<'before_rerank'|'baseline'|'hits'|'unsplit'|'split_originals'>('hits')
const reader = ref(false)
const selected = ref<{ id:number; version:number; text:string; start?:number }>()
const combined = computed(() => props.result.index?.available || props.result.organized)
const divided = computed(() => props.result.parts.length > 0)
const reordered = computed(() => props.result.rerank?.status === 'applied')
const showParts = computed(() => divided.value && (view.value === 'hits' || view.value === 'before_rerank' || view.value === 'split_originals'))
const choices = computed(() => {
  const options = [{ key:'hits' as const,label: reordered.value ? '재순위화 후' : combined.value ? (divided.value ? '결합 + 분해' : props.result.index?.available ? '원문 + 핵심 사실' : '정리된 결과') : '나눈 질문 포함' }]
  return [
    ...(combined.value || divided.value ? [{ key:'baseline' as const, label: combined.value ? '원문만' : '원래 질문' }] : []),
    ...(combined.value && divided.value ? [{key:'unsplit' as const,label:'원문 + 핵심 사실'},{key:'split_originals' as const,label:'원문 + 분해'}] : []),
    ...(reordered.value ? [{key:'before_rerank' as const,label:'재순위화 전'}] : []),
    ...options,
  ]
})
const rows = computed(() => (props.result[view.value] ?? []).map(hit => ({
  hit, quote: excerpt(hit.text, matchText(props.result,hit)), groups: groupedEvidence(hit),
})))
function read(hit:SearchPreviewHitRead) {
  selected.value = { id:hit.document_id,version:hit.row_version,text:matchText(props.result,hit) }
  reader.value = true
}
function cite(p:SearchPassage) {
  selected.value = { id:p.root_id, version:p.root_version, text:p.quote, start:p.start }
  reader.value = true
}
watch(() => props.result, () => {view.value='hits'; reader.value=false})
</script>
<template>
  <section class="card overflow-hidden" aria-label="검색 결과" data-search-results>
    <div class="space-y-3 border-b bg-muted/30 px-4 py-4 sm:px-5">
      <div class="flex flex-wrap items-center gap-2">
        <h2 class="font-semibold" role="status">검색 결과 {{ rows.length }}개</h2>
        <span class="text-ui text-muted-foreground">문서 {{ fmt(result.documents) }}개에서 {{ Math.round(result.ms) }}ms</span>
        <span v-if="result.positives" class="text-ui font-semibold text-primary">기존 정답 문서 {{ rows.filter(r => (r.hit.judgment ?? 0)>0).length }} / {{ result.positives }}개</span>
        <span v-else class="text-ui text-muted-foreground">후보의 근거를 확인하세요.</span>
      </div>
      <p v-for="note in result.warnings" :key="note" class="text-ui text-warning-ink" role="status">{{ note }}</p>
      <p v-if="reordered && result.rerank" class="text-ui text-muted-foreground">
        원문 {{ result.rerank.candidates }}개를 다시 비교했습니다 · {{ result.rerank.model }} · {{ Math.round(result.rerank.ms) }}ms
      </p>
      <p v-else-if="result.rerank?.status === 'skipped'" class="text-ui text-muted-foreground">비교할 원문이 2개 미만이어서 순위를 유지했습니다.</p>
      <div v-if="combined || divided || reordered" class="flex flex-wrap gap-1.5" role="group" aria-label="검색 결과 비교">
        <Button v-for="option in choices" :key="option.key" size="sm" :variant="view === option.key ? 'default' : 'outline'"
          :aria-pressed="view === option.key" @click="view = option.key">{{ option.label }}</Button>
      </div>
      <div v-if="result.split.method === 'agent' && result.split.status === 'original'" class="text-ui">
        AI가 여러 질문으로 나누지 않아 원래 질문 그대로 검색했습니다.
      </div>
      <div v-if="divided" class="space-y-1.5 text-ui">
        <div class="flex flex-wrap items-center gap-2">
          <b>{{ result.split.method === 'agent' ? 'AI가 나눈 질문' : '직접 나눈 질문' }}</b>
          <span class="text-muted-foreground">{{ reordered && view==='hits' ? '각 질문에 맞는 원문을 먼저 고른 뒤 전체 질문에 맞는 근거를 채웠습니다.' : showParts ? '첫 후보를 모은 뒤 원래 질문의 순위로 채웠습니다.' : '이 비교에서는 원래 질문만 사용합니다.' }}</span>
          <Button v-if="result.split.method === 'agent'" variant="outline" size="xs" @click="$emit('edit',result.parts)"><Pencil />나눈 질문 수정</Button>
        </div>
        <p v-for="(part,i) in result.parts" :key="i" class="break-words">
          <b class="mr-2 text-primary">{{ i+1 }}</b>{{ part }}
          <span v-if="result.split.restored?.includes(i + 1)" class="ml-2 rounded bg-accent px-2 py-1 text-meta text-accent-foreground">원래 질문의 조건 보완</span>
          <span v-if="showParts" class="ml-2 text-muted-foreground">
            {{ result.split.failed_parts.includes(i+1) ? '검색 실패' : rows.find(r => r.hit.parts.includes(i+1)) ? '→ 결과 ' + rows.find(r => r.hit.parts.includes(i+1))?.hit.rank : '일치하는 본문 없음' }}
          </span>
        </p>
      </div>
    </div>
    <p v-if="!rows.length" class="p-6 text-body">일치하는 문구가 없습니다. 단어를 줄이거나 띄어쓰기를 바꿔 보세요.</p>
    <ol v-else class="divide-y">
      <li v-for="{hit,quote,groups} in rows" :key="hit.document_id" class="flex items-start gap-3 p-4 sm:p-5" :data-hit="hit.rank">
        <span class="grid size-7 shrink-0 place-items-center rounded-lg bg-accent text-ui font-bold text-accent-foreground">{{ hit.rank }}</span>
        <div class="min-w-0 flex-1 space-y-2 [overflow-wrap:anywhere]">
          <div class="flex flex-wrap items-center gap-2">
            <h3 class="font-semibold">{{ hit.title || '원문 #' + hit.origin }}</h3>
            <span v-if="hit.previous_rank != null" class="rounded bg-accent px-2 py-1 text-meta font-semibold text-accent-foreground">
              {{ hit.previous_rank === hit.rank ? '순위 유지' : hit.previous_rank + '위 → ' + hit.rank + '위' }}
            </span>
            <span v-if="hit.section" class="text-ui text-muted-foreground">{{ hit.section }}</span>
            <span v-if="showParts" class="text-ui font-medium text-primary">{{ hit.parts.length ? '질문 ' + hit.parts.join(' · ') : reordered && view === 'hits' ? '추가 근거' : '원래 질문' }}</span>
            <span v-if="hit.paired_with" class="text-ui font-semibold text-warning-ink">문서 #{{ hit.paired_with }}와 충돌</span>
            <span v-if="hit.period" class="rounded bg-muted px-2 py-1 text-meta">{{ hit.period }}</span>
            <Button size="sm" variant="outline" class="ml-auto" @click="groups.length ? cite(groups[0].proof) : read(hit)"><BookOpen />원문에서 보기</Button>
          </div>
          <p v-if="!groups.length || !groups.some(g => g.proof.quote === hit.text)" class="text-body leading-relaxed">
            {{ quote.before }}<mark v-if="quote.match" class="rounded bg-accent text-accent-foreground">{{ quote.match }}</mark>{{ quote.after }}
          </p>
          <div v-for="({proof,parts},i) in groups" :key="i" class="space-y-1 border-l-2 border-primary/40 pl-3">
            <button type="button" class="text-left text-meta font-semibold text-primary hover:underline" @click="cite(proof)">
              원문 근거 {{ i+1 }}{{ parts.size ? ' · 질문 ' + [...parts].join(' · ') : '' }} ↗
            </button>
            <blockquote class="whitespace-pre-wrap text-body leading-relaxed">{{ proof.quote }}</blockquote>
            <details v-if="proof.alternatives.length" class="text-ui">
              <summary class="cursor-pointer text-muted-foreground">같은 사실의 다른 출처 {{ proof.alternatives.length }}개</summary>
              <button v-for="(other,j) in proof.alternatives" :key="j" class="mt-2 block text-left hover:underline" @click="cite(other)">
                <b class="text-primary">{{ other.title || '원문' }} #{{ other.root_id }} ↗</b> {{ other.quote }}
              </button>
            </details>
          </div>
          <details v-if="hit.editions?.length" class="rounded-lg border p-3 text-ui">
            <summary class="cursor-pointer font-semibold text-primary">시행일이 다른 원문 비교 · {{ hit.editions.length }}개</summary>
            <p class="my-1 text-muted-foreground">대상과 조항이 같고 시행일이 달라 같은 규정의 다른 판본으로 추정했습니다. 적용 대상과 종료일을 원문에서 확인하세요.</p>
            <button v-for="other in hit.editions" :key="other.document_id" type="button" class="block py-1 text-left hover:underline"
              @click="selected = { id: other.document_id, version: other.row_version, text: '' }; reader = true">
              {{ other.title || '원문' }} · 문서 #{{ other.document_id }} ↗
            </button>
          </details>
          <details v-if="hit.related?.length" class="text-ui">
            <summary class="cursor-pointer text-primary">같은 근거로 묶은 문서 {{ hit.related.length }}개</summary>
            <button v-for="other in hit.related" :key="other.document_id" type="button" class="mt-1 block py-1 text-left hover:underline"
              @click="selected = { id: other.document_id, version: other.row_version, text: '' }; reader = true">
              {{ other.title || '원문' }} · 문서 #{{ other.document_id }} ↗
            </button>
          </details>
          <div v-if="hit.conflicts.length" class="space-y-2 rounded-lg border border-warning-ink/30 p-3 text-ui">
            <b class="text-warning-ink">이 문서에 해결되지 않은 내용 충돌이 있습니다. 양쪽 원문을 확인하세요.</b>
            <button v-for="(p,i) in hit.conflicts" :key="i" class="block text-left hover:underline" @click="cite(p)">
              <b class="text-primary">원문 #{{ p.root_id }} ↗</b> {{ p.quote }}
            </button>
          </div>
          <p class="text-meta text-muted-foreground">
            원문 #{{ hit.origin }} · 문서 #{{ hit.document_id }}
            <span v-if="hit.rerank_score != null" title="질문과 원문을 함께 읽은 모델 점수입니다. 같은 질문의 후보끼리만 비교하세요."> · 재순위화 점수 {{ hit.rerank_score.toFixed(2) }}</span>
            <span v-if="hit.score !== null"> · {{ hit.original_rank || !hit.fact_rank ? '원문 유사도' : '결합 유사도' }} {{ hit.score.toFixed(3) }}</span>
            <span v-if="hit.judgment != null"> · 기존 판정 {{ hit.judgment ? '정답 ' + hit.judgment : '오답' }}</span>
          </p>
        </div>
      </li>
    </ol>
    <SearchComparison :result="result" :previous="previous" :dataset-id="datasetId" :rows="result[view] ?? []" />
    <OriginalReader v-model:open="reader" :document-id="selected?.id ?? null" :expected-version="selected?.version"
      :highlight="selected?.text" :source-offset="selected?.start" />
  </section>
</template>
