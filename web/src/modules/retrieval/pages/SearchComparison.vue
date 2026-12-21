<!-- 한 시험에서만 쓰는 근거별 비교와 상세 기록. 원래 질문·검토 기록은 바꾸지 않는다. -->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { coverage } from '@/modules/retrieval/preview'
import type { SearchPreviewHitRead, SearchPreviewRead } from '@/modules/retrieval/types'

const props = defineProps<{result:SearchPreviewRead; previous?:SearchPreviewRead; rows:SearchPreviewHitRead[]; datasetId:number}>()
const groups = ref<number[][]>([])
const labels = ref<string[]>([])
const trials = computed(() => {
  const r = props.result
  const list = [{name:'원문만',rows:r.baseline}]
  if (r.index?.available) list.push({name:'원문 + 핵심 사실',rows:r.unsplit})
  if (r.parts.length && r.index?.available) list.push({name:'원문 + 분해',rows:r.split_originals})
  if (r.rerank?.status === 'applied' && r.before_rerank) {
    list.push({ name: '재순위화 전', rows: r.before_rerank }, { name: '재순위화 후', rows: r.hits })
  }
  for (const result of [props.previous, r]) {
    if (result === r && r.rerank?.status === 'applied') continue
    if (!result?.parts.length || result.snapshot !== r.snapshot) continue
    list.push({name:(result.index?.available ? '결합 + ' : '') + (result.split.method === 'agent' ? 'AI 분해' : '직접 분해'),rows:result.hits})
  }
  return list
})
const choices = computed(() => [...new Map(trials.value.flatMap(t => t.rows.map(row => [row.document_id,row] as const))).values()])
const limits = computed(() => props.result.documents < 4 || props.result.baseline.length >= 5 ? [3,5] : [3])
const rank = (id:number) => props.result.baseline.find(row => row.document_id === id)?.rank
watch(() => [props.result.text, props.result.snapshot], ([text,snapshot],previous) => {
  if (previous?.[0] === text && previous[1] === snapshot) return
  labels.value = props.result.parts.length ? [...props.result.parts] : [text]
  groups.value = labels.value.map(() => [])
},{immediate:true})
</script>
<template>
  <div class="space-y-2 border-t bg-muted/20 p-4 text-ui [overflow-wrap:anywhere] sm:px-5">
    <details v-if="trials.length > 1">
      <summary class="cursor-pointer font-semibold text-primary">근거별 비교 · 필요한 문서를 모두 찾았나요?</summary>
      <p class="my-2 text-muted-foreground">요구마다 정답으로 인정할 문서를 고르세요. 같은 요구는 한 문서만 찾아도 충족합니다. 이 화면에서만 비교하며 저장하지 않습니다.</p>
      <fieldset v-for="(label,i) in labels" :key="i" class="my-2 rounded-lg border bg-card p-3">
        <legend class="px-1 font-semibold">{{ i+1 }}. {{ label }}</legend>
        <div class="grid gap-1">
          <label v-for="doc in choices" :key="doc.document_id" class="flex items-center gap-2">
            <input v-model="groups[i]" type="checkbox" :value="doc.document_id" class="accent-primary" />
            <span class="line-clamp-2">#{{ doc.document_id }} {{ doc.title }} · {{ doc.text }}</span>
          </label>
        </div>
      </fieldset>
      <p v-if="previous?.parts.length" class="mb-2">이전 {{ previous.split.method === 'agent' ? 'AI' : '직접' }} 분해 · {{ previous.parts.join(' / ') }}</p>
      <table class="w-full text-left">
        <thead><tr><th>검색 방식</th><th v-for="k in limits" :key="k">상위 {{ k }}개</th></tr></thead>
        <tbody>
          <tr v-for="trial in trials" :key="trial.name" class="border-t">
            <td class="py-2">{{ trial.name }}</td>
            <td v-for="k in limits" :key="k">{{ coverage(trial.rows,groups,k) === null ? '미측정' : coverage(trial.rows,groups,k) + ' / ' + groups.length }}</td>
          </tr>
        </tbody>
      </table>
      <p class="text-meta text-muted-foreground">비교한 결과에 없는 정답은 선택할 수 없습니다. 수치는 선택한 문서에 도달한 요구 수이며, 답변의 정확도를 판정하지 않습니다.</p>
    </details>
    <details>
      <summary class="cursor-pointer font-medium text-muted-foreground">상세 기록 · 점수와 순위 변화</summary>
      <div class="mt-2 space-y-1">
        <p>원래 질문 · {{ result.text }}</p>
        <p>검색 시점 {{ result.snapshot.slice(0,12) }} · {{ result.model || '본문 찾기' }} · {{ Math.round(result.ms) }}ms</p>
        <p v-if="result.split.model">분해 모델 {{ result.split.model }} · {{ Math.round(result.split.ms) }}ms · {{ result.split.tokens ? result.split.tokens.toLocaleString() + '토큰' : '사용량 미제공' }}</p>
        <template v-if="result.index">
          <p>검토본 #{{ result.index.run_id }} v{{ result.index.version }} · 확정 사실 {{ result.index.facts }}개 · 인용 {{ result.index.passages }}개 · 미확정 또는 근거 변경으로 제외 {{ result.index.excluded }}개</p>
          <p>색인 {{ result.index.fingerprint.slice(0,12) }} · {{ !result.index.available ? '사용하지 않음' : result.index.cached ? '저장된 벡터 재사용' : '새 검색' }} · 업무별 안내는 순위 계산에 사용하지 않습니다.</p>
          <p v-if="result.index.available">질문과 사실, 질문과 인용의 유사도를 절반씩 반영하고 원문 순위와 합칩니다. 같은 사실의 다른 출처는 펼쳐서 확인하세요.</p>
        </template>
        <div v-for="row in rows" :key="row.document_id" class="border-t py-2">
          <b>문서 #{{ row.document_id }} · {{ rank(row.document_id) ? rank(row.document_id) + '위' : '원문 결과 밖' }} → {{ row.rank }}위</b>
          <p v-for="(proof,i) in row.evidence" :key="i">
            {{ proof.part ? '질문 ' + proof.part : '원래 질문' }} ·
            <RouterLink v-if="result.index" class="text-primary underline" :to="{ name:'retrieval-knowledge',params:{datasetId},query:{run:result.index.run_id,kind:'fact',item:proof.fact} }">사실 #{{ proof.fact }}</RouterLink>
            {{ proof.fact_score.toFixed(3) }} · 원문 #{{ proof.root_id }} v{{ proof.revision }} {{ proof.start+1 }}~{{ proof.end }}자 {{ proof.passage_score.toFixed(3) }} · 평균 {{ proof.score.toFixed(3) }}
          </p>
        </div>
      </div>
    </details>
  </div>
</template>
