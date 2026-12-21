<!-- 데이터 하위의 지식 정리. 과거 결정은 보존하고 새 검토본은 별도 작업으로 만든다. -->
<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { LoaderCircle, Plus } from '@lucide/vue'
import { errorMessage } from '@/system/http'
import { Button } from '@/system/ui/button'
import { knowledgeApi, phases, statusName, type Plan, type Run } from '@/modules/retrieval/knowledge/api'
import PlanCard from '@/modules/retrieval/knowledge/PlanCard.vue'
import FactQuestions from '@/modules/retrieval/knowledge/FactQuestions.vue'
import ReviewList from '@/modules/retrieval/knowledge/ReviewList.vue'
import type { DatasetRead } from '@/modules/retrieval/types'

const props = defineProps<{ dataset: DatasetRead }>()
const route = useRoute()
const router = useRouter()
const runs = ref<Run[]>([])
const documentId = computed(() => Number(route.query.document) || undefined)
const pageIds = computed(() => route.query.documents ? String(route.query.documents).split(',').map(Number) : undefined)
const planning = computed(() => !!documentId.value || !!pageIds.value || route.query.new === '1' || !runs.value.length)
const run = computed(() => planning.value ? undefined : runs.value.find(r => r.id === Number(route.query.run))
  ?? active.value ?? runs.value.find(r => r.status === 'done') ?? runs.value[0])
const active = computed(() => runs.value.find(r => r.status === 'queued' || r.status === 'running'))
const ready = ref(false)
const busy = ref(false)
const error = ref('')
let timer: ReturnType<typeof setTimeout>
let controller: AbortController | undefined
let disposed = false
function open(id?: number) {
  error.value = ''
  void router.push({query: id ? {run:id} : {new:'1'}})
}
async function load() {
  clearTimeout(timer)
  controller?.abort()
  const next = new AbortController()
  controller = next
  try {
    const rows = await knowledgeApi(props.dataset.id).runs(next.signal)
    if (next.signal.aborted) return
    runs.value = rows
    ready.value = true
    if (active.value) timer = setTimeout(load, 1600)
  } catch (e) {
    if (!next.signal.aborted) error.value = errorMessage(e)
  }
}
async function submit(plan?: Plan) {
  if (busy.value) return
  const dataset = props.dataset.id
  const api = knowledgeApi(dataset)
  error.value = ''
  busy.value = true
  try {
    const result = plan ? await api.start(plan) : undefined
    if (!plan && active.value) await api.stop(active.value.id)
    if (disposed || dataset !== props.dataset.id) return
    await load()
    if (result && !disposed && dataset === props.dataset.id && !error.value) open(result.id)
  } catch (e) {
    if (!disposed && dataset === props.dataset.id) error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
watch(() => props.dataset.id, () => {
  runs.value = []
  ready.value = false
  error.value = ''
  void load()
}, { immediate:true })
onBeforeUnmount(() => { disposed = true; controller?.abort(); clearTimeout(timer) })
</script>
<template>
  <div class="space-y-4 px-4 py-5 text-ui sm:px-6 xl:px-8">
    <div class="flex flex-wrap items-center gap-3">
      <div class="mr-auto min-w-0 flex-[1_1_22rem]">
        <h2 class="text-title font-semibold">지식 정리</h2>
        <p v-if="route.query.questions && ready && planning" class="mt-1 text-muted-foreground">학습 질문을 만들려면 먼저 문서를 선택하고 AI로 초안을 만드세요. 원문을 보고 핵심 사실을 확정한 다음 ‘학습 질문 만들기’를 누르세요.</p>
        <p v-else-if="route.query.questions && run?.status === 'done'" class="mt-1 text-muted-foreground">평가 질문 준비 → AI 초안 검토 → 질문과 정답 추가 → 임베딩 모델 학습</p>
        <p v-else class="mt-1 text-muted-foreground">핵심 사실을 확정하면 검색을 시험하거나 학습 질문을 만들 수 있습니다. 검토만으로는 원문과 학습 데이터가 바뀌지 않습니다.</p>
      </div>
      <select v-if="runs.length" class="max-w-full rounded-md border bg-card px-2 py-1.5" aria-label="검토본 선택" :value="run?.id || ''"
        @change="open(Number(($event.target as HTMLSelectElement).value))">
        <option v-if="planning" value="" disabled>이전 검토본 열기</option>
        <option v-for="row in runs" :key="row.id" :value="row.id">#{{ row.id }} · {{ new Date(row.created_at).toLocaleString('ko-KR') }} · {{ row.plan.documents }}개 · {{ statusName[row.status] }}</option>
      </select>
      <Button v-if="run?.status === 'done'" as-child size="sm">
        <RouterLink :to="{name: 'retrieval-knowledge',params:{datasetId:dataset.id},query: route.query.questions ? {run:run.id} : {run:run.id,questions:1}}">
          {{ route.query.questions ? '핵심 사실 검토로 돌아가기' : '학습 질문 만들기' }}
        </RouterLink>
      </Button>
      <Button v-if="run?.status === 'done'" variant="outline" as-child size="sm">
        <RouterLink :to="{ name: 'retrieval-models-preview', params: { datasetId: dataset.id }, query: { run: run.id } }">이 검토본으로 검색 시험</RouterLink>
      </Button>
      <Button v-if="!planning && !active" variant="outline" @click="open()"><Plus />다시 정리</Button>
    </div>
    <div v-if="error" role="alert" class="text-danger-ink">{{ error }} <Button variant="outline" size="sm" @click="error = ''; load()">다시 불러오기</Button></div>
    <section v-if="active" class="card flex flex-wrap items-center gap-3 p-5" role="status">
      <LoaderCircle class="size-5 animate-spin text-primary" />
      <div class="mr-auto">
        <b>{{ active.cancel_requested ? '현재 요청이 끝나면 중단합니다' : active.phase ? phases[active.phase] : statusName[active.status] }}</b>
        <p class="mt-1 text-muted-foreground">문서 {{ active.plan.documents }}개 · AI 요청 {{ active.calls }} / 최대 {{ active.plan.max_calls }}회 · 다른 화면에서도 계속 진행됩니다.</p>
      </div>
      <Button v-if="run?.id !== active.id" variant="outline" @click="open(active.id)">진행 중인 검토본 보기</Button>
      <Button variant="outline" :disabled="active.cancel_requested || busy" @click="submit()">작업 취소</Button>
    </section>
    <PlanCard v-if="ready && planning && !active" :key="dataset.id + '-' + documentId + '-' + pageIds" :dataset-id="dataset.id" :document-id="documentId" :page-ids="pageIds" :busy="busy" @start="submit" />
    <template v-if="run && run.id !== active?.id">
      <details class="text-muted-foreground">
        <summary class="cursor-pointer">검토본 #{{ run.id }} · 문서 {{ run.plan.documents }}개 · AI 요청 {{ run.calls }}회 {{ run.tokens ? '· ' + run.tokens.toLocaleString() + '토큰' : '' }}</summary>
        <p class="mt-1 break-all">{{ run.plan.provider }} · {{ run.plan.model }} · {{ run.plan.host }} · 에이전트 v{{ run.plan.agent }} ·
          {{ run.plan.scope.document_ids ? '문서 ' + run.plan.scope.document_ids.join(', ') : run.plan.scope.document_id ? '문서 #' + run.plan.scope.document_id : (run.plan.scope.offset+1) + '번째부터' }}
          · 건너뛴 구간 {{ run.plan.skipped }}개</p>
      </details>
      <FactQuestions v-if="run.status === 'done' && route.query.questions" :key="run.id" :dataset-id="dataset.id" :run-id="run.id" />
      <ReviewList v-else-if="run.status === 'done'" :key="'review-' + run.id" :dataset-id="dataset.id" :run-id="run.id" />
      <div v-else class="card space-y-2 p-5">
        <b>{{ run.status === 'failed' ? '초안을 만들지 못했습니다.' : '작업을 취소했습니다.' }}</b>
        <p class="break-words">{{ run.error || '기존 검토본은 유지됩니다.' }}</p>
        <Button v-if="!active" @click="open()">범위와 모델 다시 확인</Button>
      </div>
    </template>
  </div>
</template>
