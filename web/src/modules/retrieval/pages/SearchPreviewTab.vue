<!-- 학습 전 검색 시험. 질문을 명시적으로 제출할 때만 검색하고 결과에서 원문을 바로 연다. -->
<script setup lang="ts">
import { ArrowLeft, ArrowRight, Sparkles, LoaderCircle, Plus, Search, X } from '@lucide/vue'
import { computed, inject, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { RouterLink, onBeforeRouteLeave, useRoute } from 'vue-router'

import { openConnectionSettings } from '@/system/connections/connections'
import BaseDownloadDialog from '@/system/models/BaseDownloadDialog.vue'
import { fmt } from '@/system/format'
import { errorMessage, isAbortError } from '@/system/http'
import { isConnected, readiness } from '@/system/readiness'
import { Button } from '@/system/ui/button'
import { Input } from '@/system/ui/input'
import { Segmented } from '@/system/ui/segmented'

import { getQuery, previewSearch, searchOptions } from '@/modules/retrieval/api'
import SearchResults from './SearchResults.vue'
import { writeDataQuery } from '@/modules/retrieval/data/filters'
import { RETRIEVAL_GUIDE } from '@/modules/retrieval/datasetRefresh'
import { inputIssue, QUESTION_LIMIT } from '@/modules/retrieval/preview'
import type { DatasetRead, SearchPreviewCreate, SearchOptions, SearchPreviewRead } from '@/modules/retrieval/types'
import { useWorkspace } from '@/modules/retrieval/workspace'

const props = defineProps<{ dataset: DatasetRead }>()
const route = useRoute()
const guide = inject(RETRIEVAL_GUIDE)!
const memory = useWorkspace()
const questionList = memory.tables.queries
  ? writeDataQuery({ ...memory.tables.queries, open: null })
  : { view: 'queries' }
const trained = ref<number>()
const connected = computed(() => !!trained.value || isConnected('embedding'))
const embedding = computed(() => readiness.value?.models.find((item) => item.role === 'embedding'))
const model = computed(() => props.dataset.settings?.target_model || embedding.value?.model || embedding.value?.name)
const options = ref<SearchOptions>()
const optionsError = ref('')
const selectedRun = ref<number>()
const run = computed(() => options.value?.runs.find(r => r.id === selectedRun.value))
const agent = computed(() => options.value?.agent)
const mode = ref<SearchPreviewCreate['mode']>('literal')
const manualMode = ref(false)
const modes = computed(() => [
  { value: 'hybrid' as const, label: '원문 + 핵심 사실', disabled: !connected.value },
  { value: 'semantic' as const, label: '원문 뜻 검색', disabled: !connected.value },
  { value: 'literal' as const, label: '본문 찾기' },
])
const limits = [3, 5, 10].map((value) => ({ value, label: value + '개' }))
const auto = ref(false)
const useAgent = computed(() => auto.value && mode.value !== 'literal' && !divided.value)
const previous = ref<SearchPreviewRead>()
const queryText = ref('')
const editing = ref<HTMLElement>()
function recommended() {
  if (!manualMode.value) {
    mode.value = !connected.value ? 'literal' : route.query.run || trained.value ? 'hybrid'
      : memory.draft?.mode ?? (run.value?.approved ? 'hybrid' : 'semantic')
  }
}
watch(connected, () => {
  if (!connected.value) { mode.value = 'literal'; auto.value=false }
  recommended()
})
const refresh = ref(0)
watch([() => props.dataset.id, () => route.query.run, () => route.query.trained, refresh], async (_,__,onCleanup) => {
  const abort = new AbortController()
  onCleanup(() => abort.abort())
  options.value=undefined
  trained.value=undefined
  auto.value=false
  optionsError.value=''
  try {
    const data = await searchOptions(props.dataset.id,abort.signal)
    if (abort.signal.aborted) return
    options.value=data
    const number = Number(route.query.trained)
    trained.value = data.trained.find(v => v.number === number)?.number
    if (number && !trained.value) optionsError.value = '요청한 학습 버전이 로드되어 있지 않습니다. 사용할 모델을 확인하세요.'
    const requested = Number(route.query.run)
    const found = data.runs.find(r => r.id === requested)
    selectedRun.value = (found ?? data.runs.find(r => r.approved) ?? data.runs[0])?.id
    if (requested && !found) {
      optionsError.value='요청한 검토본이 없습니다. 사용할 검토본을 확인하세요.'
      selectedRun.value=undefined
    }
    recommended()
  } catch (cause) {
    if (!isAbortError(cause)) optionsError.value=errorMessage(cause)
  }
},{immediate:true})
const downloadReranker = ref(false)
const rerank = ref(memory.draft?.rerank ?? false)
function rerankerReady(name: string) {
  if (options.value?.reranker?.name === name) {
    options.value.reranker.ready = true
    rerank.value = true
  }
}
const organize = ref(memory.draft?.organize ?? true)
const top = ref(memory.draft?.top ?? 3)
const text = ref('')
const divided = ref(false)
const parts = ref(['', ''])
const input = computed(() => ({
  text: text.value.trim(),
  mode: mode.value,
  top: top.value,
  parts: divided.value ? parts.value.map((part) => part.trim()) : [],
  trained_version: mode.value !== 'literal' ? trained.value : undefined,
  auto_split: useAgent.value,
  ...(mode.value !== 'literal' && options.value?.reranker?.ready && rerank.value ? { rerank: true } : {}),
  ...(mode.value === 'hybrid' ? { organize: organize.value } : {}),
  agent_key: useAgent.value ? agent.value?.key : undefined,
  ...(mode.value === 'hybrid' && run.value ? {run_id:run.value.id,version:run.value.version} : {}),

}))
const issue = computed(() => inputIssue(input.value))
const waiting = ref(false)
const searching = ref(false)
const failure = ref('')
const result = ref<SearchPreviewRead | null>(null)
const canSearch = computed(() => {
  if (waiting.value || searching.value || issue.value) return false
  if (mode.value === 'literal') return true
  if (!connected.value || (useAgent.value && !agent.value)) return false
  return mode.value !== 'hybrid' || (!!options.value && (!options.value.runs.length || !!run.value))
})
const queryId = computed(() => Number(route.query.query) || null)
let queryVersion: number | undefined
let controller: AbortController | null = null

function reset() {
  controller?.abort()
  searching.value = false
  result.value = null
  failure.value = ''
}

watch([input, () => props.dataset.updated_at, model, () => embedding.value?.base_url], () => {
  if (!waiting.value) reset()
})
watch([text,mode,top,selectedRun,() => props.dataset.id], () => {previous.value=undefined})
watch([queryId, () => props.dataset.id], async ([id]) => {
  if (route.name !== 'retrieval-models-preview') return
  reset()
  const saved = memory.draft
  queryText.value = ''
  queryVersion = undefined
  waiting.value = false
  divided.value = false
  parts.value = ['', '']
  text.value = ''
  function restoreDraft() {
    if (!saved || saved.queryId !== id || saved.queryVersion !== queryVersion) return
    text.value = saved.text
    parts.value = saved.parts.length >= 2 ? [...saved.parts] : ['', '']
    divided.value = saved.divided
  }
  if (!id) return restoreDraft()
  const request = new AbortController()
  controller = request
  waiting.value = true
  try {
    const { query } = await getQuery(id, request.signal)
    if (request.signal.aborted) return
    if (query.dataset_id !== props.dataset.id || query.is_trashed) {
      failure.value = '이 데이터셋에서 사용할 수 없는 질문입니다. 직접 입력해 주세요.'
      return
    }
    text.value = queryText.value = query.text
    queryVersion = query.row_version
    restoreDraft()
  } catch (error) {
    if (!isAbortError(error)) failure.value = errorMessage(error)
  } finally {
    if (!request.signal.aborted) waiting.value = false
  }
}, { immediate: true })

onBeforeUnmount(() => controller?.abort())
onBeforeRouteLeave(() => {
  if (!waiting.value && (!queryId.value || queryVersion != null)) {
    memory.draft = { ...input.value, queryId: queryId.value, queryVersion, parts: [...parts.value], divided: divided.value }
  }
})

async function search() {
  if (!canSearch.value) return
  reset()
  const request = new AbortController()
  controller = request
  searching.value = true
  try {
    const saved = queryId.value && queryVersion && queryText.value.trim() === input.value.text
      ? { query_id: queryId.value, query_version: queryVersion } : {}
    const response = await previewSearch(props.dataset.id, {...input.value,...saved}, request.signal)
    if (request.signal.aborted) return
    if (previous.value?.snapshot !== response.snapshot || previous.value?.text !== response.text ||
        previous.value?.split.method === response.split.method) previous.value = undefined
    result.value = response
  } catch (error) {
    if (!isAbortError(error)) failure.value = errorMessage(error)
  } finally {
    if (!request.signal.aborted) searching.value = false
  }
}

function chooseSplit(method:'original'|'manual'|'agent') {
  if (result.value?.parts.length) previous.value=result.value
  auto.value=method==='agent'
  divided.value=method==='manual'
}
function editParts(values:string[]) {
  chooseSplit('manual')
  parts.value=[...values]
  nextTick(() => editing.value?.querySelector('input')?.focus())
}
</script>

<template>
  <BaseDownloadDialog v-if="options?.reranker" v-model:open="downloadReranker" :name="options.reranker.name" @done="rerankerReady" />
  <div class="max-w-[1320px] space-y-4 px-3 py-5 sm:px-6 xl:px-8" data-search-preview>
    <div class="flex flex-wrap items-center gap-2">
      <Button v-if="memory.returnTo" as-child size="sm" variant="quiet">
        <RouterLink :to="memory.returnTo" data-action="back-to-data"><ArrowLeft />보던 데이터로</RouterLink>
      </Button>
      <span class="text-ui text-muted-foreground">현재 문서 {{ fmt(dataset.document_count) }}개(조각 포함) · 학습과 질문 저장 없이 시험합니다.</span>
      <Button v-if="dataset.query_count" as-child size="sm" variant="outline" class="ml-auto">
        <RouterLink :to="{ name: 'retrieval-data', params: { datasetId: dataset.id }, query: questionList }">
          기존 질문 고르기<ArrowRight />
        </RouterLink>
      </Button>
    </div>
    <section v-if="!dataset.document_count" class="card space-y-3 p-6">
      <h2 class="font-semibold">먼저 검색할 문서를 추가하세요.</h2>
      <Button as-child><RouterLink :to="{ name: 'retrieval-add', params: { datasetId: dataset.id } }">문서 추가</RouterLink></Button>
    </section>
    <form v-else class="card space-y-4 p-5" @submit.prevent="search">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <label for="preview-text" class="text-title font-semibold">무엇을 찾고 싶으세요?</label>
        <div class="flex flex-wrap gap-1 rounded-md bg-muted/60 p-1" role="group" aria-label="검색 방식">
          <Button v-for="option in modes" :key="option.value" type="button" size="sm"
            :disabled="searching || option.disabled" :variant="mode === option.value ? 'outline' : 'quiet'"
            :aria-pressed="mode === option.value" :class="mode === option.value && 'text-primary'"
            @click="mode = option.value; manualMode = true; auto = false">{{ option.label }}</Button>
        </div>
      </div>
      <label v-if="options?.trained.length" class="flex flex-wrap items-center gap-2 text-ui">
        검색 모델
        <select v-model="trained" aria-label="검색 모델" class="max-w-full rounded-md border bg-card px-2 py-1.5" :disabled="searching"
          @change="manualMode=false; auto=false; recommended()">
          <option :value="undefined">현재 임베딩 모델 · {{ model || '연결 필요' }}</option>
          <option v-for="v in options.trained" :key="v.number" :value="v.number">학습 버전 #{{ v.number }} · {{ v.model }}</option>
        </select>
      </label>
      <div class="flex items-center gap-2">
        <Input id="preview-text" v-model="text" :disabled="waiting || searching" class="h-10 min-w-0 flex-1 text-body"
          :placeholder="mode === 'literal' ? '단어나 문구 입력' : '예) 책을 몇 권까지 빌릴 수 있나요?'"
          autocomplete="off" :maxlength="QUESTION_LIMIT" />
        <Button v-if="searching" type="button" variant="outline" class="h-10" @click="reset"><LoaderCircle class="animate-spin" />대기 중단</Button>
        <Button v-else type="submit" class="h-10" size="lg" data-action="search-preview"
          :disabled="!canSearch">
          <Search />검색
        </Button>
      </div>
      <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-ui text-muted-foreground">
        <span v-if="mode === 'literal'">입력한 문구가 그대로 들어간 본문을 찾습니다. 모델을 사용하지 않습니다.</span>
        <span v-else-if="trained">학습 버전 #{{ trained }}의 저장 문서와 현재 원문을 대조합니다. {{ mode === 'hybrid' ? '사실과 인용도 이 모델로 계산합니다.' : '' }}</span>
        <span v-else class="break-all">{{ model }} · {{ mode === 'hybrid' ? '질문, 문서, 확정 사실과 인용 구간을' : '질문과 문서를' }} 임베딩 서버로 보냅니다.</span>
        <button v-if="!connected" type="button" class="font-semibold text-primary hover:underline" @click="openConnectionSettings">뜻으로 찾으려면 임베딩 연결</button>
      </div>
      <div v-if="mode === 'hybrid'" class="flex flex-wrap items-center gap-2 text-ui">
        <select v-if="options?.runs.length" v-model="selectedRun" :disabled="searching" aria-label="검색할 검토본" class="max-w-full rounded-md border bg-card px-2 py-1.5">
          <option v-for="r in options.runs" :key="r.id" :value="r.id">검토본 #{{ r.id }} · 확정 {{ r.approved }}개 · {{ new Date(r.created_at).toLocaleDateString('ko-KR') }}</option>
        </select>
        <p v-if="options && !run?.approved" class="text-muted-foreground">확정한 사실이 없으면 원문으로 검색합니다.</p>
        <p v-else-if="run" class="text-muted-foreground">원문 근거가 유효한 사실만 사용합니다.</p>
        <RouterLink class="font-semibold text-primary hover:underline" :to="{name:'retrieval-knowledge',params:{datasetId:dataset.id},query:{run:run?.id}}">지식 정리 열기</RouterLink>
        <label class="flex w-full cursor-pointer items-start gap-2 rounded-lg bg-muted/50 p-3">
          <input v-model="organize" :disabled="searching" type="checkbox" class="mt-1 size-4 shrink-0 accent-primary" />
          <span><b>근거 자동 정리</b> · 같은 근거는 묶고 충돌하는 원문은 함께 보여줍니다.
            <span class="mt-1 block text-muted-foreground">시행일이 적힌 규정은 질문 날짜를 우선합니다. 예전 자료를 찾으려면 질문에 연도를 넣어 주세요.</span>
          </span>
        </label>
      </div>
      <div v-if="mode !== 'literal' && options?.reranker" class="rounded-lg border px-3 py-2.5 text-ui">
        <label v-if="options.reranker.ready" class="flex items-start gap-2">
          <input v-model="rerank" type="checkbox" class="mt-1 size-4 shrink-0 accent-primary" :disabled="searching" />
          <span>
            <b>질문에 맞는 원문 먼저 보기</b>
            <span class="ml-1 text-meta text-muted-foreground">재순위화</span>
            <span class="mt-0.5 block text-muted-foreground">후보 최대 {{ options.reranker.window }}개를 이 서버에서 다시 읽습니다. 첫 검색은 모델을 불러오느라 조금 더 걸릴 수 있습니다.</span>
          </span>
        </label>
        <div v-else class="flex flex-wrap items-center justify-between gap-2">
          <span><b>질문에 맞는 원문 먼저 보기</b> · 후보를 다시 읽고 순위를 조정합니다.</span>
          <Button type="button" size="sm" variant="outline" :disabled="searching" @click="downloadReranker=true">재순위화 모델 받기 · 약 2.3GB</Button>
        </div>
      </div>
      <div class="flex flex-wrap items-center justify-between gap-2 border-t pt-3">
        <div class="flex flex-wrap items-center gap-1.5 text-ui" role="group" aria-label="질문 나누기">
          <Button type="button" size="sm" :disabled="searching" :aria-pressed="!divided && !useAgent" :variant="!divided && !useAgent ? 'outline' : 'quiet'" @click="chooseSplit('original')">그대로 검색</Button>
          <Button v-if="mode !== 'literal'" type="button" size="sm" :disabled="searching || !agent" :aria-pressed="useAgent" :variant="useAgent ? 'default' : 'quiet'" @click="chooseSplit('agent')"><Sparkles />AI가 나눌지 판단</Button>
          <Button type="button" size="sm" :variant="divided ? 'outline' : 'quiet'" :aria-expanded="divided" :disabled="waiting || searching" data-action="divide" @click="chooseSplit(divided ? 'original' : 'manual')">질문 직접 나누기</Button>
        </div>
        <span class="inline-flex items-center gap-2 text-ui text-muted-foreground">
          최대 결과 <Segmented v-model="top" label="결과 수" :options="limits" :disabled="searching" />
        </span>
      </div>
      <p v-if="useAgent && agent" class="rounded-lg bg-accent p-3 text-ui [overflow-wrap:anywhere]">
        검색할 때 원래 질문만 {{ agent.model }} ({{ agent.host }})에 보냅니다. 여러 요구가 있으면 2~3개로 나눕니다.
        {{ agent.provider === 'chatgpt' ? 'ChatGPT 구독 사용량을 씁니다.' : '유료 API는 비용이 발생할 수 있습니다.' }}
      </p>
      <p v-else-if="mode !== 'literal' && !divided" class="text-ui text-muted-foreground">
        <template v-if="agent">두 가지 이상을 묻는다면 ‘AI가 나눌지 판단’을 선택하세요. 지금은 LLM을 사용하지 않습니다.</template>
        <template v-else>AI 분해에는 언어 모델이 필요합니다. <button type="button" class="text-primary" @click="openConnectionSettings">모델 설정</button></template>
      </p>
      <p v-if="optionsError || (options && !agent)" class="text-ui text-muted-foreground">{{ optionsError }} <button type="button" class="text-primary" @click="refresh++">연결과 검토본 다시 확인</button></p>
      <fieldset v-if="divided" ref="editing" :disabled="searching" class="min-w-0 space-y-2 rounded-lg bg-muted/50 p-3">
        <p class="text-ui">한 번에 여러 가지를 물을 때 2~3개로 나눠 보세요. 원래 질문만 검색했을 때와 비교할 수 있습니다.</p>
        <div v-for="(_, i) in parts" :key="i" class="flex items-center gap-2">
          <label :for="'preview-part-' + i" class="text-ui font-semibold text-primary">{{ i + 1 }}</label>
          <Input :id="'preview-part-' + i" v-model="parts[i]" :aria-label="'나눈 질문 ' + (i + 1)" :maxlength="QUESTION_LIMIT"
            :placeholder="mode === 'literal' ? '찾을 문구 한 가지' : '대상과 조건을 포함한 질문 한 가지'" />
          <Button v-if="parts.length > 2" type="button" size="icon-sm" variant="quiet" :aria-label="'나눈 질문 ' + (i + 1) + ' 삭제'" @click="parts.splice(i, 1)"><X /></Button>
        </div>
        <Button v-if="parts.length < 3" type="button" variant="outline" size="sm" @click="parts.push('')"><Plus />질문 추가</Button>
      </fieldset>
      <p v-if="issue && (text || divided)" class="text-ui text-muted-foreground" role="status">{{ issue }}</p>
      <p v-if="failure" role="alert" class="text-ui text-danger-ink">
        {{ failure }}
        <button type="button" class="font-semibold underline" @click="refresh++; failure=''">연결과 검토본 새로 고침</button>
        <RouterLink v-if="mode !== 'literal'" class="ml-1 font-semibold underline" :to="{ name: 'retrieval-diagnosis', params: { datasetId: dataset.id } }">진단 열기</RouterLink>
      </p>
    </form>

    <SearchResults v-if="result" :result="result" :dataset-id="dataset.id" :previous="previous" @edit="editParts" />
    <div v-if="result" class="flex flex-wrap items-center gap-2 text-ui text-muted-foreground">
      {{ result.mode !== 'literal' ? '유사도는 정답 확률과 다릅니다. 원문에서 내용을 확인하세요.' : '일치한 문서를 문서 번호 순으로 찾았습니다.' }}
      <Button variant="outline" class="ml-auto" @click="guide.openExport('corpus')">색인용 문서 내보내기</Button>
    </div>
  </div>
</template>
