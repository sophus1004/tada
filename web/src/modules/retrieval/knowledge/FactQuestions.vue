<!-- 한 사실의 여러 출처를 함께 보여 주고, 확인한 질문만 기존 학습 흐름으로 보낸다. -->
<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { ArrowRight, BookOpen, LoaderCircle, Sparkles } from '@lucide/vue'
import { Button } from '@/system/ui/button'
import { Input } from '@/system/ui/input'
import { errorMessage } from '@/system/http'
import { openConnectionSettings } from '@/system/connections/connections'
import { useTraining } from '@/modules/retrieval/training/useTraining'
import { useDatasetRefresh } from '@/modules/retrieval/datasetRefresh'
import OriginalReader from '@/modules/retrieval/data/OriginalReader.vue'
import { factQuestionApi, type QuestionPlan, type FactSource } from './api'

const props = defineProps<{ datasetId: number; runId: number }>()
const api = factQuestionApi(props.datasetId, props.runId)
const refresh = useDatasetRefresh()
const training = useTraining(() => props.datasetId)
const cancel = new AbortController()
const plan = ref<QuestionPlan>()
const busy = ref('')
const note = ref('')
const error = ref('')
const count = ref(3)
const selected = ref<number[]>([])
const checked = ref<number[]>([])
const edits = ref<Record<number, string>>({})
const exam = ref<number>()
const examText = ref('')
const stop = ref(false)
const discarding = ref(false)
const reader = ref(false)
const source = ref<FactSource>()
const facts = computed(() => plan.value?.facts ?? [])
const eligible = computed(() => facts.value.filter(f => !f.protected))
const unused = computed(() => facts.value.filter(f => !f.used))
const reserved = computed(() => unused.value.find(f => f.number === exam.value))
const rows = computed(() => plan.value?.drafts ?? [])
const selectable = computed(() => rows.value.filter(q => !q.stale))
const chosen = computed(() => selectable.value.filter(q => checked.value.includes(q.id)))
const canGenerate = computed(() => !!plan.value?.model && !!calls.value && !busy.value)
const groups = computed(() => {
  const lookup = new Map(facts.value.map(f => [f.number, f]))
  const keys = [...new Set(rows.value.map(q => q.number))]
  return keys.map(number => ({
    number, fact: lookup.get(number), items: rows.value.filter(q => q.number === number),
  }))
})
const calls = computed(() => Math.ceil(selected.value.length / 4))
const ready = computed(() => !!plan.value && plan.value.train >= 20 && !!plan.value.evaluation && !plan.value.leaks)
const valid = computed(() => chosen.value.length > 0 && chosen.value.length <= 200
  && chosen.value.every(q => (edits.value[q.id] ?? '').trim().length >= 3))

function openSource(p: FactSource) {
  source.value = p
  reader.value = true
}
async function load() {
  const next = await api.plan(cancel.signal)
  if (cancel.signal.aborted) return
  const changed = plan.value?.fingerprint !== next.fingerprint
  plan.value = next
  if (changed) {
    selected.value = eligible.value.filter(f => !f.used && !rows.value.some(q => !q.stale && q.number === f.number)).slice(0, 10).map(f => f.number)
    checked.value = []
    exam.value = undefined
    examText.value = ''
  }
  checked.value = checked.value.filter(id => selectable.value.some(q => q.id === id))
  edits.value = Object.fromEntries(rows.value.map(q => [q.id, edits.value[q.id] ?? q.text]))
  discarding.value = false
}

async function act(label: string, work: () => Promise<void>, update = false) {
  if (busy.value) return
  busy.value = label
  error.value = note.value = ''
  try {
    await work()
    if (update && !cancel.signal.aborted) await Promise.all([refresh(), training.refresh()])
  } catch (e) {
    if (!cancel.signal.aborted) error.value = errorMessage(e)
  } finally {
    if (!cancel.signal.aborted) {
      try { await load() } catch (e) { error.value = errorMessage(e) }
    }
    busy.value = ''
  }
}
function reload() { void act('목록 확인 중', async () => {}) }
function evaluate() {
  const p = plan.value
  if (!p || !reserved.value) return
  const number = reserved.value.number
  void act('평가 질문 저장 중', async () => {
    await api.evaluate(p.version, number, examText.value.trim())
    note.value = '평가 질문을 저장했습니다. 같은 원문과 중복 근거는 학습용 질문 생성에서 빠집니다.'
    examText.value = ''
    exam.value = undefined
  }, true)
}

function generate() {
  const p = plan.value
  if (!p || !selected.value.length || !p.model) return
  const batch = [...selected.value]
  stop.value = false
  void act('질문 생성 중', async () => {
    let added = 0
    let tokens = 0
    for (let i = 0; i < batch.length && !stop.value && !cancel.signal.aborted; i += 4) {
      busy.value = '질문 생성 중 · ' + (i / 4 + 1) + ' / ' + Math.ceil(batch.length / 4)
      const result = await api.generate(p, batch.slice(i, i + 4), count.value)
      selected.value = selected.value.filter(n => !batch.slice(i, i + 4).includes(n))
      added += result.added
      tokens += result.tokens
    }
    note.value = (stop.value ? '요청을 중단했습니다. ' : '') + '초안 ' + added + '개를 추가했습니다.'
      + (tokens ? ' · ' + tokens.toLocaleString() + '토큰' : '')
      + (added < batch.length * count.value ? ' 중복, 근거가 부족한 질문 또는 모델이 생략한 항목은 빠질 수 있습니다.' : '')
  })
}

function save() {
  const p = plan.value
  if (!p || !valid.value) return
  const choices = chosen.value.map(q => ({ id: q.id, text: edits.value[q.id].trim() }))
  void act('선택한 질문과 정답 연결 중', async () => {
    const result = await api.save(p.version, choices)
    checked.value = []
    note.value = '학습용 질문 ' + result.ids.length + '개와 정답을 추가했습니다. 아래에서 실제 학습에 쓰일 개수를 확인하세요.'
  }, true)
}

function discard(stale = false) {
  const p = plan.value
  if (!p) return
  const ids = (stale ? rows.value.filter(q => q.stale) : chosen.value).slice(0, 200).map(q => q.id)
  if (!ids.length) return
  void act('초안 정리 중', async () => {
    await api.discard(p.version, ids)
    note.value = '초안 ' + ids.length + '개를 삭제했습니다.'
  })
}
reload()
onBeforeUnmount(() => { stop.value = true; cancel.abort() })
</script>

<template>
  <section class="space-y-4 [overflow-wrap:anywhere]" aria-label="핵심 사실로 학습 질문 만들기">
    <div class="card space-y-3 p-5">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <h3 class="text-title font-semibold">핵심 사실로 학습 질문 만들기</h3>
        <Button variant="outline" size="sm" :disabled="!!busy" @click="reload">목록 새로 고침</Button>
      </div>
      <p>AI가 만든 질문을 확인한 뒤 학습에 넣으세요. 정답은 근거가 있는 원문이나 조각에 연결됩니다.</p>
      <div v-if="plan" class="flex flex-wrap gap-x-5 gap-y-1 rounded-lg bg-muted/50 p-3">
        <span>확정 사실 <b>{{ facts.length }}</b>개</span>
        <span>질문 초안 <b>{{ rows.length }}</b>개</span>
        <span>학습 <b>{{ plan.train }}</b>개</span>
        <span>평가 <b>{{ plan.evaluation }}</b>개</span>
        <Button v-if="ready" as-child size="sm"><RouterLink :to="{name:'retrieval-training',params:{datasetId},query:{prepare:1}}">학습 준비로 이동</RouterLink></Button>
      </div>
    </div>
    <p v-if="error" class="rounded-lg border bg-card p-3 text-danger-ink" role="alert">{{ error }}</p>
    <p v-if="note" class="rounded-lg bg-accent p-3 text-accent-foreground" role="status">{{ note }}</p>
    <div v-if="busy" role="status" class="flex flex-wrap items-center gap-2">
      <LoaderCircle class="size-4 animate-spin" />{{ busy }}
      <Button v-if="busy.startsWith('질문 생성')" variant="outline" size="sm" :disabled="stop" @click="stop = true">{{ stop ? '현재 요청이 끝나면 중단합니다' : '다음 요청부터 중단' }}</Button>
    </div>
    <div v-if="plan && !facts.length" class="card space-y-3 p-5">
      <p>먼저 핵심 사실과 인용을 비교해 사실을 확정하세요. 원문이 바뀌었거나 충돌이 남은 사실은 사용할 수 없습니다.</p>
      <Button as-child><RouterLink :to="{name:'retrieval-knowledge',params:{datasetId},query:{run:runId}}">핵심 사실 검토하기</RouterLink></Button>
    </div>
    <template v-if="plan && facts.length">
      <fieldset :disabled="!!busy" class="card min-w-0 space-y-3 p-5">
        <h4 class="font-semibold">1. 평가할 질문을 따로 두세요</h4>
        <p v-if="plan.evaluation">평가 질문이 {{ plan.evaluation }}개 있습니다.</p>
        <p v-else>학습에 쓰지 않을 사실 하나를 골라 실제 사용자가 물어볼 질문을 직접 적으세요. 평가 질문이 있어야 모델을 학습할 수 있습니다.</p>
        <details :open="!plan.evaluation">
          <summary class="cursor-pointer font-medium text-primary">평가 질문 직접 추가</summary>
          <div v-if="unused.length" class="mt-3 space-y-2">
            <select v-model="exam" class="h-10 w-full max-w-full rounded-md border bg-card px-2" aria-label="평가할 사실">
              <option :value="undefined" disabled>학습에서 제외할 사실 선택</option>
              <option v-for="f in unused" :key="f.number" :value="f.number">#{{ f.number }} {{ f.statement }}</option>
            </select>
            <p v-if="reserved" class="rounded-md bg-muted/50 p-2">{{ reserved.sources[0].quote }}</p>
            <Input v-model="examText" aria-label="평가 질문" placeholder="예) 열람실은 주말에 몇 시에 여나요?" :maxlength="500" />
            <Button variant="outline" :disabled="!reserved || examText.trim().length < 3" @click="evaluate">평가용으로 저장</Button>
          </div>
          <p v-else class="mt-2">사용하지 않은 사실이 없습니다. 데이터에서 다른 원문과 평가 질문을 추가하거나 기존 분할을 확인하세요.</p>
        </details>
      </fieldset>

      <fieldset :disabled="!!busy" class="card min-w-0 space-y-3 p-5">
        <h4 class="font-semibold">2. 학습용 질문 초안을 만드세요</h4>
        <p v-if="facts.length > eligible.length">검증·평가·용도 미정인 자료와 겹치거나 질문 생성에서 제외한 문서에 연결된 사실 {{ facts.length - eligible.length }}개는 AI에 보내지 않습니다.</p>
        <p v-if="!eligible.length">학습용으로 쓸 수 있는 사실이 없습니다. 다른 사실을 확정하거나 분할을 확인하세요.</p>
        <p v-else-if="!selected.length">다른 질문이 더 필요하면 아래에서 사실을 선택하세요. 이미 질문이 있는 사실도 다시 선택할 수 있습니다.</p>
        <details v-if="eligible.length">
          <summary class="cursor-pointer font-medium text-primary">사실 {{ selected.length }} / {{ eligible.length }}개 선택 · 범위와 전송 내용 확인</summary>
          <div class="mt-3 space-y-2">
            <div class="flex flex-wrap gap-2">
              <Button variant="outline" size="sm" @click="selected = eligible.slice(0, 40).map(f => f.number)">앞에서 최대 40개</Button>
              <Button variant="outline" size="sm" @click="selected = []">선택 해제</Button>
            </div>
            <div class="max-h-72 space-y-2 overflow-auto">
              <label v-for="f in eligible" :key="f.number" class="flex items-start gap-2 p-1">
                <input v-model="selected" type="checkbox" :value="f.number" class="mt-1 accent-primary" :disabled="selected.length >= 40 && !selected.includes(f.number)" />
                <span><b>#{{ f.number }}</b> {{ f.statement }} {{ f.condition }} {{ f.effective }} {{ f.topic }}
                  <span class="block text-muted-foreground">{{ f.sources[0].quote }}</span>
                </span>
              </label>
            </div>
          </div>
        </details>
        <label class="flex flex-wrap items-center gap-2">사실 하나당 최대
          <select v-model="count" aria-label="사실당 질문 수" class="rounded-md border bg-card px-2 py-1">
            <option v-for="n in 4" :key="n" :value="n">{{ n }}개</option>
          </select>
          <span>총 최대 {{ selected.length * count }}개 · AI 요청 {{ calls }}회</span>
        </label>
        <p v-if="plan.model" class="text-muted-foreground">{{ plan.model }} ({{ plan.host }})에 선택한 사실, 조건, 업무명과 대표 인용을 보냅니다. {{ plan.provider === 'chatgpt' ? 'ChatGPT 구독 사용량을 씁니다.' : '외부 API는 비용이 발생할 수 있습니다.' }} 완료한 초안은 저장됩니다.</p>
        <Button v-else variant="outline" @click="openConnectionSettings">언어 모델 연결</Button>
        <Button :disabled="!canGenerate" @click="generate"><Sparkles />AI로 질문 만들기</Button>
      </fieldset>
    </template>

    <fieldset v-if="plan && rows.length" :disabled="!!busy" class="card min-w-0 space-y-4 p-5">
      <h4 class="font-semibold">3. 원문으로 답할 수 있는 질문만 고르세요</h4>
      <p>대상과 조건이 맞는지, 원문에 없는 이유나 결과를 묻지는 않는지 확인하세요. 선택한 질문은 수정할 수 있고 같은 사실을 뒷받침하는 출처는 모두 정답이 됩니다.</p>
      <label v-if="selectable.length" class="flex items-center gap-2">
        <input type="checkbox" class="accent-primary" :checked="chosen.length === Math.min(200, selectable.length)"
          @change="checked = chosen.length ? [] : selectable.slice(0, 200).map(q => q.id)" />
        {{ chosen.length ? '선택 해제' : '검토 가능한 질문 선택 (최대 200개)' }}
      </label>
      <div v-if="rows.length > selectable.length" class="space-y-2 text-warning-ink">
        <p>근거가 바뀌었거나 학습에서 제외된 질문 {{ rows.length - selectable.length }}개는 추가할 수 없습니다.</p>
        <Button variant="outline" size="sm" @click="discard(true)">사용할 수 없는 초안 삭제</Button>
      </div>
      <div v-for="group in groups" :key="group.number" class="space-y-3 border-t pt-4">
        <h5 class="font-semibold">사실 #{{ group.number }} · {{ group.fact?.statement ?? '근거 확인 필요' }}</h5>
        <div v-if="group.fact && !group.items.every(q => q.stale)" class="space-y-2 rounded-lg bg-muted/50 p-3">
          <p v-if="group.fact.condition || group.fact.effective">{{ group.fact.condition }} {{ group.fact.effective }}</p>
          <button v-for="(p, i) in group.fact.sources" :key="i" type="button" class="block w-full text-left hover:underline" @click="openSource(p)">
            <span class="mr-1 inline-flex items-center gap-1 font-medium text-primary"><BookOpen class="size-4" />원문 #{{ p.document_id }}</span>
            {{ p.quote }}
          </button>
        </div>
        <div v-for="q in group.items" :key="q.id" class="flex min-w-0 items-center gap-3">
          <input v-model="checked" :value="q.id" type="checkbox" :disabled="q.stale" :aria-label="'질문 선택 ' + q.id" class="size-4 shrink-0 accent-primary" />
          <textarea v-model="edits[q.id]" rows="2" :disabled="q.stale" :maxlength="500" :aria-label="'질문 수정 ' + q.id"
            class="w-full min-w-0 rounded-lg border bg-card p-2 focus-visible:ring-2 focus-visible:ring-primary disabled:opacity-60" />
          <span v-if="q.stale" class="shrink-0 text-warning-ink">제외</span>
        </div>
      </div>
      <div class="sticky bottom-0 flex flex-wrap items-center gap-2 border-t bg-card py-3">
        <Button :disabled="!valid || !!busy" @click="save">학습용 질문 {{ chosen.length }}개 추가</Button>
        <Button variant="outline" :disabled="!chosen.length" @click="discarding = !discarding">{{ discarding ? '취소' : '선택한 초안 삭제' }}</Button>
        <Button v-if="discarding" variant="outline" @click="discard()">초안 {{ chosen.length }}개 삭제 확인</Button>
        <span v-if="chosen.length && !valid" class="text-warning-ink">한 번에 200개까지, 질문은 3자 이상 입력하세요.</span>
      </div>
    </fieldset>
    <div v-if="plan" class="card space-y-3 p-5">
      <p v-if="error && rows.length" role="status" class="text-danger-ink">{{ error }}</p>
      <h4 class="font-semibold">{{ rows.length ? '4. ' : '' }}임베딩 모델 학습 준비</h4>
      <p>학습 {{ plan.train }}개 · 검증 {{ plan.dev }}개 · 평가 {{ plan.evaluation }}개</p>
      <p v-if="plan.dropped" class="text-warning-ink">분할이나 현재 근거를 확인해 질문 {{ plan.dropped }}개를 제외했습니다.</p>
      <p v-if="plan.leaks" class="text-warning-ink">근거가 겹치는 묶음이 {{ plan.leaks }}개 있습니다. 분할에서 확인하세요.</p>
      <p v-if="plan.train < 20">실제 학습에 쓸 질문이 {{ 20 - plan.train }}개 더 필요합니다. 초안을 검토해 추가하세요.</p>
      <p v-if="!plan.evaluation">학습 자료와 겹치지 않는 평가 질문이 필요합니다.</p>
      <p v-if="ready">기반 모델과 장치를 확인하고 학습을 시작하세요. 평가 질문은 많고 다양할수록 성능을 비교하기 좋습니다.</p>
      <div class="flex flex-wrap gap-2">
        <Button v-if="!busy" as-child :variant="ready ? 'default' : 'outline'">
          <RouterLink :to="{name:'retrieval-training',params:{datasetId},query:{prepare:1}}">{{ ready ? '학습 설정 확인' : '학습 조건 보기' }}<ArrowRight /></RouterLink>
        </Button>
        <Button as-child variant="outline"><RouterLink :to="{name:'retrieval-data',params:{datasetId},query:{view:'queries'}}">질문과 정답 보기</RouterLink></Button>
      </div>
    </div>
    <OriginalReader v-model:open="reader" :document-id="source?.document_id ?? null" :expected-version="source?.row_version"
      :highlight="source?.quote" :source-offset="source?.start" />
  </section>
</template>
