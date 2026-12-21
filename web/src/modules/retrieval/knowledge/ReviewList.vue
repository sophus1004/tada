<!-- 원문은 읽기 창에서 열고, 검토 목록과 필터는 계속 유지한다. -->
<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { Undo2 } from '@lucide/vue'
import { errorMessage } from '@/system/http'
import { Button } from '@/system/ui/button'
import { Input } from '@/system/ui/input'
import { knowledgeApi, actionName, stateName, relationName, type Review, type Decision, type Kind, type State } from './api'
import ReviewItem from './ReviewItem.vue'

const props = defineProps<{ datasetId: number; runId: number }>()
const api = knowledgeApi(props.datasetId)
const route = useRoute()
const router = useRouter()
const kind = computed<Kind>(() => route.query.kind === 'topic' ? 'topic' : 'fact')
const state = computed<State>(() => Object.hasOwn(stateName,String(route.query.state)) ? route.query.state as State : 'all')
const offset = computed(() => {
  const page = Number(route.query.page)
  return page > 0 && Number.isSafeInteger(page * 50) && Number.isInteger(page) ? (page-1)*50 : 0
})
const selection = computed(() => Number(route.query.item) || undefined)
const search = ref('')
const q = ref('')
const data = ref<Review>()
const busy = ref(false)
const loading = ref(false)
const error = ref('')
const reload = ref(0)
const message = ref('')
const detail = ref<HTMLElement>()
const list = ref<HTMLElement>()
const current = computed(() => data.value?.selected)
const history = computed(() => data.value?.history ?? [])
const filters = computed(() => (Object.keys(stateName) as State[]).filter(key => key === 'all' || data.value?.counts[key] || key === state.value))

function move(tab: Kind, filter: State = 'all', start = 0, item?: number, push = false) {
  const query = { run: props.runId, kind: tab, state: filter, page: start / 50 + 1, item }
  if (tab !== kind.value) search.value = q.value = ''
  if (push) void router.push({ query })
  else void router.replace({ query })
}
function select(item: {kind: Kind; number: number}) {
  move(item.kind, 'all', 0, item.number, true)
}
function find() {
  q.value = search.value.trim()
  move(kind.value,state.value)
}
watch([kind, state, offset, selection, q, reload], async ([tab, filter, start, number, text], prev, onCleanup) => {
  const controller = new AbortController()
  onCleanup(() => controller.abort())
  error.value = ''
  loading.value = true
  try {
    const result = await api.read(props.runId, {kind: tab, state: filter, q: text, offset: start, number}, controller.signal)
    if (controller.signal.aborted) return
    data.value = result
    if (start && start >= result.total) move(tab,filter,Math.floor(Math.max(0,result.total-1)/50)*50)
    await nextTick()
    if (number && number !== prev[3]) {
      detail.value?.focus({preventScroll: true})
      if (detail.value && !list.value?.offsetWidth) detail.value.scrollIntoView({block:'start'})
    } else if (start !== prev[2] || tab !== prev[0] || filter !== prev[1]) {
      if (list.value) list.value.scrollTop = 0
    }
  } catch (e) {
    if (!controller.signal.aborted) error.value = errorMessage(e)
  } finally {
    if (!controller.signal.aborted) loading.value = false
  }
}, {immediate:true})
async function decide(decision: Decision) {
  if (!data.value || busy.value || loading.value) return
  error.value = message.value = ''
  busy.value = true
  try {
    await api.decide(props.runId, data.value.version, decision)
    message.value = decision.action === 'undo' ? '최근 결정을 되돌렸습니다.' : '#' + decision.number + ' · ' + actionName[decision.action] + ' 완료'
    if (selection.value && state.value !== 'all') move(kind.value,state.value,offset.value)
    reload.value++
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <div class="@container space-y-3" :aria-busy="loading || busy">
    <div v-if="data" class="flex flex-wrap items-center gap-2">
      <Button v-for="(name, key) in { fact:'핵심 사실',topic:'업무별 안내' }" :key="key" variant="outline" :aria-pressed="kind === key"
        :class="kind === key && 'border-primary bg-accent text-primary'" @click="move(key)">{{ name }} {{ data.kinds[key] || 0 }}</Button>
      <span v-if="data.counts.conflict" class="font-semibold text-warning-ink">충돌한 사실 {{ data.counts.conflict }}개</span>
      <span v-if="data.kinds[kind]" class="text-muted-foreground">{{ data.counts.approved || 0 }}개 확정</span>
      <span class="ml-auto text-meta text-primary" role="status">{{ message }}</span>
      <Button v-if="history.length && history[0].action !== 'undo'" size="sm" variant="outline" :disabled="loading || busy" @click="decide({action:'undo'})"><Undo2 />최근 결정 취소</Button>
    </div>
    <p v-if="data?.kinds.fact" class="text-muted-foreground">
      <template v-if="kind === 'topic'">각 문장이 근거와 맞는지 확인하세요. 수정에서 순서를 바꾸고 제외한 문장을 뺄 수 있습니다.</template>
      <template v-else-if="data.counts.conflict">먼저 충돌한 사실을 원문과 비교하세요. 결정하기 어려운 내용은 보류하고 다른 사실부터 확인해도 됩니다.</template>
      <template v-else-if="data.counts.draft || data.counts.held">확실한 사실은 확정하세요. 보류한 내용은 검토 상태에서 다시 찾을 수 있습니다.</template>
      <template v-else-if="data.counts.stale">근거가 바뀐 사실이 있습니다. 다시 정리에서 현재 문서를 확인하세요.</template>
      <template v-else>사실 검토가 끝났습니다. <button class="font-semibold text-primary hover:underline" @click="move('topic')">업무별 안내 확인하기</button></template>
    </p>
    <div v-if="error" role="alert" class="text-danger-ink">{{ error }} <Button variant="outline" size="sm" @click="reload++">새로 고침</Button></div>
    <p v-if="!data && loading">검토 내용을 불러오고 있습니다.</p>
    <div v-if="data && !data.kinds.fact" class="card p-6">확인 가능한 사실이 없습니다. 다른 문서 범위나 모델로 다시 정리하세요.</div>
    <div v-else-if="data" class="card grid min-w-0 @min-[740px]:grid-cols-[minmax(16rem,36%)_minmax(0,1fr)]">
      <div class="min-w-0 @min-[740px]:border-r" :class="!!selection && !!current && '@max-[740px]:hidden'">
        <form class="flex flex-wrap gap-2 border-b p-3" @submit.prevent="find">
          <Input v-model="search" class="min-w-28 flex-1" type="search" maxlength="200" aria-label="검토 내용 검색" :placeholder="kind === 'fact' ? '핵심 사실 검색' : '안내 제목 검색'" @search="find" />
          <Button variant="outline" type="submit">찾기</Button>
          <select class="w-full rounded-md border bg-card px-2 py-1.5" :value="state" aria-label="검토 상태" @change="move(kind,($event.target as HTMLSelectElement).value as State)">
            <option v-for="key in filters" :key="key" :value="key">{{ stateName[key] }} {{ key === 'all' ? data.kinds[kind] : data.counts[key] || 0 }}</option>
          </select>
        </form>
        <div ref="list" class="max-h-[60vh] divide-y overflow-y-auto">
          <button v-for="row in data.rows" :key="row.number" class="block w-full space-y-1 p-3 text-left hover:bg-muted" :class="current?.number === row.number && 'bg-accent'"
            :aria-current="current?.number === row.number" @click="move(kind,state,offset,row.number)">
            <span class="flex flex-wrap items-center gap-2 text-meta text-muted-foreground">
              <b :class="row.conflicts.length ? 'text-warning-ink' : 'text-primary'">#{{ row.number }} {{ stateName[row.state] }}</b>
              <span v-if="row.conflicts.length" class="text-warning-ink">충돌</span>
              <span v-else-if="row.relations.length">{{ row.relations.map(key => key === 'conflict' ? '검토한 충돌' : relationName[key]).join(' · ') }}</span>
              <span class="ml-auto">{{ kind === 'fact' ? '근거' : '사실' }} {{ row.count }}</span>
            </span>
            <span class="line-clamp-2 break-words leading-relaxed">{{ row.text }}</span>
          </button>
          <p v-if="!data.rows.length" class="p-4 text-muted-foreground">조건에 맞는 항목이 없습니다.</p>
        </div>
        <div v-if="data.total > 50" class="flex items-center justify-between border-t p-3">
          <Button size="sm" variant="outline" :disabled="!offset" @click="move(kind,state,offset-50)">이전</Button>
          {{ offset/50+1 }} / {{ Math.ceil(data.total/50) }}
          <Button size="sm" variant="outline" :disabled="offset+50 >= data.total" @click="move(kind,state,offset+50)">다음</Button>
        </div>
      </div>
      <div ref="detail" class="min-w-0 scroll-mt-16 p-5 outline-none" tabindex="-1" :class="!selection && '@max-[740px]:hidden'">
        <Button v-if="selection" class="mb-3 @min-[740px]:hidden" size="sm" variant="outline" @click="move(kind,state,offset)">목록으로</Button>
        <ReviewItem v-if="current" :key="current.number + '-' + data.version" :item="current" :busy="busy || loading" @select="select" @decide="decide" />
        <p v-else class="text-muted-foreground">{{ selection ? '이 항목은 더 이상 볼 수 없습니다.' : '다른 검색어나 상태를 선택하세요.' }}</p>
      </div>
    </div>
    <details v-if="history.length" class="card p-4">
      <summary class="cursor-pointer font-semibold">검토 기록 {{ history.length }}건</summary>
      <p v-for="event in history" :key="event.version" class="mt-2 break-words">
        {{ new Date(event.at).toLocaleString('ko-KR') }} · #{{ event.number }} {{ actionName[event.action] }} {{ event.reason }}
      </p>
    </details>
  </div>
</template>
