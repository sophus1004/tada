<!-- 선택한 사실과 관련 원문을 나란히 확인한 뒤 검토 결정을 명시적으로 저장한다. -->
<script setup lang="ts">
import { ArrowUp, X } from '@lucide/vue'
import { computed, ref } from 'vue'
import { Button } from '@/system/ui/button'
import { Input } from '@/system/ui/input'
import OriginalReader from '@/modules/retrieval/data/OriginalReader.vue'
import Citations from './Citations.vue'
import { actionName, relationName, stateName, type Action, type Decision, type Proof, type Review, type Summary } from './api'

const props = defineProps<{ item: NonNullable<Review['selected']>; busy: boolean }>()
const emit = defineEmits<{ select: [item: Summary]; decide: [decision: Decision] }>()
const topic = computed(() => props.item.kind === 'topic')
const action = ref<Action>()
const reason = ref('')
const title = ref(props.item.text)
const members = ref([...(props.item.content.members ?? [])])
const source = ref<Proof>()
const readerOpen = ref(false)
const canApprove = computed(() => !props.item.conflicts.length && props.item.state !== 'approved'
  && !props.item.related.some(i => topic.value && i.state !== 'approved'))
function start(next: Action) {
  action.value = next
  title.value = props.item.text
  members.value = [...(props.item.content.members ?? [])]
  reason.value = ''
}
function moveUp(index: number) {
  const [member] = members.value.splice(index, 1)
  members.value.splice(index - 1, 0, member)
}
function read(proof: Proof) {
  source.value = proof
  readerOpen.value = true
}
function save() {
  if (!action.value) return
  emit('decide', {
    action: action.value, number: props.item.number, reason: reason.value,
    ...(action.value === 'edit' ? { text: title.value, members: topic.value ? members.value : undefined } : {}),
  })
}
</script>
<template>
  <article class="space-y-4 break-words">
    <div>
      <p class="text-meta font-semibold text-primary">{{ topic ? '업무별 안내' : '핵심 사실' }} #{{ item.number }} · {{ stateName[item.state] }}</p>
      <h3 class="mt-1 text-title font-semibold leading-relaxed">{{ item.text }}</h3>
      <p v-if="item.content.condition" class="mt-1">적용 조건 · {{ item.content.condition }}</p>
      <p v-if="item.content.effective">시행 시점 · {{ item.content.effective }}</p>
    </div>
    <p v-if="item.state === 'stale'" class="text-warning-ink">원문이 바뀌었거나 삭제됐습니다. 다시 정리해 근거를 확인하세요.</p>
    <p v-else-if="item.conflicts.length" class="rounded-md bg-muted px-3 py-2 text-warning-ink">같은 조건에서 내용이 다릅니다. 두 원문을 비교하고, 판단하기 어려우면 보류하세요.</p>
    <p v-else-if="topic && !canApprove && item.state !== 'approved'" class="text-warning-ink">아래 사실을 먼저 확정하세요. 제외할 내용은 수정에서 빼면 됩니다.</p>
    <template v-if="!topic">
      <p v-for="(why,i) in item.content.merged" :key="i" class="text-muted-foreground">AI가 같은 뜻으로 묶은 이유 · {{ why }}</p>
      <Citations :proofs="item.proofs" @read="read" />
    </template>
    <section v-for="other in item.related" :key="other.number" class="space-y-3 border-t pt-3">
      <p v-for="(link,i) in item.content.links?.filter(l => l.number === other.number)" :key="i" class="text-muted-foreground">
        <b class="text-foreground">{{ relationName[link.kind] }}{{ link.kind === 'revision' ? (link.older ? ' 후' : ' 전') : '' }}</b> · 판단 근거 · {{ link.reason }}
      </p>
      <button type="button" class="block text-left font-semibold hover:underline" @click="emit('select', other)">
        <span class="text-primary">#{{ other.number }} · {{ stateName[other.state] }} ↗</span> {{ other.text }}
      </button>
      <Citations :proofs="other.proofs" @read="read" />
    </section>
    <div v-if="item.topics.length" class="flex flex-wrap gap-2">
      <button v-for="row in item.topics" :key="row.number" class="text-left text-primary hover:underline" @click="emit('select',row)">업무별 안내 · {{ row.text }} ↗</button>
    </div>
    <details v-if="item.questions.length" class="rounded-lg border p-3">
      <summary class="cursor-pointer font-medium">근거 문서에 연결된 질문 · 판정 {{ item.questions.length }}{{ item.questions.length === 25 ? '개까지' : '개' }}</summary>
      <p class="my-2 text-meta text-muted-foreground">기존 문서 판정입니다. 정답과 오답이 함께 입력된 판정 충돌은 질문을 열어 별도로 해결하세요.</p>
      <RouterLink v-for="q in item.questions" :key="q.id + '-' + q.document_id" class="block border-t py-2 hover:underline"
        :to="{ name: 'retrieval-data', query: { view: 'queries', open: q.id } }">
        <b :class="q.conflict ? 'text-warning-ink' : 'text-primary'">문서 #{{ q.document_id }} · {{ q.conflict ? '판정 충돌' : q.grade ? '정답 ' + q.grade : '오답' }}</b> {{ q.text }}
      </RouterLink>
    </details>
    <div v-if="!action" class="flex flex-wrap gap-2 border-t pt-4">
      <template v-if="item.state !== 'stale'">
        <Button v-if="canApprove" :disabled="busy" @click="emit('decide',{ action: 'approve', number: item.number })">확정</Button>
        <template v-if="item.conflicts.length">
          <Button @click="start('choose')">이 내용 채택</Button>
          <Button variant="outline" @click="start('separate')">조건별로 분리</Button>
        </template>
        <Button v-if="item.state !== 'held'" variant="outline" :disabled="busy" @click="emit('decide',{ action: 'hold', number: item.number })">보류</Button>
        <Button v-if="item.state !== 'rejected'" variant="outline" @click="start('reject')">제외</Button>
      </template>
      <Button v-if="topic || item.state !== 'stale'" variant="outline" @click="start('edit')">수정</Button>
    </div>
    <form v-else class="space-y-3 rounded-lg border bg-muted/50 p-3" @submit.prevent="save">
      <b>{{ actionName[action] }}</b>
      <p v-if="action === 'choose'">이 사실을 확정하고 충돌하는 {{ item.conflicts.map(n => '#' + n).join(', ') }} 항목을 제외합니다.</p>
      <p v-if="action === 'separate'">충돌을 조건 차이로 바꾸고 양쪽 사실을 검토 전으로 돌립니다. 각 조건을 구체적으로 적어 주세요.</p>
      <p v-if="action === 'reject'">이 검토본에서 제외합니다. 원문은 유지됩니다.</p>
      <template v-if="action === 'edit'">
        <textarea v-model.trim="title" required maxlength="500" rows="2" class="w-full rounded-md border bg-card p-2" :aria-label="topic ? '안내 제목' : '핵심 사실 문장'" />
        <div v-for="(n,i) in members" :key="n" class="flex items-center gap-2">
          <span class="mr-auto">#{{ n }} {{ item.related.find(r => r.number === n)?.text }}</span>
          <Button type="button" size="icon-sm" variant="outline" :disabled="i === 0" :aria-label="n + '번 위로'" @click="moveUp(i)"><ArrowUp /></Button>
          <Button type="button" size="icon-sm" variant="outline" :disabled="members.length < 2" :aria-label="n + '번 빼기'" @click="members.splice(i,1)"><X /></Button>
        </div>
        <Button v-for="other in item.related.filter(r => topic && !members.includes(r.number))" :key="other.number" type="button" variant="outline" @click="members.push(other.number)">#{{ other.number }} 다시 포함</Button>
        <p class="text-muted-foreground">수정한 내용은 다시 검토해야 합니다. 연결된 안내도 함께 확인하세요.</p>
      </template>
      <Input v-model="reason" maxlength="500" aria-label="판단 이유" :placeholder="action === 'reject' ? '판단 이유 (선택)' : '판단 이유를 적어 주세요'" />
      <div class="flex gap-2">
        <Button type="submit" :disabled="busy || (action !== 'reject' && !reason.trim()) || !title.trim()">결정 저장</Button>
        <Button type="button" variant="outline" @click="action = undefined">취소</Button>
      </div>
    </form>
    <OriginalReader v-model:open="readerOpen" :document-id="source?.document_id ?? null" :expected-version="source?.row_version"
      :source-offset="source?.start" :highlight="source?.quote" />
  </article>
</template>
