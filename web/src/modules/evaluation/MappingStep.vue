<!--
  평가 가져오기 3단계 '칸 맞추기': 가져올 것을 고르고 칸을 맞춘다. 원본이 train · test처럼 나뉘어 있어도 한 데이터로 가져온다.
    가져올 것  실행 기록(에이전트가 도구를 부른 대화 · 사람 판정 · 채점기 점수) · 대조할 학습 데이터(과제가 학습에 들었는지 볼 글)
               처음 열면 칸 이름으로 짐작한 값(POST /evaluation/mapping/suggest)을 채운다.
    칸         실행 기록은 메시지 칸이 꼭 있어야 한다. 나머지는 선택: 도구 정의 · 과제 글(없으면 첫 사용자 말) · 과제 번호(같은 번호를
               한 과제로) · 실행 번호(같은 번호의 줄을 한 실행으로 모아 평가자마다 판정) · 사람 판정 · 틀린 단계(메시지 번호, 1부터)
               · 실패 유형 · 평가자 · 까닭 · 채점기 점수(성공 확률 0~1, 0~100도 받음).
               학습 데이터는 글 칸이나 메시지 칸 가운데 하나.
    나머지     쓰지 않는 칸은 메타데이터(extra)로 들어간다.
    미리 보기  앞쪽 줄을 서버(importing.parse_run)와 같은 규칙으로 풀어 메시지 수 · 과제 · 판정 · 틀린 단계, 건너뛸 줄과 이유를 보인다.
  고른 칸은 v-model:mapping으로 화면에 돌려준다. [이전]은 back, [다음]은 next.
-->
<script setup lang="ts">
import { BookOpenText, CircleCheck, LoaderCircle, Route, type LucideIcon } from '@lucide/vue'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import { clip, fmt, showValue } from '@/system/format'
import { sourceColumns, sourceLines, sourceRows, type LoadedSource } from '@/system/sources/source'
import { Badge } from '@/system/ui/badge'
import { Button } from '@/system/ui/button'
import { NativeSelect } from '@/system/ui/native-select'

import { suggestMapping } from '@/modules/evaluation/api'
import type { FieldMapping, ImportKind } from '@/modules/evaluation/types'

const props = defineProps<{
  source: LoadedSource
}>()

const emit = defineEmits<{
  back: []
  next: []
}>()

const mapping = defineModel<FieldMapping>('mapping', { required: true })

// 가져올 것: 이름 · 아이콘 · 대표 칸 · 쓰는 곳
const KINDS: { key: ImportKind; name: string; icon: LucideIcon; columns: string[]; example: string }[] = [
  { key: 'runs', name: '실행 기록', icon: Route, columns: ['messages', 'tools', 'outcome'], example: '에이전트 실행 · 사람 판정 · 채점기 점수' },
  { key: 'reference', name: '대조할 학습 데이터', icon: BookOpenText, columns: ['text', 'messages'], example: '과제가 학습에 들었는지 대조' },
]

type ColumnKey = Exclude<keyof FieldMapping, 'kind'>

interface FieldRow {
  key: ColumnKey
  name: string
  required: boolean
  note?: string
}

const FIELDS: Record<ImportKind, FieldRow[]> = {
  runs: [
    { key: 'messages', name: '메시지 칸', required: true },
    { key: 'tools', name: '도구 칸', required: false, note: '선택 · 도구 정의' },
    { key: 'task', name: '과제 칸', required: false, note: '선택 · 없으면 첫 사용자 말' },
    { key: 'task_key', name: '과제 번호 칸', required: false, note: '선택 · 같은 번호는 한 과제' },
    { key: 'run_key', name: '실행 번호 칸', required: false, note: '선택 · 같은 번호는 한 실행 · 평가자마다 판정' },
    { key: 'outcome', name: '사람 판정 칸', required: false, note: '선택 · 성공 · 실패 · 1 · 0' },
    { key: 'failed_step', name: '틀린 단계 칸', required: false, note: '선택 · 메시지 번호, 1부터' },
    { key: 'failure', name: '실패 유형 칸', required: false, note: '선택 · 모르는 말은 그 밖' },
    { key: 'rater', name: '평가자 칸', required: false, note: '선택' },
    { key: 'reason', name: '까닭 칸', required: false, note: '선택' },
    { key: 'judge_score', name: '채점기 점수 칸', required: false, note: '선택 · 성공 확률 0~1' },
  ],
  reference: [
    { key: 'text', name: '글 칸', required: false, note: '글이나 메시지 가운데 하나' },
    { key: 'messages', name: '메시지 칸', required: false, note: '첫 사용자 말을 글로' },
  ],
}

const COLUMN_KEYS: ColumnKey[] = [
  'messages',
  'tools',
  'task',
  'task_key',
  'run_key',
  'outcome',
  'failed_step',
  'failure',
  'rater',
  'reason',
  'judge_score',
  'text',
]

// 예시 · 미리 보기 글을 줄이는 글자 수
const SAMPLE_LENGTH = 40
const PREVIEW_LENGTH = 70

// 백엔드(importing.py)와 같은 판정 낱말 · 건너뛰는 이유
const SUCCESS_WORDS = new Set(['success', 'succeeded', 'pass', 'passed', '1', '1.0', 'true', 'yes', 'y', 'o', '성공', '예', '맞음', '통과'])
const FAIL_WORDS = new Set(['fail', 'failed', 'failure', '0', '0.0', 'false', 'no', 'n', 'x', '실패', '아니오', '틀림', '오답'])
const SKIP = { empty: '빈 실행', notList: '대화 목록이 아님', emptyText: '빈 글' }

interface MappedRow {
  line: number
  messages: number
  task: string
  outcome: string
  step: string
  skip: string | null
}

const suggested = ref<FieldMapping | null>(null)
const isSuggesting = ref(false)
let suggestController: AbortController | null = null

const columns = computed(() => sourceColumns(props.source))
const rows = computed(() => sourceRows(props.source))

const missing = computed(() => {
  const value = mapping.value
  if (value.kind === 'reference') return value.text || value.messages ? [] : ['글 칸 · 메시지 칸']
  return value.messages ? [] : ['메시지 칸']
})
const isReady = computed(() => missing.value.length === 0)

const extraColumns = computed(() => {
  const used = new Set(COLUMN_KEYS.map((key) => mapping.value[key]).filter((name): name is string => Boolean(name)))
  return columns.value.filter((column) => !used.has(column))
})

const mappedRows = computed<MappedRow[]>(() => {
  if (!isReady.value) return []
  const lines = sourceLines(props.source)
  return rows.value.map((row, index) => mapRow(row, lines[index]))
})
const skippedCount = computed(() => mappedRows.value.filter((row) => row.skip !== null).length)

function text(value: unknown): string {
  return showValue(value).trim()
}

/** 메시지 칸을 목록으로. 글이면 JSON으로 읽는다. 읽을 수 없으면 건너뛰는 이유. */
function messagesOf(cell: unknown): Record<string, unknown>[] | string {
  if (cell === null || cell === undefined || cell === '') return []
  let items: unknown = cell
  if (typeof cell === 'string') {
    try {
      items = JSON.parse(cell)
    } catch {
      return SKIP.notList
    }
  }
  if (!Array.isArray(items) || !items.every((item) => typeof item === 'object' && item !== null)) return SKIP.notList
  return items as Record<string, unknown>[]
}

function firstUser(messages: Record<string, unknown>[]): string {
  const found = messages.find((message) => ['user', 'human'].includes(String(message.role ?? message.from ?? '').toLowerCase()))
  return found ? text(found.content ?? found.value) : ''
}

function outcomeOf(cell: unknown): string {
  const word = text(cell).toLowerCase()
  if (!word) return ''
  if (SUCCESS_WORDS.has(word)) return '성공'
  if (FAIL_WORDS.has(word)) return '실패'
  return `? ${clip(word, 8)}`
}

/** 서버(importing.parse_run)와 같은 규칙으로 한 줄을 미리 보기 한 줄로. */
function mapRow(row: Record<string, unknown>, line: number): MappedRow {
  const value = mapping.value
  const skipped = (skip: string): MappedRow => ({ line, messages: 0, task: '', outcome: '', step: '', skip })
  if (value.kind === 'reference') {
    const messages = value.messages ? messagesOf(row[value.messages]) : []
    const body = value.text ? text(row[value.text]) : typeof messages === 'string' ? '' : firstUser(messages)
    if (!body) return skipped(SKIP.emptyText)
    return { line, messages: typeof messages === 'string' ? 0 : messages.length, task: body, outcome: '', step: '', skip: null }
  }
  const messages = messagesOf(row[value.messages!])
  if (typeof messages === 'string') return skipped(messages)
  if (!messages.length) return skipped(SKIP.empty)
  const task = value.task ? text(row[value.task]) : firstUser(messages)
  return {
    line,
    messages: messages.length,
    task,
    outcome: value.outcome ? outcomeOf(row[value.outcome]) : '',
    step: value.failed_step ? text(row[value.failed_step]) : '',
    skip: null,
  }
}

function setKind(kind: ImportKind): void {
  mapping.value = { ...mapping.value, kind }
}

function setColumn(key: ColumnKey, value: string | null | undefined): void {
  mapping.value = { ...mapping.value, [key]: value || null }
}

/** 칸의 첫 값(비지 않은 것)을 짧게. 예시로 보인다. */
function sample(column: string | null): string {
  if (!column) return ''
  for (const row of rows.value) {
    const value = text(row[column])
    if (value) return clip(value, SAMPLE_LENGTH)
  }
  return ''
}

/** 칸 이름으로 짐작한 값을 받아 채운다(아직 아무것도 고르지 않았을 때만 부른다). */
async function suggest(): Promise<void> {
  const controller = new AbortController()
  suggestController = controller
  isSuggesting.value = true
  try {
    const result = await suggestMapping({ columns: columns.value })
    if (controller.signal.aborted) return
    suggested.value = result
    mapping.value = result
  } catch {
    // 짐작은 돕는 일일 뿐이다. 실패하면 사용자가 직접 고른다.
  } finally {
    if (suggestController === controller) isSuggesting.value = false
  }
}

onMounted(() => {
  // 시트나 구성을 바꾸면 칸이 바뀔 수 있으므로 원본에 없는 칸은 지운다.
  const known = (column: string | null) => (column !== null && columns.value.includes(column) ? column : null)
  const value = mapping.value
  mapping.value = { ...value, ...Object.fromEntries(COLUMN_KEYS.map((key) => [key, known(value[key])])) } as FieldMapping
  const isUntouched = COLUMN_KEYS.every((key) => !mapping.value[key])
  if (isUntouched) void suggest()
})

onBeforeUnmount(() => suggestController?.abort())

const ROW = 'grid items-center gap-x-4 gap-y-1.5 px-4 py-3 sm:grid-cols-[132px_minmax(0,260px)_minmax(0,1fr)]'
const LABEL = 'flex items-center gap-2 text-ui font-[550]'
</script>

<template>
  <section class="card" aria-label="가져올 것">
    <div class="flex h-11 items-center gap-2 border-b px-4">
      <h2 class="text-body font-semibold">가져올 것</h2>
      <span class="ml-auto flex items-center gap-2 text-ui text-muted-foreground">
        <LoaderCircle v-if="isSuggesting" class="size-4 animate-spin" aria-label="짐작하는 중" />
        {{ mapping.kind === 'runs' ? '시험지 · 채점' : '1 시험지 · 학습 데이터와 겹친 과제' }}
      </span>
    </div>
    <div class="grid grid-cols-1 gap-2 px-4 pt-3 pb-3.5 sm:grid-cols-2">
      <button
        v-for="kind in KINDS"
        :key="kind.key"
        type="button"
        class="grid content-start gap-[7px] rounded-[10px] border bg-card p-2.5 text-left transition-shadow"
        :class="mapping.kind === kind.key ? 'border-primary shadow-[0_0_0_3px_color-mix(in_oklab,var(--primary)_18%,transparent)]' : 'hover:border-border-strong'"
        :aria-pressed="mapping.kind === kind.key"
        :data-kind="kind.key"
        @click="setKind(kind.key)"
      >
        <span class="flex items-center gap-1.5 text-[13.5px] font-[650]">
          <component :is="kind.icon" class="size-[15px]" :class="mapping.kind === kind.key ? 'text-primary' : 'text-muted-foreground'" />
          {{ kind.name }}
          <CircleCheck v-if="mapping.kind === kind.key" class="ml-auto size-[15px] text-primary" />
          <Badge v-else-if="suggested?.kind === kind.key" class="ml-auto h-[18px] px-1 text-[10.5px] text-muted-foreground">추천</Badge>
        </span>
        <span class="flex flex-wrap gap-[3px]">
          <span v-for="column in kind.columns" :key="column" class="rounded-[5px] bg-muted px-[5px] font-mono text-[11px] text-muted-foreground">{{ column }}</span>
        </span>
        <span class="text-[11.5px] text-muted-foreground">{{ kind.example }}</span>
      </button>
    </div>
  </section>

  <section class="card" aria-label="칸 맞추기">
    <div class="flex h-11 items-center gap-2 border-b px-4">
      <h2 class="text-body font-semibold">칸 맞추기</h2>
      <span class="ml-auto text-ui text-muted-foreground">원본 칸 {{ columns.length }}</span>
    </div>
    <div class="divide-y">
      <div v-for="field in FIELDS[mapping.kind]" :key="field.key" :class="ROW" :data-field="field.key">
        <label :for="`map-${field.key}`" :class="LABEL">
          {{ field.name }}
          <span class="text-meta font-medium" :class="field.required && !mapping[field.key] ? 'text-danger-ink' : 'text-subtle-foreground'">
            {{ field.required ? '필수' : field.note }}
          </span>
        </label>
        <NativeSelect :id="`map-${field.key}`" class="font-mono" :model-value="mapping[field.key] ?? null" @update:model-value="setColumn(field.key, $event)">
          <option :value="null">{{ field.required ? '고르기' : '없음' }}</option>
          <option v-for="column in columns" :key="column" :value="column">{{ column }}</option>
        </NativeSelect>
        <span class="truncate text-ui text-muted-foreground">{{ sample(mapping[field.key] ?? null) ? `예: ${sample(mapping[field.key] ?? null)}` : '' }}</span>
      </div>
      <div class="grid items-start gap-x-4 gap-y-1.5 px-4 py-3 sm:grid-cols-[132px_minmax(0,1fr)]">
        <span class="text-ui font-[550] sm:leading-6">나머지 칸 → 메타데이터</span>
        <span class="flex min-w-0 flex-wrap items-center gap-1.5">
          <Badge v-for="column in extraColumns" :key="column" class="font-mono">{{ column }}</Badge>
          <span v-if="extraColumns.length === 0" class="text-ui leading-6 text-subtle-foreground">없음</span>
        </span>
      </div>
    </div>
  </section>

  <section class="card overflow-hidden" aria-label="가져온 뒤 미리보기">
    <div class="flex h-11 items-center gap-2.5 border-b px-4">
      <h2 class="text-body font-semibold">가져온 뒤 미리보기</h2>
      <span class="text-ui text-muted-foreground">앞 {{ rows.length }}줄</span>
      <span v-if="isReady" class="ml-auto text-ui" :class="skippedCount ? 'font-semibold text-warning-ink' : 'text-subtle-foreground'">
        건너뜀 {{ fmt(skippedCount) }}
      </span>
    </div>
    <div v-if="isReady" class="max-h-[440px] overflow-auto">
      <table class="w-full min-w-[640px] table-fixed border-separate border-spacing-0 text-ui">
        <colgroup>
          <col class="w-14" />
          <col class="w-16" />
          <col />
          <template v-if="mapping.kind === 'runs'">
            <col class="w-20" />
            <col class="w-20" />
          </template>
        </colgroup>
        <thead>
          <tr>
            <th
              v-for="(head, index) in mapping.kind === 'runs' ? ['줄', '메시지', '과제', '판정', '틀린 단계'] : ['줄', '메시지', '글']"
              :key="head"
              scope="col"
              class="sticky top-0 z-[1] h-9 border-b bg-[color-mix(in_oklab,var(--muted)_72%,var(--card))] px-2.5 text-meta font-semibold whitespace-nowrap text-muted-foreground"
              :class="index < 2 ? 'text-right' : 'text-left'"
            >
              {{ head }}
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in mappedRows" :key="row.line" class="group" :class="{ 'bg-muted/40': row.skip }">
            <td class="h-10 border-b px-2.5 text-right font-mono text-meta text-subtle-foreground group-last:border-b-0">{{ row.line }}</td>
            <td class="h-10 border-b px-2.5 text-right group-last:border-b-0">{{ row.skip ? '' : row.messages || '—' }}</td>
            <td v-if="row.skip" :colspan="mapping.kind === 'runs' ? 3 : 1" class="h-10 border-b px-2.5 group-last:border-b-0">
              <span class="inline-flex items-center gap-1.5 font-semibold text-warning-ink">건너뜀 <span class="font-normal text-muted-foreground">· {{ row.skip }}</span></span>
            </td>
            <template v-else>
              <td class="h-10 border-b px-2.5 group-last:border-b-0">
                <div v-if="row.task" class="truncate" :title="row.task">{{ clip(row.task, PREVIEW_LENGTH) }}</div>
                <span v-else class="text-subtle-foreground">(과제 글 없음)</span>
              </td>
              <template v-if="mapping.kind === 'runs'">
                <td class="h-10 border-b px-2.5 group-last:border-b-0" :class="row.outcome === '실패' ? 'font-semibold text-danger-ink' : row.outcome === '성공' ? 'font-semibold text-success-ink' : 'text-subtle-foreground'">
                  {{ row.outcome || '—' }}
                </td>
                <td class="h-10 border-b px-2.5 font-mono group-last:border-b-0">{{ row.step || '—' }}</td>
              </template>
            </template>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-else class="flex h-24 items-center justify-center gap-2 text-ui text-subtle-foreground">{{ missing.join(' · ') }} 고르기</div>
  </section>

  <div class="flex items-center gap-3">
    <Button type="button" variant="outline" @click="emit('back')">이전</Button>
    <span v-if="missing.length" class="ml-auto text-ui text-muted-foreground">빠짐 · {{ missing.join(' · ') }}</span>
    <Button type="button" :class="{ 'ml-auto': !missing.length }" :disabled="!isReady" @click="emit('next')">다음</Button>
  </div>
</template>
