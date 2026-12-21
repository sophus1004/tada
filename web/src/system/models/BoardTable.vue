<!--
  리더보드 표(데이터셋 화면, 분류는 모델 모드의 버전 탭): 같은 데이터로 학습한 버전들을 지표 순서대로 한 줄씩 세운다.
    위      데이터 · 최근(학습 n · 평가 n · 버전 n · 모든 버전이 같은 설정) · [베이스 모델](둘 이상일 때) · 이어 학습 [모두 | 접기](있을 때) · [열] · [견주기]
    칸      # · Model(베이스 모델 #버전 / 둘째 줄에 설정 값: 자동과 다른 값 · 이어 학습이면 부모 버전과 다른 값은 진하게) ·
            지표(모듈이 정한 이름, 머리를 눌러 정렬) · Time · Memory([열]에서 켬, 기본은 곁 패널에서만 봄)
            놓인 칸이 40rem보다 좁으면(오른쪽 패널 · 에이전트 창을 함께 열 때) 정렬한 지표 하나만 보인다(Model 칸이 남게).
    기준 줄 버전이 아닌 비교 점수(모듈이 줌, 예: 검색의 '베이스' = 베이스 모델을 학습 없이 잰 점수). 흐리게 · 순위 없음 ·
            고를 수 없음 · 견주기 · 권함에 들지 않음. 베이스 모델을 거르면 그 모델의 줄만
    아래    다른 데이터로 학습한 버전 묶음(누르면 그 데이터의 순위표)
  판정이나 베이스 모델로 묶지 않는다. 다 학습하지 못한 버전(실패 · 멈춤 · 학습 중)은 순위 없이 맨 아래. 줄을 누르면 pick.
  [견주기]를 누르면 고르기 칸이 나오고 줄을 누르면 고른다(다 학습한 버전 둘까지). 둘을 고르고 [견주기]를 다시 누르면 compare.
-->
<script setup lang="ts">
import { ArrowDown, ArrowUp, Check, ChevronRight, ChevronsUpDown, Database, GitCompareArrows, Settings2 } from '@lucide/vue'
import { useElementSize } from '@vueuse/core'
import { computed, ref } from 'vue'

import { dateTimeText, fileSize, fmt } from '@/system/format'
import { remPx } from '@/system/layout/rem'
import {
  boardColumns,
  boardRows,
  type BoardSort,
  commonSettings,
  type DataGroup,
  settingParts,
  shortBase,
  valueOf,
} from '@/system/models/board'
import { isActive } from '@/system/models/graph'
import { scoreText, secondsText } from '@/system/models/words'
import type { BoardValueRead, GraphVersionRead } from '@/system/types'

// 버전이 아닌 기준 줄 하나: 열쇠 · 베이스 모델 이름 · 표시(예: '베이스') · 둘째 줄 · 지표
export interface BoardReferenceRow {
  key: string
  name: string
  tag: string
  line: string
  board: BoardValueRead[]
}
import { Button } from '@/system/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from '@/system/ui/dropdown-menu'
import { NativeSelect } from '@/system/ui/native-select'
import { Segmented } from '@/system/ui/segmented'

const props = defineProps<{
  group: DataGroup
  // 이 데이터셋의 데이터 묶음들(가장 최근부터)
  groups: DataGroup[]
  // 모든 버전(부모 버전을 찾는다, 다른 데이터셋의 판일 수도 있다)
  byId: Map<number, GraphVersionRead>
  picked: number | null
  // 견주기를 할 수 있는지(모듈이 견주기를 줄 때) · 고르는 중인지 · 고른 버전들
  canCompare: boolean
  comparing: boolean
  chosen: number[]
  // 버전이 아닌 기준 줄(같은 데이터의 것만 넘긴다)
  referenceRows?: BoardReferenceRow[]
}>()

const sort = defineModel<BoardSort>('sort', { required: true })
const fold = defineModel<boolean>('fold', { required: true })
// 켠 열: time · memory
const extras = defineModel<string[]>('extras', { required: true })
// 보는 베이스 모델(null이면 모두)
const base = defineModel<string | null>('base', { required: true })

const emit = defineEmits<{
  pick: [id: number]
  group: [key: string]
  // 견주기: 고르기 시작 · 그만, 줄 고르기, 고른 둘 견주기
  comparing: [on: boolean]
  choose: [id: number]
  compare: []
}>()

// 한 번에 견주는 버전 수
const COMPARE_COUNT = 2

// [열]에서 켜는 열: 열쇠 · 머리 이름
const EXTRA_COLUMNS = [
  { key: 'time', label: 'Time' },
  { key: 'memory', label: 'Memory' },
]

// 지표 · 켠 열의 폭
const VALUE_WIDTH = '84px'

const FOLD_OPTIONS = [
  { value: 'all', label: '모두' },
  { value: 'fold', label: '접기' },
]

// 놓인 칸이 이보다 좁으면(rem) 정렬한 지표 하나만 보인다
const NARROW_REM = 40

const section = ref<HTMLElement | null>(null)
const { width } = useElementSize(section)
const isNarrow = computed(() => width.value > 0 && width.value < NARROW_REM * remPx())
const allColumns = computed(() => boardColumns(props.group.versions))
const columns = computed(() =>
  isNarrow.value ? allColumns.value.filter((column) => column === sort.value.column).slice(0, 1) : allColumns.value,
)
const bases = computed(() => [...new Set(props.group.versions.map((version) => version.base_model))].sort())
const shownGroup = computed<DataGroup>(() =>
  base.value === null ? props.group : { ...props.group, versions: props.group.versions.filter((version) => version.base_model === base.value) },
)
const rows = computed(() => boardRows(shownGroup.value, sort.value, fold.value))
const references = computed(() => (props.referenceRows ?? []).filter((row) => base.value === null || row.name === base.value))

function referenceValue(row: BoardReferenceRow, column: string): string {
  const value = row.board.find((item) => item.name === column)?.value
  return value === undefined ? '—' : scoreText(value)
}
const hasContinued = computed(() => {
  const ids = new Set(props.group.versions.map((version) => version.id))
  return props.group.versions.some((version) => version.parent_id !== null && ids.has(version.parent_id))
})
const shownExtras = computed(() => (isNarrow.value ? [] : EXTRA_COLUMNS.filter((column) => extras.value.includes(column.key))))
const gridColumns = computed(() =>
  [
    ...(props.comparing ? ['18px'] : []),
    '32px',
    'minmax(0,1fr)',
    ...columns.value.map(() => VALUE_WIDTH),
    ...shownExtras.value.map(() => VALUE_WIDTH),
  ].join(' '),
)
const latest = computed(() => props.group.versions[props.group.versions.length - 1] ?? null)
const common = computed(() => commonSettings(props.group.versions))
const others = computed(() => props.groups.filter((group) => group.key !== props.group.key))

const foldValue = computed({
  get: () => (fold.value ? 'fold' : 'all'),
  set: (value: string) => {
    fold.value = value === 'fold'
  },
})

function groupTitle(group: DataGroup): string {
  return group.key === props.groups[0]?.key ? '데이터 · 최근' : `데이터 · ${dateTimeText(new Date(group.first).toISOString())}`
}

function onRow(version: GraphVersionRead): void {
  if (!props.comparing) {
    emit('pick', version.id)
    return
  }
  if (version.status === 'done') emit('choose', version.id)
}

function toggleSort(column: string): void {
  sort.value = sort.value.column === column ? { column, dir: sort.value.dir === 'desc' ? 'asc' : 'desc' } : { column, dir: 'desc' }
}

function toggleExtra(key: string): void {
  extras.value = extras.value.includes(key) ? extras.value.filter((item) => item !== key) : [...extras.value, key]
}

function parentOf(version: GraphVersionRead): GraphVersionRead | null {
  return version.parent_id !== null ? props.byId.get(version.parent_id) ?? null : null
}

function parentText(version: GraphVersionRead): string {
  const parent = parentOf(version)
  if (!parent) return ''
  return `${parent.dataset_id === version.dataset_id ? '' : `${parent.dataset_name} `}#${parent.number}에서 이어`
}

// 다 학습하지 못한 버전의 표시
function statusTag(version: GraphVersionRead): { text: string; tone: 'danger' | 'muted' | 'accent' } | null {
  if (version.status === 'failed') return { text: '실패', tone: 'danger' }
  if (version.status === 'stopped') return { text: '멈춤', tone: 'muted' }
  if (isActive(version)) return { text: '학습 중', tone: 'accent' }
  return null
}

function valueText(version: GraphVersionRead, column: string): string {
  const value = valueOf(version, column)
  return value === null ? '—' : scoreText(value)
}

function extraText(version: GraphVersionRead, key: string): string {
  if (key === 'time') return secondsText(version.seconds) || '—'
  return version.peak_bytes ? fileSize(version.peak_bytes) : '—'
}

function foldedText(folded: GraphVersionRead[]): string {
  const scores = folded.flatMap((version) => (version.score !== null && version.status === 'done' ? [version.score] : []))
  return [`이어 학습 ${folded.length}`, scores.length ? scoreText(Math.max(...scores)) : ''].filter(Boolean).join(' · ')
}
</script>

<template>
  <section ref="section" class="card overflow-clip" data-board>
    <div class="flex flex-wrap items-center gap-x-3 gap-y-2 border-b px-[18px] py-2.5" data-board-toolbar>
      <span class="grid size-7 shrink-0 place-items-center rounded-md bg-muted text-muted-foreground"><Database class="size-3.5" /></span>
      <span class="grid min-w-0">
        <b class="text-ui font-semibold">{{ groupTitle(group) }}</b>
        <span class="truncate text-meta text-muted-foreground">
          {{ [latest ? `학습 ${fmt(latest.train_count)} · 평가 ${fmt(latest.eval_count)}` : '', `버전 ${fmt(group.versions.length)}`, common ? `모두 같음: ${common}` : ''].filter(Boolean).join(' · ') }}
        </span>
      </span>
      <span class="ml-auto flex flex-wrap items-center gap-2">
        <NativeSelect v-if="bases.length > 1" v-model="base" class="w-44" aria-label="베이스 모델">
          <option :value="null">베이스 모델 전체</option>
          <option v-for="name in bases" :key="name" :value="name">{{ shortBase(name) }}</option>
        </NativeSelect>
        <span v-if="hasContinued" class="flex items-center gap-1.5 text-meta text-muted-foreground">
          이어 학습<Segmented v-model="foldValue" :options="FOLD_OPTIONS" label="이어 학습 접기" />
        </span>
        <DropdownMenu>
          <DropdownMenuTrigger as-child>
            <Button variant="outline" size="sm" data-action="board-columns"><Settings2 />열<span v-if="extras.length" class="tabular-nums">{{ extras.length }}</span></Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" class="min-w-40">
            <DropdownMenuLabel>더 보일 열</DropdownMenuLabel>
            <DropdownMenuItem v-for="column in EXTRA_COLUMNS" :key="column.key" :data-extra="column.key" @select.prevent="toggleExtra(column.key)">
              <Check class="size-3.5" :class="extras.includes(column.key) ? 'text-primary' : 'invisible'" />{{ column.label }}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
        <template v-if="canCompare && comparing">
          <span class="text-ui font-semibold text-accent-foreground tabular-nums">고른 버전 {{ chosen.length }} / {{ COMPARE_COUNT }}</span>
          <Button variant="quiet" size="sm" data-action="board-compare-cancel" @click="emit('comparing', false)">취소</Button>
          <Button size="sm" :disabled="chosen.length !== COMPARE_COUNT" data-action="board-compare-run" @click="emit('compare')"><GitCompareArrows />견주기</Button>
        </template>
        <Button v-else-if="canCompare" variant="outline" size="sm" data-action="board-compare" @click="emit('comparing', true)"><GitCompareArrows />견주기</Button>
      </span>
    </div>

    <div
      class="grid items-center gap-x-3 border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-[18px] text-meta font-semibold text-muted-foreground"
      :style="{ gridTemplateColumns: gridColumns, height: '30px' }"
    >
      <span v-if="comparing" />
      <span class="text-right">#</span><span>Model</span>
      <button
        v-for="column in columns"
        :key="column"
        type="button"
        class="inline-flex items-center justify-end gap-0.5 hover:text-foreground"
        :class="{ 'text-foreground': sort.column === column }"
        :aria-label="`${column} 정렬`"
        :data-sort="column"
        @click="toggleSort(column)"
      >
        {{ column }}
        <ArrowDown v-if="sort.column === column && sort.dir === 'desc'" class="size-3 text-primary" :stroke-width="2.5" />
        <ArrowUp v-else-if="sort.column === column" class="size-3 text-primary" :stroke-width="2.5" />
        <ChevronsUpDown v-else class="size-3 text-subtle-foreground" />
      </button>
      <span v-for="column in shownExtras" :key="column.key" class="text-right">{{ column.label }}</span>
    </div>

    <button
      v-for="row in rows"
      :key="row.version.id"
      type="button"
      class="grid w-full items-center gap-x-3 border-b px-[18px] text-left text-ui transition-colors hover:bg-muted/50"
      :class="
        chosen.includes(row.version.id)
          ? 'bg-accent/45'
          : row.version.id === picked && !comparing ? 'bg-accent/70 shadow-[inset_3px_0_0_var(--primary)]' : ''
      "
      :style="{ gridTemplateColumns: gridColumns, minHeight: '48px' }"
      :data-board-row="row.version.number"
      @click="onRow(row.version)"
    >
      <span v-if="comparing" class="flex items-center">
        <span
          class="grid size-[15px] place-items-center rounded-[4px]"
          :class="
            chosen.includes(row.version.id)
              ? 'bg-primary text-primary-foreground'
              : row.version.status === 'done' ? 'border border-border-strong bg-card' : 'border border-border bg-muted'
          "
        ><Check v-if="chosen.includes(row.version.id)" class="size-3" :stroke-width="3" /></span>
      </span>
      <span class="text-right tabular-nums text-muted-foreground">{{ row.rank ?? '—' }}</span>
      <span class="grid min-w-0 gap-0.5 py-1.5">
        <span class="flex min-w-0 items-center gap-1.5">
          <b class="truncate font-semibold" :title="row.version.base_model">{{ shortBase(row.version.base_model) }}</b>
          <span class="text-meta tabular-nums text-muted-foreground">#{{ row.version.number }}</span>
          <span
            v-if="statusTag(row.version)"
            class="inline-flex h-[18px] shrink-0 items-center rounded-[5px] px-1.5 text-[11px] font-semibold"
            :class="{
              'text-danger-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--danger)_50%,transparent)]': statusTag(row.version)?.tone === 'danger',
              'bg-muted text-muted-foreground': statusTag(row.version)?.tone === 'muted',
              'bg-accent text-accent-foreground': statusTag(row.version)?.tone === 'accent',
            }"
          >{{ statusTag(row.version)?.text }}</span>
        </span>
        <span class="truncate text-meta text-muted-foreground">
          <template v-if="parentOf(row.version)"><span class="text-foreground">{{ parentText(row.version) }}</span> · </template>
          <template v-for="(part, index) in settingParts(row.version, parentOf(row.version))" :key="part.text">
            <span v-if="index > 0"> · </span><span :class="{ 'text-foreground': part.strong }">{{ part.text }}</span>
          </template>
          <template v-if="row.folded.length"> · <span class="font-semibold text-accent-foreground">{{ foldedText(row.folded) }}</span></template>
        </span>
      </span>
      <span
        v-for="column in columns"
        :key="column"
        class="text-right tabular-nums"
        :class="valueOf(row.version, column) === null ? 'text-subtle-foreground' : sort.column === column ? 'font-semibold' : ''"
      >{{ valueText(row.version, column) }}</span>
      <span v-for="column in shownExtras" :key="column.key" class="text-right text-meta tabular-nums text-muted-foreground">{{ extraText(row.version, column.key) }}</span>
    </button>
    <div v-if="rows.length === 0" class="px-[18px] py-5 text-center text-ui text-muted-foreground">맞는 버전 없음</div>
    <div
      v-for="row in references"
      :key="row.key"
      class="grid w-full items-center gap-x-3 border-b px-[18px] text-left text-ui text-muted-foreground"
      :style="{ gridTemplateColumns: gridColumns, minHeight: '48px' }"
      :data-board-reference="row.key"
    >
      <span v-if="comparing" />
      <span class="text-right tabular-nums text-subtle-foreground">—</span>
      <span class="grid min-w-0 gap-0.5 py-1.5">
        <span class="flex min-w-0 items-center gap-1.5">
          <b class="truncate font-semibold" :title="row.name">{{ shortBase(row.name) }}</b>
          <span class="inline-flex h-[18px] shrink-0 items-center rounded-[5px] px-1.5 text-[11px] font-semibold shadow-[inset_0_0_0_1px_var(--border-strong)]">{{ row.tag }}</span>
        </span>
        <span class="truncate text-meta">{{ row.line }}</span>
      </span>
      <span v-for="column in columns" :key="column" class="text-right tabular-nums">{{ referenceValue(row, column) }}</span>
      <span v-for="column in shownExtras" :key="column.key" class="text-right text-meta text-subtle-foreground">—</span>
    </div>

    <button
      v-for="other in others"
      :key="other.key"
      type="button"
      class="flex w-full items-center gap-2 border-b bg-[color-mix(in_oklab,var(--muted)_45%,var(--card))] px-[18px] text-left text-meta text-muted-foreground last:border-b-0 hover:text-foreground"
      style="height: 38px"
      :data-board-group="other.key"
      @click="emit('group', other.key)"
    >
      <Database class="size-3.5 shrink-0" />
      <span class="font-semibold">{{ groupTitle(other) }}</span>
      <span class="truncate">{{ [`버전 ${fmt(other.versions.length)}`, other.best !== null ? `1위 ${scoreText(other.best)}` : ''].filter(Boolean).join(' · ') }}</span>
      <ChevronRight class="ml-auto size-3.5 shrink-0" />
    </button>
  </section>
</template>
