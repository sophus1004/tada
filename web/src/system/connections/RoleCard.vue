<!--
  설정 › 시스템 모델의 역할 카드 하나(임베딩 · 판정 모델 · LLM).
    머리   아이콘 · 역할 · [+ 더하기]
    줄     ★ · 이름 · 크기(가격 · 모델) · 상태 · 장치(키) · 버튼
  내장 모델은 늘 보인다: 받기 → 로드할 곳 고르기 → 로드(EmbeddedRow). LLM은 내장이 없고 추천 셋에 키만 넣는다(PresetRow).
  등록한 모델은 줄을 누르면 그 아래에 고치기 칸이 펼쳐지고, [+ 더하기]는 맨 아래에 새로 등록할 칸을 연다(한 번에 하나만).
  ★는 그 역할의 기본이다(따로 고르지 않은 곳이 모두 쓴다). 아직 쓸 모델이 없으면 첫 줄에 ★를 보인다(받으면 기본이 될 자리).
  놓인 칸이 46rem보다 좁으면 크기 칸을 뺀다.
-->
<script setup lang="ts">
import { ChevronDown, Plus } from '@lucide/vue'
import { computed, ref } from 'vue'

import { setDefaultConnection } from '@/system/api'
import ChatGPTPlan from '@/system/connections/ChatGPTPlan.vue'
import ConnectionForm from '@/system/connections/ConnectionForm.vue'
import {
  checkLine,
  LLM_PRESETS,
  presetOf,
  providerName,
  ROW_GRID,
  type RoleInfo,
  type RowTone,
} from '@/system/connections/connections'
import EmbeddedRow from '@/system/connections/EmbeddedRow.vue'
import PresetRow from '@/system/connections/PresetRow.vue'
import StarButton from '@/system/connections/StarButton.vue'
import StatusWord from '@/system/connections/StatusWord.vue'
import { errorMessage } from '@/system/http'
import SourceTag from '@/system/pages/SourceTag.vue'
import type { ConnectionRead, EmbeddedRowRead } from '@/system/types'
import { Button } from '@/system/ui/button'

const props = defineProps<{
  info: RoleInfo
  // 이 역할의 연결들(로드해 둔 내장 모델 · 등록한 차례). 읽는 중이면 null
  rows: ConnectionRead[] | null
  // 이 역할의 내장 모델들
  embedded: EmbeddedRowRead[]
}>()

const emit = defineEmits<{
  // 받기 · 로드 · 등록 · 고치기 · 지우기 · 기본 고르기를 했다. 목록과 상태를 다시 읽게 한다.
  changed: []
}>()

// 펼친 줄: 등록 번호 · 'new'(새로 등록) · null(닫힘)
const openKey = ref<number | 'new' | null>(null)
const failure = ref<string | null>(null)
const isStarring = ref(false)

// 등록한 모델(로드해 둔 내장 모델은 내장 줄이 보인다)
const saved = computed(() => (props.rows ?? []).filter((row) => row.id !== null))
// 아직 등록하지 않은 추천 LLM
const presets = computed(() =>
  props.info.llm
    ? LLM_PRESETS.filter((preset) => !saved.value.some((row) => presetOf(row)?.model === preset.model))
    : [],
)
const hasDefault = computed(() => (props.rows ?? []).some((row) => row.is_default))

function isDefaultEmbedded(row: EmbeddedRowRead, index: number): boolean {
  const connection = props.rows?.find((item) => item.embedded === row.name)
  return connection?.is_default ?? (!hasDefault.value && index === 0)
}

function status(row: ConnectionRead): { tone: RowTone; word: string; rest: string } {
  if (!row.check) return { tone: 'off', word: '확인 전', rest: '' }
  const line = checkLine(row.check, row.model)
  return { tone: row.check.ok ? 'good' : 'bad', word: line.word, rest: line.rest }
}

// 줄의 네 번째 칸: 등록한 키의 앞뒤 글자, 없으면 확인한 값이나 까닭
function detail(row: ConnectionRead): string {
  return row.api_key_hint ?? status(row).rest
}

function toggle(key: number | 'new'): void {
  openKey.value = openKey.value === key ? null : key
}

async function star(id: number | null): Promise<void> {
  if (isStarring.value) return
  isStarring.value = true
  failure.value = null
  try {
    await setDefaultConnection(props.info.role, id)
    emit('changed')
  } catch (error) {
    failure.value = errorMessage(error)
  } finally {
    isStarring.value = false
  }
}

function onSaved(connection: ConnectionRead): void {
  // 새로 등록했으면 그 줄을 펼친 채로 둔다(결과를 바로 본다).
  openKey.value = connection.id
  emit('changed')
}

function onDeleted(): void {
  openKey.value = null
  emit('changed')
}
</script>

<template>
  <section class="card @container overflow-hidden" :aria-label="info.name" :data-role="info.role">
    <div class="flex min-h-11 items-center gap-2.5 border-b px-4 py-2">
      <component :is="info.icon" class="size-4 text-muted-foreground" />
      <h2 class="text-body font-semibold">{{ info.name }}</h2>
      <Button
        type="button"
        variant="quiet"
        size="xs"
        class="ml-auto"
        :disabled="!rows"
        data-action="add"
        @click="toggle('new')"
      >
        <Plus />더하기
      </Button>
    </div>

    <ChatGPTPlan v-if="info.llm && rows" :rows="rows" @changed="emit('changed')" />
    <div v-if="failure" class="border-b px-4 py-2 text-ui text-danger-ink">{{ failure }}</div>

    <div v-if="!rows" class="px-4 py-3 text-ui text-muted-foreground">불러오는 중</div>

    <ul v-else class="divide-y">
      <EmbeddedRow
        v-for="(row, index) in embedded"
        :key="row.key"
        :row="row"
        :is-default="isDefaultEmbedded(row, index)"
        @changed="emit('changed')"
        @star="star(null)"
      />
      <li v-for="row in saved" :key="row.id ?? 0" :data-connection="row.id">
        <div
          :class="[ROW_GRID, { 'bg-muted/40': openKey === row.id, 'cursor-pointer transition-colors hover:bg-muted/50': row.provider !== 'chatgpt' }]"
          @click="row.provider !== 'chatgpt' && toggle(row.id ?? 0)"
        >
          <StarButton :on="row.is_default" :disabled="row.is_default || isStarring" @pick="star(row.id)" />
          <span class="flex min-w-0 items-center gap-2">
            <b class="truncate font-semibold" :title="row.name">{{ row.name }}</b>
            <SourceTag v-if="row.provider" :label="providerName(row.provider)" :embedded="false" />
          </span>
          <span
            v-if="presetOf(row)"
            class="text-muted-foreground tabular-nums @max-[46rem]:hidden"
            title="100만 토큰 입력 · 출력"
          >
            {{ presetOf(row)?.price }}
          </span>
          <span v-else class="truncate font-mono text-meta text-muted-foreground @max-[46rem]:hidden" :title="row.model ?? ''">
            {{ row.model ?? '자동' }}
          </span>
          <StatusWord :tone="status(row).tone" :word="status(row).word" />
          <span class="truncate font-mono text-meta text-muted-foreground" :title="detail(row)">{{ detail(row) }}</span>
          <span class="flex justify-end pr-1">
            <ChevronDown
              v-if="row.provider !== 'chatgpt'"
              class="size-4 text-subtle-foreground transition-transform"
              :class="{ 'rotate-180': openKey === row.id }"
            />
          </span>
        </div>
        <ConnectionForm
          v-if="openKey === row.id"
          class="border-t"
          :info="info"
          :initial="row"
          @saved="onSaved"
          @deleted="onDeleted"
          @close="openKey = null"
        />
      </li>
      <PresetRow
        v-for="(preset, index) in presets"
        :key="preset.model"
        :preset="preset"
        :is-default="!hasDefault && index === 0"
        @changed="emit('changed')"
      />
      <li v-if="openKey === 'new'">
        <ConnectionForm :info="info" :initial="null" @saved="onSaved" @close="openKey = null" />
      </li>
    </ul>
  </section>
</template>

<style scoped>
/* 좁은 카드에서도 모델명과 연결 상태를 위에, 키 입력과 작업 버튼을 아래에 둔다. */
@container (width < 35rem) {
  section :deep(.connection-row) {
    grid-template-columns: 1.75rem minmax(0, 1fr) auto;
    gap: 0.5rem;
    padding-block: 0.75rem;
  }
  section :deep(.connection-row > :nth-child(5)) {
    grid-column: span 2;
  }
}
</style>
