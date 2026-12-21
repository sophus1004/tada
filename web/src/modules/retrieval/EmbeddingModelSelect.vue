<!-- target_model은 기본 임베딩 서버에 보낼 모델명이다. 빈 값은 기본 연결을 계속 따라간다. -->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'

import { listConnections } from '@/system/api'
import { readiness, unreachable } from '@/system/readiness'
import type { ConnectionRead } from '@/system/types'
import { Input } from '@/system/ui/input'
import { NativeSelect } from '@/system/ui/native-select'

const props = defineProps<{ modelValue: string; field: string; disabled?: boolean }>()
const emit = defineEmits<{ 'update:modelValue': [value: string] }>()
const active = computed(() => readiness.value?.models.find((model) => model.role === 'embedding'))
const rows = ref<ConnectionRead[]>([])
const editing = ref(false)
const draft = ref('')
const listFailed = ref(false)

// 한 연결뿐이면 이미 받아 둔 상태로 충분하다. 다른 서버의 이름을 기본 서버에 보내지 않는다.
watch(
  [() => active.value?.count, () => active.value?.base_url, () => active.value?.model],
  async ([count], _, onCleanup) => {
    rows.value = []
    listFailed.value = false
    if (!count || count < 2) return
    const controller = new AbortController()
    onCleanup(() => controller.abort())
    try {
      const all = await listConnections(controller.signal)
      if (!controller.signal.aborted) rows.value = all.filter((row) => row.role === 'embedding' && !row.is_default)
    } catch {
      if (!controller.signal.aborted) listFailed.value = true
    }
  },
  { immediate: true },
)

const names = computed(() => {
  const result = new Set<string>()
  for (const row of rows.value) {
    if (
      active.value?.base_url &&
      row.base_url === active.value.base_url &&
      row.model &&
      row.check?.ok &&
      row.model !== active.value.model
    )
      result.add(row.model)
  }
  if (props.modelValue) result.add(props.modelValue)
  return [...result]
})
const defaultLabel = computed(() => {
  const current = active.value
  if (!current) return unreachable.value ? '연결 상태 확인 실패' : '임베딩 확인 중…'
  if (current.state === 'off') return '연결된 임베딩 없음'
  const name = current.model || current.embedded || current.name || '임베딩'
  const state = { ok: '기본', verifying: '확인 중', loading: '로드 중', failed: '연결 실패' }[current.state]
  return name + ' · ' + state
})
const choice = computed(() => (editing.value ? 'manual' : props.modelValue ? 'name:' + props.modelValue : 'default'))
function pick(value?: string | null) {
  if (!value) return
  editing.value = value === 'manual'
  if (editing.value) {
    draft.value = props.modelValue
    return
  }
  const name = value === 'default' ? '' : value.slice('name:'.length)
  if (name !== props.modelValue) emit('update:modelValue', name)
}
function commit() {
  if (!editing.value) return
  const name = draft.value.trim()
  editing.value = false
  if (name !== props.modelValue) emit('update:modelValue', name)
}
watch(
  () => props.modelValue,
  () => {
    editing.value = false
  },
)
</script>

<template>
  <div class="w-full min-w-0 space-y-1">
    <NativeSelect
      :model-value="choice"
      :data-field="field"
      aria-label="임베딩 모델"
      :disabled="disabled"
      :title="modelValue || defaultLabel"
      @update:model-value="pick"
    >
      <option value="default">{{ defaultLabel }}</option>
      <option v-for="name in names" :key="name" :value="'name:' + name">{{ name }} · 지정</option>
      <option value="manual">모델명 직접 입력</option>
    </NativeSelect>
    <Input
      v-if="editing"
      v-model="draft"
      aria-label="기본 임베딩 서버의 모델명"
      placeholder="기본 서버에서 지원하는 모델명"
      :disabled="disabled"
      maxlength="200"
      class="font-mono"
      @change="commit"
      @keydown.enter.prevent="commit"
    />
    <div class="text-meta leading-5 text-muted-foreground">
      <span v-if="listFailed" class="text-warning-ink">추가 모델 목록을 불러오지 못했습니다. </span>
      <span v-if="active?.state === 'failed' || active?.state === 'off' || unreachable" class="text-warning-ink"
        >임베딩 연결을 확인하세요.
      </span>
      <span v-else-if="editing || modelValue">기본 임베딩 서버에서 이 이름으로 요청합니다. </span>
      <span v-else>뜻 분석과 오답 찾기에 사용합니다. </span>
      <RouterLink
        v-if="active?.state !== 'ok' || (active?.count ?? 0) > 1"
        to="/settings/models"
        class="font-medium text-primary underline"
        >시스템 모델 설정</RouterLink
      >
    </div>
  </div>
</template>
