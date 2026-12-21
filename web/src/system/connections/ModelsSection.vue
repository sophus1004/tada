<!--
  설정 › 시스템 모델: 임베딩 · 판정 모델 · LLM의 역할 카드 셋(RoleCard).
  내장 모델은 처음부터 줄이 있고 [받기] → 로드할 곳 고르기 → [로드]다. LLM은 추천 셋에 키를 넣거나 [더하기]로 등록한다.
  GET /api/v1/connections와 /models/builtin을 읽고, 무엇이든 바꾸면 다시 읽고 상태(/readyz)도 다시 묻는다
  (홈 · 사이드바 · 진단의 잠긴 줄이 바로 바뀐다). 받거나 로드 중이면 1.5초마다 다시 읽는다. 다시 실행할 필요 없다.
-->
<script setup lang="ts">
import { TriangleAlert } from '@lucide/vue'
import { onMounted, onUnmounted, ref } from 'vue'

import { listConnections, listEmbeddedModels } from '@/system/api'
import { ROLES } from '@/system/connections/connections'
import RoleCard from '@/system/connections/RoleCard.vue'
import { errorMessage } from '@/system/http'
import { startLoadedPolling } from '@/system/models/loaded'
import { refreshReadiness } from '@/system/readiness'
import type { ConnectionRead, ConnectionRole, EmbeddedRowRead } from '@/system/types'
import { Button } from '@/system/ui/button'

// 받거나 로드 중일 때 다시 읽는 간격(밀리초)
const BUSY_POLL_MS = 1500
// 곧 바뀔 상태
const BUSY_STATES = ['downloading', 'starting', 'loading']

const connections = ref<ConnectionRead[] | null>(null)
const embedded = ref<EmbeddedRowRead[]>([])
const loadError = ref<string | null>(null)
const isLoading = ref(false)

let timer: ReturnType<typeof setTimeout> | undefined
let wasBusy = false

function rowsOf(role: ConnectionRole): ConnectionRead[] | null {
  return connections.value ? connections.value.filter((row) => row.role === role) : null
}

function embeddedOf(role: ConnectionRole): EmbeddedRowRead[] {
  return embedded.value.filter((row) => row.role === role)
}

async function load(): Promise<void> {
  if (isLoading.value) return
  isLoading.value = true
  clearTimeout(timer)
  try {
    const [rows, models] = await Promise.all([listConnections(), listEmbeddedModels()])
    connections.value = rows
    embedded.value = models
    loadError.value = null
  } catch (error) {
    loadError.value = errorMessage(error)
  } finally {
    isLoading.value = false
  }
  const isBusy = embedded.value.some((row) => BUSY_STATES.includes(row.state))
  if (isBusy) timer = setTimeout(() => void load(), BUSY_POLL_MS)
  // 다 받거나 로드되면 홈 · 사이드바의 상태도 바로 바뀌게 한다.
  if (wasBusy && !isBusy) void refreshReadiness()
  wasBusy = isBusy
}

async function onChanged(): Promise<void> {
  await load()
  void refreshReadiness()
}

onMounted(() => {
  startLoadedPolling()
  void load()
})
onUnmounted(() => clearTimeout(timer))
</script>

<template>
  <div class="space-y-4" data-section="models">
    <div v-if="loadError" class="card flex items-center gap-2 px-4 py-3 text-ui">
      <TriangleAlert class="size-4 text-danger" />
      <span class="font-semibold text-danger-ink">오류</span>
      <span class="min-w-0 flex-1 truncate text-muted-foreground">{{ loadError }}</span>
      <Button type="button" variant="outline" size="sm" @click="load">다시 불러오기</Button>
    </div>

    <details class="card px-4 py-3 text-ui">
      <summary class="cursor-pointer font-semibold">에이전트가 내 자료를 언제 사용하나요?</summary>
      <p class="mt-2 leading-relaxed">
        모델을 연결하면 작업 계획에서 사용할 수 있습니다. 데이터셋에서 실행을 시작하기 전에 자동으로 처리할 범위와
        승인이 필요한 단계를 확인하세요. 승인 요청은 건너뛸 수 있습니다.
      </p>
      <p class="mt-2 leading-relaxed">
        외부 모델을 사용하는 작업은 필요한 자료를 해당 서버로 전송합니다. ChatGPT 구독은 아래 LLM의 사용량 관리에서
        한도와 크레딧 설정을 확인하세요. API 키로 연결했다면 제공사에서 비용을 확인하세요.
      </p>
    </details>

    <RoleCard
      v-for="info in ROLES"
      :key="info.role"
      :info="info"
      :rows="rowsOf(info.role)"
      :embedded="embeddedOf(info.role)"
      @changed="onChanged"
    />
  </div>
</template>
