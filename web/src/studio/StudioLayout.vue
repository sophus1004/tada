<!--
  스튜디오의 틀: TADA와 따로 된 서비스(/studio/, 자기 탭). TADA 사이드바 · ⌘K 없이 자기 머리만 둔다.
    머리  작업 공간과 같은 메뉴: 스튜디오 표식 · TADA Studio · 길잡이(워크플로우 · 실행 기록 · 사람 확인 · 모델 · 키)
          · 로드된 버전(TADA와 같은 값) · LLM 연결 상태(누르면 TADA의 설정 › 시스템 모델을 새 탭으로) · TADA ↗(새 탭)
    본문  고른 화면(RouterView)
  모델 정보(버전 · 점수 · 파일 · 로드됨)는 TADA와 같은 API에서 읽는다.
-->
<script setup lang="ts">
import { ArrowUpRight } from '@lucide/vue'
import { computed, onMounted } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'

import { TADA_URL } from '@/system/apps'
import { openConnectionSettings } from '@/system/connections/connections'
import { fileSize } from '@/system/format'
import TadaLogo from '@/system/layout/TadaLogo.vue'
import StudioLogo from '@/system/layout/StudioLogo.vue'
import { loadedCount, loadedMemory, startLoadedPolling } from '@/system/models/loaded'
import { checkedOnce, isConnected, readiness } from '@/system/readiness'

// 길잡이 칸: 이름 · 갈 주소 · 이 칸이 켜지는 화면들
const TABS = [
  { label: '워크플로우', to: { name: 'studio-flows' }, names: ['studio-flows', 'studio-request', 'studio-flow'] },
  { label: '실행 기록', to: { name: 'studio-runs' }, names: ['studio-runs'] },
  { label: '사람 확인', to: { name: 'studio-review' }, names: ['studio-review'] },
  { label: '모델', to: { name: 'studio-models' }, names: ['studio-models'] },
  { label: '키', to: { name: 'studio-keys' }, names: ['studio-keys'] },
]

const route = useRoute()
const activeTab = computed(() => TABS.find((tab) => tab.names.includes(String(route.name)))?.label ?? null)
// 워크플로우는 LLM이 만들므로 LLM 연결이 있어야 만들 수 있다.
const usingChatGPT = computed(() => readiness.value?.models.some(m => m.role === 'llm' && m.provider === 'chatgpt'))
const isLlmOn = computed(() => isConnected('llm'))

onMounted(startLoadedPolling)
</script>

<template>
  <div class="flex min-h-screen flex-col" data-studio>
    <header
      class="sticky top-0 z-30 flex min-h-[52px] shrink-0 flex-wrap items-center gap-2 py-2 border-b border-(--studio-bar-border) bg-(--studio-bar) px-5 text-(--studio-bar-foreground)"
    >
      <RouterLink
        :to="{ name: 'studio-flows' }"
        class="flex items-center gap-[7px] whitespace-nowrap"
        aria-label="TADA Studio"
      >
        <StudioLogo class="size-6" />
        <span class="text-meta font-bold tracking-[0.02em] text-(--studio-bar-muted)">TADA</span>
        <b class="text-[16px] font-extrabold tracking-[-0.02em]">스튜디오</b>
      </RouterLink>

      <span class="ml-auto flex flex-wrap items-center gap-3.5">
        <RouterLink
          :to="{ name: 'studio-models' }"
          class="inline-flex items-center gap-1.5 text-meta whitespace-nowrap text-(--studio-bar-muted) hover:text-(--studio-bar-foreground)"
          data-studio-loaded
        >
          <span
            class="size-1.5 rounded-full"
            :class="loadedCount ? 'bg-success' : 'ring-[1.5px] ring-(--studio-bar-muted) ring-inset'"
          />
          로드된 버전 {{ loadedCount }}<template v-if="loadedMemory"> · {{ fileSize(loadedMemory) }}</template>
        </RouterLink>
        <button
          v-if="checkedOnce"
          type="button"
          class="inline-flex items-center gap-1.5 text-meta whitespace-nowrap text-(--studio-bar-muted) hover:text-(--studio-bar-foreground)"
          data-studio-llm
          @click="openConnectionSettings()"
        >
          <span
            class="size-1.5 rounded-full"
            :class="isLlmOn ? 'bg-success' : 'ring-[1.5px] ring-(--studio-bar-muted) ring-inset'"
          />
          {{ usingChatGPT ? 'ChatGPT 구독' : 'LLM' }} {{ isLlmOn ? '연결됨' : '미연결' }}<ArrowUpRight class="size-3" />
        </button>
        <a v-if="usingChatGPT" href="https://chatgpt.com/settings/usage" class="text-meta" target="_blank" rel="noreferrer">사용량 관리 ↗</a>
        <a
          :href="TADA_URL"
          target="_blank"
          rel="noopener"
          class="inline-flex h-7 items-center gap-1.5 rounded-md border border-(--studio-bar-line) px-2.5 text-ui font-semibold whitespace-nowrap transition-colors hover:bg-(--studio-bar-hover)"
          data-action="studio-tada"
        >
          <TadaLogo class="size-3.5" />TADA<ArrowUpRight class="size-3.5 text-(--studio-bar-muted)" />
        </a>
      </span>
    </header>
    <main class="@container mx-auto w-full max-w-[1400px] flex-1 px-6 py-5">
      <h1 class="work-title mb-3">스튜디오</h1>
      <nav class="work-tabs mb-5" aria-label="스튜디오">
        <RouterLink
          v-for="tab in TABS"
          :key="tab.label"
          :to="tab.to"
          :aria-current="activeTab === tab.label ? 'page' : undefined"
          :data-studio-tab="tab.label"
        >
          {{ tab.label }}
        </RouterLink>
      </nav>
      <RouterView />
    </main>
  </div>
</template>
