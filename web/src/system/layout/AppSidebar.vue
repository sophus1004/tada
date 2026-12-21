<!--
  왼쪽 사이드바: 로고 줄(TADA · [스튜디오 ↗]) · 작업 공간 · 검색 · 홈 · 모델(로드한 버전 수, 초록) · 작업 기록(확인 안 한 실패 수) · 모듈 ·
  아래쪽 설정 줄(톱니 + 상태 점 · 문제가 있으면 짧은 상태 낱말, 누르면 #/settings)과 테마 버튼.
  스튜디오는 TADA와 따로 된 서비스라 메뉴 줄이 아니라 로고 줄의 버튼이고, 누르면 새 탭으로 스튜디오 페이지(/studio/)를 연다.
  접힌 사이드바(rail)에서는 로고 줄에 자리가 없어 아래쪽 줄의 표식 버튼으로 연다.
  유형별 바로가기는 각 모듈의 요약 목록을 공유하고 현재 유형의 데이터셋만 펼친다.
  창이 73.75rem(기본 글꼴에서 1180px) 이하면 아이콘 줄(rail)로 접힌다(system/layout/rail.ts). 폭은 15.5rem · 접으면 3.75rem이고,
  0.2초 동안 부드럽게 바뀐다(동작 줄이기 설정이면 바로).
-->
<script setup lang="ts">
import {
  ArrowUpRight,
  Box,
  Database,
  LayoutDashboard,
  History,
  House,
  Monitor,
  Plus,
  Moon,
  Search,
  Settings,
  Sun,
  type LucideIcon,
} from '@lucide/vue'
import { computed, onMounted } from 'vue'
import { RouterLink, useRoute } from 'vue-router'

import { STUDIO_URL } from '@/system/apps'
import { unseenFailures } from '@/system/jobFeed'
import wordmark from '../../brand/wordmark.svg'
import TadaLogo from '@/system/layout/TadaLogo.vue'
import { isRail } from '@/system/layout/rail'
import SidebarItem from '@/system/layout/SidebarItem.vue'
import StudioLogo from '@/system/layout/StudioLogo.vue'
import { loadedCount, startLoadedPolling } from '@/system/models/loaded'
import { useWorkspace } from '@/system/workspace'
import { checkedOnce, overallGrade, readiness } from '@/system/readiness'
import { settingsPath } from '@/system/settings'
import { systemRows } from '@/system/status'
import { cycleTheme, theme, THEME_NAMES, type Theme } from '@/system/theme'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/system/ui/tooltip'

const emit = defineEmits<{
  // 검색 · 이동(⌘K 팔레트)을 연다
  openPalette: []
}>()

const { modules, favorites, groups } = useWorkspace()
onMounted(() => {
  for (const module of modules) void module.workspace.reload()
})

// 사이드바 '모델'의 로드한 버전 수를 늘 보이게 묻기를 시작한다.
onMounted(startLoadedPolling)

// 테마 버튼의 아이콘
const THEME_ICONS: Record<Theme, LucideIcon> = { system: Monitor, light: Sun, dark: Moon }

// 상태 점의 색
const DOT_CLASS = {
  good: 'bg-success',
  warn: 'bg-warning',
  bad: 'bg-danger',
  unknown: 'bg-subtle-foreground',
}

// 설정 줄의 짧은 상태 낱말 색
const STATUS_WORD_CLASS = {
  good: 'text-muted-foreground',
  warn: 'text-warning-ink',
  bad: 'text-danger-ink',
  unknown: 'text-muted-foreground',
}

// 설정 화면을 보고 있는지 (줄을 고른 모양으로)
const route = useRoute()
const isSettings = computed(() => route.name === 'settings')

// 줄 이름 → 상태 낱말. 예: { db: '정상', worker: '실행 중', embedding: '연결됨' }
const words = computed<Record<string, string>>(() =>
  readiness.value ? Object.fromEntries(systemRows(readiness.value).map((row) => [row.key, row.word])) : {},
)

// 상태 글자. 예: 'DB 정상 · 작업 실행기 실행 중'
const statusText = computed(() => {
  if (!checkedOnce.value) return '확인 중'
  if (!readiness.value) return 'API 서버 응답 없음'
  return `DB ${words.value.db} · 작업 실행기 ${words.value.worker}`
})

// 설정 줄 오른쪽의 짧은 상태 낱말. 모두 되면 비운다(점만 초록).
const statusWord = computed(() => {
  if (!checkedOnce.value) return '확인 중'
  if (!readiness.value) return '응답 없음'
  if (!readiness.value.ready) return '준비 안 됨'
  return overallGrade.value === 'warn' ? '실행기 종료됨' : ''
})

// 설정 줄 툴팁: 상태와 외부 모델 연결까지. 예: '설정 · DB 정상 · … · 임베딩 연결됨 · 판정 모델 연결됨'
const statusTooltip = computed(() => {
  if (!readiness.value) return `설정 · ${statusText.value}`
  return `설정 · ${statusText.value} · 임베딩 ${words.value.embedding} · 판정 모델 ${words.value.decision_model}`
})
</script>

<template>
  <aside
    class="sticky top-0 z-40 flex h-screen w-62 shrink-0 flex-col overflow-hidden border-r bg-sidebar transition-[width] duration-200 ease-out motion-reduce:transition-none rail:w-15"
    aria-label="주 메뉴"
  >
    <div class="flex h-[52px] shrink-0 items-center gap-2 px-4 pr-3 rail:justify-center rail:px-0">
      <RouterLink to="/" class="flex items-center gap-1.5 rounded-md" aria-label="TADA 홈">
        <TadaLogo class="size-[26px]" />
        <img :src="wordmark" class="h-4 w-auto rail:hidden dark:brightness-0 dark:invert" alt="TADA" />
      </RouterLink>
      <a
        :href="STUDIO_URL"
        target="_blank"
        rel="noopener"
        class="ml-auto inline-flex h-7 items-center gap-1.5 rounded-md bg-card px-2 text-ui font-semibold whitespace-nowrap text-foreground/85 shadow-[0_0_0_1px_var(--border)] transition-colors hover:text-foreground rail:hidden"
        aria-label="스튜디오 · 새 탭"
        data-action="open-studio"
      >
        <StudioLogo class="size-4" />스튜디오<ArrowUpRight class="size-3.5 text-subtle-foreground" />
      </a>
    </div>

    <div class="space-y-1.5 px-3 rail:px-2.5">
      <div class="flex h-9 items-center gap-2.5 px-2 rail:hidden">
        <span
          class="grid size-6 place-items-center rounded-md bg-linear-135 from-[#6f58ea] to-[#17a596] text-meta font-bold text-white"
          aria-hidden="true"
        >
          로
        </span>
        <span class="min-w-0 flex-1 truncate text-body font-semibold">로컬 작업 공간</span>
      </div>

      <Tooltip :disabled="!isRail">
        <TooltipTrigger as-child>
          <button
            type="button"
            class="flex h-8 w-full items-center gap-2 rounded-lg bg-card px-2.5 text-ui text-muted-foreground shadow-[0_0_0_1px_var(--border)] transition-colors hover:text-foreground rail:justify-center rail:px-0"
            aria-label="검색 · 이동"
            @click="emit('openPalette')"
          >
            <Search class="size-[15px] shrink-0" />
            <span class="flex-1 text-left rail:hidden">검색 · 이동</span>
            <span class="kbd rail:hidden">⌘K</span>
          </button>
        </TooltipTrigger>
        <TooltipContent side="right">검색 · 이동 ⌘K</TooltipContent>
      </Tooltip>
    </div>

    <nav class="mt-3 flex-1 space-y-0.5 overflow-y-auto px-3 rail:px-2.5">
      <SidebarItem :icon="House" label="홈" to="/" />
      <SidebarItem :icon="Database" label="데이터셋" to="/datasets" />
      <SidebarItem :icon="History" label="작업 기록" to="/jobs" :badge="unseenFailures" />

      <SidebarItem :icon="Box" label="모델 관리" to="/models" :live="loadedCount" live-label="로드됨" />
      <SidebarItem :icon="LayoutDashboard" label="전체 현황" to="/overview" />
      <div v-if="favorites.length" class="rail:hidden">
        <div class="caps px-2.5 pt-5 pb-1.5">즐겨찾기</div>
        <SidebarItem
          v-for="d in favorites"
          :key="d.path"
          :icon="d.module.workspace.icon"
          :label="d.name"
          :to="d.path"
        />
      </div>
      <div class="caps px-2.5 pt-5 pb-1.5 rail:hidden">유형별 바로가기</div>
      <div class="mx-2 my-3 hidden h-px bg-border rail:block" />
      <div v-for="{ module, rows } in groups" :key="module.id">
        <div class="flex items-center">
          <RouterLink
            :to="{ name: 'datasets', query: { type: module.id } }"
            class="flex min-h-9 min-w-0 flex-1 items-center gap-2.5 rounded-lg px-2.5 text-body font-medium hover:bg-sidebar-accent rail:justify-center rail:px-0"
            :class="{ 'text-primary': route.path.startsWith('/' + module.id + '/') || route.query.type === module.id }"
            :aria-label="module.name + ' 데이터셋'"
            :title="module.name + ' 데이터셋'"
          >
            <component :is="module.workspace.icon" class="size-4" />
            <span class="rail:hidden">{{ module.name }}</span>
            <span v-if="rows" class="ml-auto text-meta text-muted-foreground rail:hidden">{{ rows.length }}</span>
          </RouterLink>
          <RouterLink
            :to="module.commands[0].to"
            :aria-label="'새 ' + module.name + ' 데이터셋'"
            :title="'새 ' + module.name + ' 데이터셋'"
            class="grid size-8 place-items-center rounded-lg text-muted-foreground hover:bg-sidebar-accent hover:text-foreground rail:hidden"
          >
            <Plus class="size-4" />
          </RouterLink>
        </div>
        <div
          v-if="route.path.startsWith('/' + module.id + '/') && rows?.length"
          class="ml-[17px] space-y-0.5 border-l pl-2 rail:hidden"
        >
          <RouterLink
            v-for="d in rows"
            :key="d.id"
            :to="'/' + module.id + '/' + d.id"
            class="block truncate rounded-lg px-2.5 py-1.5 text-ui hover:bg-sidebar-accent"
            :title="d.name"
            :class="{ 'bg-accent font-semibold text-accent-foreground': Number(route.params.datasetId) === d.id }"
          >
            {{ d.name }}
          </RouterLink>
        </div>
      </div>
    </nav>

    <div class="flex items-center gap-1 border-t px-3 pt-2 pb-3 rail:flex-col rail:px-2.5">
      <Tooltip>
        <TooltipTrigger as-child>
          <a
            :href="STUDIO_URL"
            target="_blank"
            rel="noopener"
            class="hidden size-7 shrink-0 place-items-center rounded-md transition-colors hover:bg-sidebar-accent rail:grid"
            aria-label="스튜디오 · 새 탭"
            data-action="open-studio-rail"
          >
            <StudioLogo class="size-4" />
          </a>
        </TooltipTrigger>
        <TooltipContent side="right">스튜디오 ↗</TooltipContent>
      </Tooltip>
      <Tooltip>
        <TooltipTrigger as-child>
          <RouterLink
            :to="settingsPath('models')"
            class="flex h-8 min-w-0 flex-1 items-center gap-2 rounded-lg px-2 text-ui text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground rail:w-9 rail:flex-none rail:justify-center rail:px-0"
            :class="{ 'bg-card text-foreground! shadow-[0_0_0_1px_var(--border)]': isSettings }"
            aria-label="설정"
            data-action="settings"
          >
            <span class="relative grid size-4 shrink-0 place-items-center">
              <Settings class="size-4" />
              <span
                class="absolute -top-0.5 -right-0.5 size-1.5 rounded-full ring-2 ring-sidebar"
                :class="DOT_CLASS[overallGrade]"
              />
            </span>
            <span class="rail:hidden">설정</span>
            <span
              v-if="statusWord"
              class="ml-auto truncate text-meta rail:hidden"
              :class="STATUS_WORD_CLASS[overallGrade]"
            >
              {{ statusWord }}
            </span>
          </RouterLink>
        </TooltipTrigger>
        <TooltipContent side="right">{{ statusTooltip }}</TooltipContent>
      </Tooltip>

      <Tooltip>
        <TooltipTrigger as-child>
          <button
            type="button"
            class="grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground"
            aria-label="테마 바꾸기"
            @click="cycleTheme"
          >
            <component :is="THEME_ICONS[theme]" class="size-4" />
          </button>
        </TooltipTrigger>
        <TooltipContent :side="isRail ? 'right' : 'top'">테마 · {{ THEME_NAMES[theme] }}</TooltipContent>
      </Tooltip>
    </div>
  </aside>
</template>
