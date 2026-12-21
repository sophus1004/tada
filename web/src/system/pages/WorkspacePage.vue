<!-- 로컬 작업 공간. 실제 데이터셋, 최근 작업과 모듈별 가져오기를 연결한다. -->
<script setup lang="ts">
import {
  ArrowRight,
  ChevronDown,
  ChevronRight,
  History,
  House,
  Plus,
  Search,
  SlidersHorizontal,
  Sparkles,
} from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import art from '../../../demo/layers.svg'
import { agentLabel, useAgentProgress } from '@/system/helper/useAgentProgress'
import { listJobs } from '@/system/api'
import { fmt, relativeTime } from '@/system/format'
import { jobKindName } from '@/system/jobKinds'
import DatasetStar from '@/system/layout/DatasetStar.vue'
import DatasetTile from '@/system/layout/DatasetTile.vue'
import TopBar from '@/system/layout/TopBar.vue'
import TaskChoices from '@/system/pages/TaskChoices.vue'
import JobStatusTag from '@/system/pages/JobStatusTag.vue'
import { checkedOnce, isConnected, readiness } from '@/system/readiness'
import { settingsPath } from '@/system/settings'
import type { JobRead } from '@/system/types'
import { Button } from '@/system/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/system/ui/dialog'
import { lastDataset } from '@/system/workspaceRows'
import { recent, useWorkspace } from '@/system/workspace'

const route = useRoute()
const router = useRouter()
const { modules, datasets, loading, failed } = useWorkspace()
const home = computed(() => route.name === 'home')
const showNew = ref(false)
const term = ref('')
const kind = computed({
  get: () => modules.find((m) => m.id === route.query.type)?.id ?? '',
  set: (type) => {
    void router.replace({ query: { ...route.query, type: type || undefined } })
  },
})
function resetFilters() {
  term.value = ''
  kind.value = ''
}
const matches = computed(() =>
  datasets.value.filter(
    (d) =>
      (!kind.value || kind.value === d.module.id) &&
      (home.value || d.name.toLowerCase().includes(term.value.trim().toLowerCase())),
  ),
)
const last = computed(() => lastDataset(datasets.value, recent.value))
const onData = computed(() => last.value && recent.value.split('?')[0] === last.value.path + '/data')
const current = computed(() => last.value ?? datasets.value[0])
const jobs = ref<JobRead[] | null>(null)
const jobsFailed = ref(false)

const { byDataset, unavailable, openAgent } = useAgentProgress()
watch(
  home,
  (active, _, cleanup) => {
    term.value = ''
    showNew.value = false
    if (!active) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    cleanup(() => {
      controller.abort()
      clearTimeout(timer)
    })
    async function refresh() {
      try {
        jobs.value = (await listJobs({ limit: 3 }, controller.signal)).items
        jobsFailed.value = false
      } catch {
        if (!controller.signal.aborted) jobsFailed.value = true
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 10000)
    }
    void refresh()
  },
  { immediate: true },
)
</script>
<template>
  <TopBar :crumbs="[{ label: '로컬 작업 공간', icon: House, to: '/' }, { label: home ? '홈' : '데이터셋' }]">
    <RouterLink
      :to="settingsPath('models')"
      class="inline-flex shrink-0 items-center gap-1.5 rounded-lg px-2 py-1 text-ui text-muted-foreground hover:bg-muted hover:text-foreground"
    >
      <Sparkles class="size-4" />
      {{
        !checkedOnce
          ? '연결 확인 중'
          : !readiness
            ? '서버 연결 확인'
            : isConnected('llm')
              ? '에이전트 연결됨'
              : 'AI 연결 설정'
      }}<ChevronRight class="size-3.5" />
    </RouterLink>
  </TopBar>
  <main class="page max-w-[1120px] space-y-6">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div class="min-w-0">
        <h1 class="text-[24px] font-bold tracking-tight break-keep">{{ home ? '작업 공간' : '데이터셋' }}</h1>
        <p v-if="home && current && !last" class="mt-1 text-body text-muted-foreground">
          AI에 가르칠 데이터, TADA에게 맡기세요. 작업 계획을 먼저 확인하고 직접 검토할 수도 있어요.
        </p>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <Button v-if="home && current" variant="outline" class="rounded-lg" as-child>
          <a href="/demo/" target="_blank" rel="noopener">예시로 체험하기</a>
        </Button>
        <Button size="lg" class="rounded-lg" @click="showNew = true"><Plus />새 작업</Button>
      </div>
    </div>
    <div
      v-for="m in failed"
      :key="m.id"
      role="alert"
      class="card flex flex-wrap items-center justify-between gap-2 p-4"
    >
      {{ m.name }} 목록을 새로 읽지 못했습니다. <Button variant="outline" @click="m.workspace.reload">다시 시도</Button>
    </div>
    <section
      v-if="home && (current || (!loading && !failed.length))"
      class="relative isolate flex min-h-56 items-center overflow-hidden rounded-2xl border border-primary/15 bg-linear-to-r from-accent via-accent/60 to-primary/10 px-6 py-6 md:px-8"
    >
      <div class="min-w-0 sm:w-[65%]">
        <div class="flex items-center gap-1.5 text-ui font-semibold text-accent-foreground">
          <History v-if="current" class="size-4" /><Sparkles v-else class="size-4" />
          {{ last ? '이어서 작업' : current ? '최근 업데이트' : 'TADA · Train AI with Data Agents' }}
        </div>
        <h2 class="mt-2 text-[21px] font-bold tracking-tight break-keep sm:text-[24px]" :class="{ 'sm:truncate': current }">
          {{ current?.name ?? 'AI에 가르칠 데이터, TADA에게 맡기세요.' }}
        </h2>
        <p class="mt-1 text-[14px] text-muted-foreground">
          {{
            current
              ? [current.module.name, current.size, current.hint].join(' · ')
              : '에이전트가 중복과 오류를 찾아 정리를 돕습니다. 어떤 내용을 바꿀지 검토하고 학습한 모델의 성능도 비교해 보세요.'
          }}
        </p>
        <div v-if="current" class="mt-5 flex flex-wrap items-center gap-2">
          <Button size="lg" class="rounded-lg" as-child>
            <RouterLink :to="last && !current.importing ? recent : current.to"
              >{{ last && !current.importing ? '이어서 열기' : current.action }}<ArrowRight
            /></RouterLink>
          </Button>
          <Button v-if="!current.importing" variant="outline" size="lg" @click="openAgent(current.path)">
            <Sparkles />에이전트 작업 계획
          </Button>
          <Button v-if="!current.importing" variant="ghost" size="lg" as-child>
            <RouterLink :to="onData ? current.path + '/diagnosis' : current.dataPath">{{
              onData ? '진단 보기' : '데이터 열기'
            }}</RouterLink>
          </Button>
        </div>
        <div v-else class="mt-5 flex flex-wrap gap-2">
          <Button size="lg" @click="showNew = true">내 데이터로 시작하기<ArrowRight /></Button>
          <Button variant="outline" size="lg" as-child>
            <a href="/demo/" target="_blank" rel="noopener">예시로 체험하기</a>
          </Button>
        </div>
      </div>
      <img
        :src="art"
        alt=""
        class="pointer-events-none absolute top-1/2 right-0 -z-10 hidden w-[39%] -translate-y-1/2 sm:block"
      />
    </section>
    <section v-if="home && !datasets.length && !loading && !failed.length">
      <h2 class="mb-3 text-[18px] font-bold tracking-tight">유형별로 시작하기</h2>
      <TaskChoices class="md:grid-cols-2" />
    </section>
    <section v-else>
      <div class="mb-3 flex flex-wrap items-center justify-between gap-3">
        <h2 class="text-[18px] font-bold tracking-tight">
          {{ home ? '내 데이터셋' : '전체 데이터셋' }}
          <span class="ml-1 text-[15px] text-muted-foreground">{{ fmt(matches.length) }}</span>
        </h2>
        <div class="flex flex-wrap gap-2">
          <label v-if="!home" class="flex h-9 items-center gap-2 rounded-lg border bg-card px-3">
            <Search class="size-4 text-muted-foreground" /><input
              v-model="term"
              type="search"
              aria-label="데이터셋 이름으로 검색"
              placeholder="데이터셋 이름으로 검색"
              class="w-40 bg-transparent text-ui"
            />
          </label>
          <label class="relative inline-flex h-9 items-center rounded-lg border bg-card text-ui font-medium">
            <SlidersHorizontal class="pointer-events-none absolute left-3 size-3.5" />
            <select
              v-model="kind"
              aria-label="데이터셋 유형"
              class="h-full cursor-pointer appearance-none rounded-lg bg-transparent pr-8 pl-9"
            >
              <option value="">전체 유형</option>
              <option v-for="m in modules" :key="m.id" :value="m.id">{{ m.name }}</option>
            </select>
            <ChevronDown class="pointer-events-none absolute right-2.5 size-4" />
          </label>
        </div>
      </div>
      <p v-if="unavailable" role="status" class="mb-2 text-ui text-muted-foreground">
        에이전트 진행 상태를 불러오지 못했습니다. 자동으로 다시 확인합니다.
      </p>
      <div class="card @container divide-y overflow-hidden rounded-xl">
        <div
          class="dataset-row hidden! bg-muted/40 text-ui font-medium text-muted-foreground @min-[48rem]:grid!"
          aria-hidden="true"
        >
          <span>데이터셋 이름</span><span>유형</span><span>데이터 규모</span><span>확인할 항목</span
          ><span>바로가기</span>
        </div>
        <div
          v-for="d in matches.slice(0, home ? 4 : undefined)"
          :key="d.path"
          class="dataset-row group relative text-body hover:bg-muted/40"
        >
          <div class="flex min-w-0 items-center gap-2.5">
            <DatasetTile :kind="d.module.id" />
            <RouterLink
              :to="d.path"
              class="truncate font-semibold after:absolute after:inset-0 hover:text-primary"
              :title="d.name"
              >{{ d.name }}</RouterLink
            >
            <DatasetStar :path="d.path" :name="d.name" class="relative" />
          </div>
          <span class="text-muted-foreground">{{ d.module.name }}</span>
          <span class="text-muted-foreground">{{ d.size }}</span>
          <div class="flex flex-wrap items-center gap-1 text-meta font-semibold">
            <span class="rounded-md bg-accent px-2 py-1 text-accent-foreground">{{ d.hint }}</span>
            <button
              v-for="run in byDataset.get(d.id)"
              :key="run.id"
              type="button"
              class="relative inline-flex items-center gap-1 rounded-md px-2 py-1 text-left break-keep hover:underline"
              :class="run.status === 'asking' ? 'bg-warning/10 text-warning-ink' : 'bg-muted text-foreground'"
              :aria-label="d.name + ' · ' + agentLabel(run) + ' 열기'"
              @click="openAgent(d.path, run.kind)"
            >
              {{ agentLabel(run) }}<ChevronRight class="size-3 shrink-0" />
            </button>
          </div>
          <RouterLink
            :to="d.to"
            class="relative inline-flex items-center gap-1 text-ui font-semibold whitespace-nowrap text-primary hover:underline"
            >{{ d.action }}<ArrowRight class="size-3.5"
          /></RouterLink>
        </div>
        <div
          v-if="!matches.length"
          class="flex flex-wrap items-center justify-center gap-3 px-4 py-8 text-muted-foreground"
        >
          <span v-if="loading" role="status">데이터셋을 불러오는 중입니다.</span>
          <span v-else-if="failed.length">목록을 모두 확인할 수 없습니다.</span>
          <template v-else-if="kind || term"
            >일치하는 데이터셋이 없습니다.
            <Button variant="outline" @click="resetFilters">검색 초기화</Button></template
          >
          <template v-else
            >아직 데이터셋이 없습니다.
            <Button variant="outline" @click="showNew = true">새 데이터셋 만들기</Button></template
          >
        </div>
        <RouterLink
          v-if="home && matches.length > 4"
          :to="{ name: 'datasets', query: { type: kind || undefined } }"
          class="flex items-center justify-center gap-1 py-3 text-ui font-semibold text-muted-foreground hover:text-primary"
        >
          데이터셋 {{ fmt(matches.length) }}개 모두 보기<ChevronRight class="size-4" />
        </RouterLink>
      </div>
    </section>
    <section v-if="home">
      <div class="mb-3 flex items-center justify-between">
        <h2 class="text-[18px] font-bold tracking-tight">최근 작업</h2>
        <RouterLink
          to="/jobs"
          class="inline-flex items-center gap-1 text-ui font-medium text-muted-foreground hover:text-primary"
          >전체 보기<ChevronRight class="size-4"
        /></RouterLink>
      </div>
      <div class="card divide-y overflow-hidden rounded-xl">
        <div v-if="jobsFailed || !jobs?.length" class="p-5 text-center text-muted-foreground">
          {{
            jobsFailed
              ? '작업 기록을 불러오지 못했습니다. 자동으로 다시 시도합니다.'
              : jobs
                ? '가져오기와 학습을 시작하면 진행 상황이 여기에 표시됩니다.'
                : '작업 기록을 불러오는 중입니다.'
          }}
        </div>
        <RouterLink
          v-for="job in jobs"
          :key="job.id"
          :to="{ name: 'jobs', query: { job: job.id } }"
          class="flex items-center gap-3 px-5 py-3.5 text-body hover:bg-muted/40"
        >
          <JobStatusTag :status="job.status" /><span class="min-w-0 truncate font-medium"
            >{{ job.dataset_name ?? (job.module === 'system' ? '시스템' : '작업') }} ·
            {{ jobKindName(modules, job) }}</span
          >
          <span class="ml-auto shrink-0 text-ui text-muted-foreground">{{
            relativeTime(job.finished_at ?? job.created_at)
          }}</span
          ><ChevronRight class="size-4 shrink-0 text-muted-foreground" />
        </RouterLink>
      </div>
    </section>
  </main>
  <Dialog v-model:open="showNew">
    <DialogContent class="max-h-[90dvh] overflow-y-auto rounded-2xl bg-card">
      <DialogHeader class="text-left">
        <DialogTitle>어떤 데이터를 다룰까요?</DialogTitle>
        <DialogDescription>자료를 선택하고 가져올 내용을 확인하세요. 예시 데이터로 시작할 수도 있어요.</DialogDescription>
      </DialogHeader>
      <TaskChoices />
      <RouterLink
        v-if="datasets.length"
        class="inline-flex items-center gap-1 text-ui font-semibold text-primary"
        to="/datasets"
        @click="showNew = false"
        >기존 데이터셋에서 시작<ArrowRight class="size-4"
      /></RouterLink>
    </DialogContent>
  </Dialog>
</template>
<style scoped>
.dataset-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  padding: 14px 20px;
}
@container (min-width:48rem) {
  .dataset-row {
    display: grid;
    grid-template-columns: minmax(0, 1.6fr) 0.42fr 1.25fr 1.18fr 6rem;
    gap: 12px;
  }
}
@container (max-width:47.99rem) {
  .dataset-row > div:first-child {
    flex-basis: 100%;
  }
}
</style>
