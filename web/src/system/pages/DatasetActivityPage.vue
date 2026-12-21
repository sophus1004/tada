<!-- 이 데이터셋의 실제 작업과 복구 경로. 작업 실행 기록과 개별 편집 기록을 구분한다. -->
<script setup lang="ts">
import { ArrowRight, ChevronRight, Files, Trash2 } from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { listJobs } from '@/system/api'
import { agentLabel, useAgentProgress } from '@/system/helper/useAgentProgress'
import { dateTimeText, fmt } from '@/system/format'
import { findJobKind, jobKindName, progressText } from '@/system/jobKinds'
import { useModules } from '@/system/module'
import JobStatusTag from '@/system/pages/JobStatusTag.vue'
import type { JobPageRead } from '@/system/types'
const props = defineProps<{ dataset: { id: number; trash_count: number } }>()
const modules = useModules()
const route = useRoute()
const base = computed(() => route.path.slice(0, route.path.lastIndexOf('/')))
const { runs, unavailable, openAgent } = useAgentProgress(() => props.dataset.id)
const jobs = ref<JobPageRead | null>(null)
const failed = ref(false)
const query = computed(() => ({ dataset: props.dataset.id, hours: 2160 }))
watch(
  () => props.dataset.id,
  (id, _, cleanup) => {
    jobs.value = null
    failed.value = false
    let timer: ReturnType<typeof setTimeout>
    const abort = new AbortController()
    cleanup(() => {
      abort.abort()
      clearTimeout(timer)
    })
    async function refresh() {
      try {
        const page = await listJobs({ dataset_id: id, limit: 10, hours: 2160 }, abort.signal)
        if (abort.signal.aborted) return
        jobs.value = page
        failed.value = false
      } catch {
        if (!abort.signal.aborted) failed.value = true
      }
      if (!abort.signal.aborted) timer = setTimeout(refresh, 5000)
    }
    void refresh()
  },
  { immediate: true },
)
</script>
<template>
  <div class="space-y-4 px-6 py-5 xl:px-8">
    <div class="flex flex-wrap gap-3">
      <RouterLink
        v-for="item in [
          { key: 'imports', title: '가져온 파일', icon: Files },
          { key: 'trash', title: '휴지통에서 복원 · ' + fmt(dataset.trash_count) + '건', icon: Trash2 },
        ]"
        :key="item.key"
        :to="base + '/' + item.key"
        class="card flex min-w-0 flex-[1_1_16rem] items-center gap-2 p-4 font-semibold hover:text-primary"
        ><component :is="item.icon" class="size-4 text-primary" />{{ item.title }}<ChevronRight class="ml-auto size-4"
      /></RouterLink>
    </div>
    <p v-if="unavailable" role="status" class="text-ui text-muted-foreground">
      에이전트 기록을 불러오지 못했습니다. 자동으로 다시 확인합니다.
    </p>
    <section v-else-if="runs.length" class="card divide-y overflow-hidden">
      <h2 class="p-5 text-[18px] font-bold">에이전트별 마지막 작업</h2>
      <button
        v-for="run in runs"
        :key="run.id"
        type="button"
        class="flex w-full flex-wrap items-center gap-3 p-5 text-left text-ui hover:bg-muted/40"
        @click="openAgent(base, run.kind)"
      >
        <strong :class="{ 'text-warning-ink': run.status === 'asking' }">{{ agentLabel(run) }}</strong>
        <span class="text-muted-foreground">{{ dateTimeText(run.created_at) }} 시작</span>
        <span v-if="run.kind === 'data'">변경 {{ fmt(run.changed) }}건 · 보류 {{ fmt(run.held) }}건</span>
        <span class="ml-auto inline-flex items-center gap-1 font-semibold text-primary">
          {{ run.status === 'asking' ? '승인 요청 확인' : '작업 내용 보기' }}<ArrowRight class="size-4" />
        </span>
      </button>
    </section>
    <section class="card divide-y overflow-hidden">
      <div class="flex flex-wrap items-center justify-between gap-3 p-5">
        <div>
          <h2 class="text-[18px] font-bold">최근 작업</h2>
          <p class="mt-1 text-ui text-muted-foreground">
            최근 90일간 서버에서 실행한 작업입니다. 개별 편집 내역은 포함되지 않습니다.
          </p>
        </div>
        <RouterLink
          :to="{ name: 'jobs', query }"
          class="inline-flex items-center gap-1 text-ui font-semibold text-primary"
          >전체 보기<ArrowRight class="size-4"
        /></RouterLink>
      </div>
      <p v-if="failed || !jobs?.items.length" class="p-6 text-center text-muted-foreground" role="status">
        {{
          failed
            ? '작업 이력을 읽지 못했습니다. 잠시 후 다시 시도합니다.'
            : jobs
              ? '아직 실행한 작업이 없습니다.'
              : '작업 이력을 불러오는 중입니다.'
        }}
      </p>
      <RouterLink
        v-for="job in jobs?.items"
        :key="job.id"
        :to="{ name: 'jobs', query: { ...query, job: job.id } }"
        class="flex flex-wrap items-center gap-3 px-5 py-4 hover:bg-muted/40"
      >
        <JobStatusTag :status="job.status" /><b>{{ jobKindName(modules, job) }}</b>
        <span v-if="job.status === 'running'" class="text-ui text-muted-foreground">{{
          progressText(findJobKind(modules, job), job)
        }}</span>
        <span class="ml-auto text-ui text-muted-foreground">{{ dateTimeText(job.created_at) }}</span
        ><ChevronRight class="size-4" />
      </RouterLink>
    </section>
  </div>
</template>
