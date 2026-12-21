<!--
  베이스 모델 받기 창: 허깅페이스 저장소 이름을 적어 살피고(커밋 · 모양 · 크기), 확인하면 받는다.
    1 이름   '소유자/이름' → [살피기](POST /base-models/inspect: 인코더가 아니거나 파일이 모자라면 까닭)
             name을 주고 열면(학습 준비 카드의 [모델 받기]: 기본 베이스 모델) 이름을 채우고 바로 살핀다
    2 확인   커밋 · 종류 · 층 · 숨은 크기 · 최대 길이 · 파일 n · 크기 → [받기 n GB]
    3 받기   작업(POST /base-models)의 진행률을 1초마다 묻는다(학습 패키지가 없으면 먼저 '패키지 설치').
             끝나면 done(이름)을 알리고 닫는다, 실패 · 멈춤이면 까닭
  받기는 작업 실행기가 하므로 창을 닫아도 계속 받는다(작업 기록에 보인다). TADA를 종료하면 멈추고 다음에 이어 받지 않는다.
-->
<script setup lang="ts">
import { Download, LoaderCircle, Package, Search, TriangleAlert } from '@lucide/vue'
import { onBeforeUnmount, ref, watch } from 'vue'

import { downloadBaseModel, getJob, inspectBaseModel } from '@/system/api'
import { fileSize, fmt } from '@/system/format'
import { errorMessage } from '@/system/http'
import { currentPhase } from '@/system/jobKinds'
import type { RepoPlanRead } from '@/system/types'
import { Button } from '@/system/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/system/ui/dialog'
import { Input } from '@/system/ui/input'
import { Progress } from '@/system/ui/progress'

const open = defineModel<boolean>('open', { required: true })

const props = defineProps<{
  // 채워 둘 저장소 이름(기본 베이스 모델). 없으면 사람이 적는다
  name?: string | null
}>()

const emit = defineEmits<{
  done: [name: string]
}>()

// 진행률을 묻는 간격(밀리초)
const POLL_MS = 1000

const name = ref('')
const plan = ref<RepoPlanRead | null>(null)
const busy = ref(false)
const error = ref<string | null>(null)
const jobId = ref<number | null>(null)
const done = ref(0)
// 받기 작업의 지금 단계: 패키지 설치(packages) · 파일 받기(downloading)
const phase = ref<string | null>(null)
let timer: number | null = null

watch(open, (isOpen) => {
  if (!isOpen || jobId.value !== null) return
  plan.value = null
  error.value = null
  name.value = props.name ?? ''
  if (props.name) void inspect()
})

async function inspect(): Promise<void> {
  if (busy.value || !name.value.trim()) return
  busy.value = true
  error.value = null
  plan.value = null
  try {
    plan.value = await inspectBaseModel(name.value.trim())
  } catch (failure) {
    error.value = errorMessage(failure)
  } finally {
    busy.value = false
  }
}

async function download(): Promise<void> {
  if (!plan.value || busy.value) return
  busy.value = true
  error.value = null
  try {
    const started = await downloadBaseModel(plan.value.name)
    jobId.value = started.job_id
    done.value = 0
    poll()
  } catch (failure) {
    error.value = errorMessage(failure)
    busy.value = false
  }
}

function poll(): void {
  timer = window.setTimeout(async () => {
    if (jobId.value === null) return
    try {
      const job = await getJob(jobId.value)
      done.value = job.progress_done
      phase.value = currentPhase(job)
      if (job.status === 'done') {
        const finished = plan.value?.name ?? name.value
        reset()
        emit('done', finished)
        open.value = false
        return
      }
      if (job.status === 'failed' || job.status === 'canceled') {
        error.value = job.error ?? (job.status === 'canceled' ? '멈춤' : '받지 못함')
        jobId.value = null
        busy.value = false
        return
      }
    } catch (failure) {
      error.value = errorMessage(failure)
    }
    poll()
  }, POLL_MS)
}

function reset(): void {
  jobId.value = null
  busy.value = false
  plan.value = null
  phase.value = null
  name.value = ''
}

onBeforeUnmount(() => {
  if (timer !== null) window.clearTimeout(timer)
})
</script>

<template>
  <Dialog v-model:open="open">
    <DialogContent
      class="w-[min(460px,calc(100vw-32px))] max-w-none gap-0 overflow-hidden bg-card p-0 shadow-(--shadow-pop) sm:max-w-none"
      data-dialog="base-download"
    >
      <DialogHeader class="flex-row items-center gap-2 border-b px-5 py-3.5 pr-12 text-left">
        <Package class="size-4 text-muted-foreground" />
        <DialogTitle class="text-title font-semibold">베이스 모델 받기</DialogTitle>
        <span class="text-meta text-muted-foreground">허깅페이스 · 인코더 모델</span>
        <DialogDescription class="sr-only">허깅페이스 저장소의 모델 파일을 이 PC에 받아 학습 베이스 모델로 쓴다</DialogDescription>
      </DialogHeader>
      <div class="space-y-4 px-5 py-4">
        <form class="flex gap-2" @submit.prevent="inspect">
          <Input v-model="name" placeholder="소유자/이름 (예: beomi/kcbert-large)" class="flex-1 font-mono" :disabled="jobId !== null" aria-label="저장소 이름" />
          <Button type="submit" variant="outline" :disabled="busy || !name.trim() || jobId !== null" data-action="base-inspect">
            <LoaderCircle v-if="busy && !plan" class="animate-spin" /><Search v-else />살피기
          </Button>
        </form>

        <dl v-if="plan" class="m-0 grid grid-cols-[72px_minmax(0,1fr)] gap-x-2.5 gap-y-1.5 text-ui" data-base-plan>
          <dt class="text-muted-foreground">모델</dt>
          <dd class="m-0 font-mono text-[12.5px] font-semibold break-all">{{ plan.name }}</dd>
          <dt class="text-muted-foreground">커밋</dt>
          <dd class="m-0 font-mono text-[12.5px]">{{ plan.revision.slice(0, 7) }}</dd>
          <dt class="text-muted-foreground">모양</dt>
          <dd class="m-0 tabular-nums">{{ plan.model_type }} · {{ fmt(plan.layers) }}층 · 숨은 {{ fmt(plan.hidden) }} · 최대 {{ fmt(plan.max_tokens) }}토큰</dd>
          <dt class="text-muted-foreground">파일</dt>
          <dd class="m-0 tabular-nums">
            <b class="font-semibold">{{ fileSize(plan.total_bytes) }}</b>
            <span class="text-muted-foreground"> · {{ plan.files.map((file) => file.path).join(' · ') }}</span>
          </dd>
          <dt class="text-muted-foreground">둘 곳</dt>
          <dd class="m-0 text-muted-foreground">storage/models/base · 커밋 고정 · 해시 확인</dd>
        </dl>

        <div v-if="jobId !== null && plan && phase === 'packages'" class="grid gap-1.5" data-base-progress>
          <Progress :value="null" label="패키지 설치" />
          <span class="text-meta text-muted-foreground">패키지 설치 중 · torch · transformers · 창을 닫아도 계속</span>
        </div>
        <div v-else-if="jobId !== null && plan" class="grid gap-1.5" data-base-progress>
          <Progress :value="plan.total_bytes ? done / plan.total_bytes : null" label="받기" />
          <span class="text-meta tabular-nums text-muted-foreground">{{ fileSize(done) }} / {{ fileSize(plan.total_bytes) }} · 창을 닫아도 계속 받음</span>
        </div>

        <div v-if="error" class="flex items-start gap-2 text-ui" role="alert">
          <TriangleAlert class="mt-0.5 size-4 shrink-0 text-danger" />
          <span class="font-semibold text-danger-ink">실패</span>
          <span class="text-muted-foreground">{{ error }}</span>
        </div>

        <div class="flex justify-end gap-2 pt-1">
          <Button type="button" variant="outline" @click="open = false">{{ jobId !== null ? '닫기' : '취소' }}</Button>
          <Button type="button" :disabled="!plan || busy" data-action="base-download" @click="download">
            <LoaderCircle v-if="jobId !== null" class="animate-spin" /><Download v-else />받기{{ plan ? ` ${fileSize(plan.total_bytes)}` : '' }}
          </Button>
        </div>
      </div>
    </DialogContent>
  </Dialog>
</template>
