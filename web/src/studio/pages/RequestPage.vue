<!--
  스튜디오 · 새 워크플로우 요청(/studio/#/new): 사람은 하고 싶은 일을 말로 쓰고, LLM이 워크플로우를 짠다.
    왼쪽  요청(말로 한 칸) · 시험 데이터(선택) · [만들기] · LLM 연결 상태
    오른쪽 LLM이 쓰는 것: 버전 후보(LLM에 보이는 목록 그대로: 파일 · 라벨 이름이 있는 버전, 점수가 높은 6개 · 외 n은 모델 탭) · 단계 일곱 · 누가 무엇을(LLM · 규칙 · 사람)
  [만들기]는 워크플로우를 만들고 LLM이 짜기 시작한 그 워크플로우 화면으로 간다. 시험 데이터 넣기는 아직 없어 버튼만 둔다(data-todo).
-->
<script setup lang="ts">
import { ArrowLeft, FileUp, LoaderCircle, Sparkles } from '@lucide/vue'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { RouterLink, useRouter } from 'vue-router'

import { openConnectionSettings } from '@/system/connections/connections'
import { errorMessage, isAbortError } from '@/system/http'
import { isConnected } from '@/system/readiness'
import { Button } from '@/system/ui/button'
import { Skeleton } from '@/system/ui/skeleton'

import { createFlow, listCandidates } from '@/studio/api'
import type { CandidateRead } from '@/studio/types'

// 워크플로우를 이루는 단계 종류(LLM은 이 안에서만 고른다)
const STEP_KINDS = ['입구', '다듬기', '분류', '갈림', '바꾸기', '사람 확인', '출구']
// 누가 무엇을 하나
const ROLES = [
  { who: 'LLM', what: '요청 읽기 · 버전 고르기 · 단계 짜기 · 표 채우기 · 물어보기 · 보고' },
  { who: '규칙', what: '모양 검사 · 버전 막기(파일 · 장치) · 시험 · 문턱 계산 · 웹훅 시험' },
  { who: '사람', what: '요청 · 물으면 답하기 · [배포] · [되돌리기]' },
]
// 버전 후보를 이만큼만 보이고 나머지는 모델 탭에서 본다(점수가 높은 것부터)
const SHOWN_CANDIDATES = 6
// 요청 칸에 보이는 예시
const PLACEHOLDER = '예: 고객 문의가 API로 들어오면 유형을 나눠서 담당 팀 웹훅으로 보내 줘. 헷갈리는 문의는 사람이 먼저 보게 해 줘.'

const router = useRouter()
const request = ref('')
const sending = ref(false)
const sendError = ref<string | null>(null)
const usable = ref<CandidateRead[] | null>(null)
const error = ref<string | null>(null)
const controller = new AbortController()
onMounted(async () => {
  try {
    usable.value = await listCandidates(controller.signal)
  } catch (failure) {
    if (!isAbortError(failure)) error.value = errorMessage(failure)
  }
})
onBeforeUnmount(() => controller.abort())
const isLlmOn = computed(() => isConnected('llm'))
const shown = computed(() => (usable.value ?? []).slice(0, SHOWN_CANDIDATES))
const hiddenCount = computed(() => Math.max(0, (usable.value?.length ?? 0) - SHOWN_CANDIDATES))

async function make(): Promise<void> {
  sending.value = true
  sendError.value = null
  try {
    const flow = await createFlow(request.value.trim())
    await router.push({ name: 'studio-flow', params: { id: flow.id } })
  } catch (failure) {
    sendError.value = errorMessage(failure)
  } finally {
    sending.value = false
  }
}
</script>

<template>
  <div class="space-y-3" data-studio-request>
    <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
      <RouterLink :to="{ name: 'studio-flows' }" class="inline-flex items-center gap-1 text-ui text-muted-foreground hover:text-foreground">
        <ArrowLeft class="size-4" />워크플로우
      </RouterLink>
      <b class="text-title font-semibold">새 워크플로우</b>
    </div>

    <div class="grid items-start gap-3 @min-[56rem]:grid-cols-2">
      <section class="card overflow-hidden" aria-label="요청">
        <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-2 pr-3.5 pl-[18px]">
          <h2 class="text-body font-semibold">요청</h2>
          <span class="text-meta text-muted-foreground">하고 싶은 일 · 말로</span>
        </div>
        <div class="grid gap-3 px-[18px] py-3">
          <textarea
            v-model="request"
            rows="5"
            :placeholder="PLACEHOLDER"
            class="w-full rounded-lg border border-input bg-card px-3 py-2 text-ui leading-[1.7] outline-none placeholder:text-subtle-foreground focus:border-ring focus:ring-3 focus:ring-ring/22"
            aria-label="요청"
            data-field="studio-request"
          />
          <div class="flex flex-wrap items-center gap-2">
            <span class="text-meta text-muted-foreground">시험 데이터(선택)</span>
            <!-- 기능 미구현: 사용자와 함께 구현 -->
            <Button variant="outline" size="xs" data-todo="studio-test-data"><FileUp />파일 고르기</Button>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              :disabled="sending || !request.trim() || !isLlmOn || !usable?.length"
              data-action="studio-make"
              @click="make"
            >
              <LoaderCircle v-if="sending" class="animate-spin" /><Sparkles v-else />만들기
            </Button>
            <span v-if="isLlmOn" class="text-meta text-muted-foreground">LLM 연결됨</span>
            <button v-else type="button" class="text-meta font-semibold text-warning-ink hover:underline" @click="openConnectionSettings()">
              LLM 미연결 · 설정 ↗
            </button>
            <span v-if="sendError" class="text-meta text-danger-ink">{{ sendError }}</span>
          </div>
        </div>
      </section>

      <section class="card overflow-hidden" aria-label="LLM이 쓰는 것">
        <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-2 pr-3.5 pl-[18px]">
          <h2 class="text-body font-semibold">LLM이 쓰는 것</h2>
          <span class="text-meta text-muted-foreground">TADA와 같은 버전 · 단계 일곱</span>
        </div>
        <div class="grid gap-3 px-[18px] py-3">
          <span class="text-meta text-muted-foreground">버전 후보 {{ usable?.length ?? 0 }}</span>
          <div v-if="error" class="text-ui text-danger-ink">{{ error }}</div>
          <Skeleton v-else-if="!usable" class="h-16 w-full" />
          <span v-else-if="usable.length === 0" class="text-ui text-muted-foreground">없음 · TADA에서 학습</span>
          <ul v-else class="m-0 grid list-none gap-1.5 p-0" data-studio-candidates>
            <li v-for="candidate in shown" :key="candidate.id" class="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-ui">
              <b class="font-semibold">{{ candidate.name }}</b>
              <span class="text-meta text-muted-foreground">
                {{ candidate.base_model.split('/').pop() }} · F1 {{ candidate.score?.toFixed(3) ?? '—' }} · 라벨 {{ candidate.labels.length }}
              </span>
              <span
                v-if="candidate.loaded"
                class="inline-flex h-[18px] items-center rounded-[5px] bg-success/10 px-1.5 text-[11px] font-semibold text-success-ink"
              >로드됨</span>
            </li>
            <li v-if="hiddenCount">
              <RouterLink :to="{ name: 'studio-models' }" class="text-meta font-semibold text-accent-foreground hover:underline">
                외 {{ hiddenCount }} · 모델
              </RouterLink>
            </li>
          </ul>
          <span class="text-meta text-muted-foreground">단계</span>
          <span class="flex flex-wrap gap-1">
            <span
              v-for="kind in STEP_KINDS"
              :key="kind"
              class="inline-flex h-5 items-center rounded-md bg-muted px-[7px] text-meta font-semibold text-muted-foreground"
            >{{ kind }}</span>
          </span>
          <span class="text-meta text-muted-foreground">누가 무엇을</span>
          <dl class="m-0 grid grid-cols-[40px_minmax(0,1fr)] gap-x-3 gap-y-1.5 text-ui">
            <template v-for="role in ROLES" :key="role.who">
              <dt class="text-muted-foreground">{{ role.who }}</dt>
              <dd class="m-0">{{ role.what }}</dd>
            </template>
          </dl>
        </div>
      </section>
    </div>
  </div>
</template>
