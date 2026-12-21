<!--
  검색 모델 모드 · 써 보기 탭(#/retrieval/<id>/models/try?model=<버전>): 버전을 메모리에 로드해 질의 하나로 문서를 찾아 본다.
    왼쪽  버전(파일 있는 다 학습한 버전, 처음엔 주소의 버전 → 로드된 버전 → 가장 좋은 버전) · 버전 로드 한 줄(LoadBar) ·
          질의(적거나 [평가셋에서] 하나 꺼냄) · [검색] · 최근(이 창에서 넣은 질의, 저장 안 함)
    오른쪽 결과: 질의가 데이터에 있으면 평가 질의 · 학습 질의(판정을 붙인다) · 없으면 데이터에 없음 · 토큰 · 잘림 ·
          문서 풀(학습 때 n · 지금 n, 다르면 '학습 뒤 문서 바뀜') · 시간 → 위 10(순위 · 점수 · 판정 칩 · 문서 글)
  찾기는 POST /api/v1/retrieval/datasets/{id}/training/models/{n}/search(학습이 끝날 때 저장한 문서 벡터에서).
  [평가셋에서]는 그 버전의 평가 결과(GET …/results)에서 질의 하나를 무작위로 꺼낸다.
-->
<script setup lang="ts">
import ModelDecision from '@/modules/retrieval/training/ModelDecision.vue'
import { FlaskConical, LoaderCircle, Search, Shuffle } from '@lucide/vue'
import { computed, ref } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'

import { fmt } from '@/system/format'
import { errorMessage } from '@/system/http'
import { shortBase } from '@/system/models/board'
import LoadBar from '@/system/models/LoadBar.vue'
import { loadedItems } from '@/system/models/loaded'
import { Button } from '@/system/ui/button'
import { NativeSelect } from '@/system/ui/native-select'

import { listModelResults, searchWithModel } from '@/modules/retrieval/api'
import GradeChip from '@/modules/retrieval/GradeChip.vue'
import { useTraining } from '@/modules/retrieval/training/useTraining'
import { scoreText } from '@/modules/retrieval/training/words'
import type { SearchAnswerRead } from '@/modules/retrieval/types'

// 최근에 넣은 질의를 이만큼 둔다(새것부터) · 찾을 위 문서 수
const RECENT_LIMIT = 8
const TOP = 10

interface TryRun {
  // 버전 번호 · 결과
  number: number
  answer: SearchAnswerRead
}

const route = useRoute()
const router = useRouter()
const datasetId = computed(() => Number(route.params.datasetId))
const { state } = useTraining(() => datasetId.value)

// 고를 수 있는 버전: 다 학습했고 파일이 있는 버전(새것부터)
const usable = computed(() => (state.value?.models ?? []).filter((model) => model.status === 'done' && model.has_files))
const loadedHere = computed(() => loadedItems.value.filter((item) => item.dataset_id === datasetId.value))
const picked = computed<number | null>(() => {
  const asked = Number(route.query.model)
  if (usable.value.some((model) => model.number === asked)) return asked
  const loaded = loadedHere.value.find((item) => usable.value.some((model) => model.number === item.number))
  if (loaded) return loaded.number
  return (usable.value.find((model) => model.number === state.value?.best) ?? usable.value[0])?.number ?? null
})
const pickedModel = computed(() => usable.value.find((model) => model.number === picked.value) ?? null)
const pickedLoaded = computed(() => loadedHere.value.find((item) => item.number === picked.value) ?? null)
const isReady = computed(() => pickedLoaded.value?.phase === 'ok')

function pick(value: string): void {
  void router.replace({ query: { ...route.query, model: value } })
}

const text = ref('')
const busy = ref(false)
const drawing = ref(false)
const error = ref<string | null>(null)
const runs = ref<TryRun[]>([])
const shown = ref<TryRun | null>(null)

async function draw(): Promise<void> {
  if (picked.value === null) return
  drawing.value = true
  error.value = null
  try {
    const first = await listModelResults(datasetId.value, picked.value, { limit: 1 })
    if (!first.total) return
    const offset = Math.floor(Math.random() * first.total)
    const page = await listModelResults(datasetId.value, picked.value, { limit: 1, offset })
    const row = page.rows[0]
    if (row) text.value = row.text
  } catch (failure) {
    error.value = errorMessage(failure)
  } finally {
    drawing.value = false
  }
}

async function search(): Promise<void> {
  if (picked.value === null || !text.value.trim() || !isReady.value) return
  busy.value = true
  error.value = null
  try {
    const answer = await searchWithModel(datasetId.value, picked.value, text.value, TOP)
    const run: TryRun = { number: picked.value, answer }
    runs.value = [run, ...runs.value].slice(0, RECENT_LIMIT)
    shown.value = run
  } catch (failure) {
    error.value = errorMessage(failure)
  } finally {
    busy.value = false
  }
}

/** 질의가 데이터에 있는지: 그 질의의 분할 이름 · 분할 없음 · 데이터에 없음 */
function whereText(answer: SearchAnswerRead): string {
  if (answer.query_id === null) return '데이터에 없음'
  return answer.split ? `분할 ${answer.split}` : '분할 없음'
}

/** 정답(판정 등급 1~3)의 첫 순위. 판정이 없거나 위에 정답이 없으면 null */
function firstPositive(answer: SearchAnswerRead): number | null {
  return answer.hits.find((hit) => hit.grade !== null && hit.grade >= 1)?.rank ?? null
}
</script>

<template>
  <div class="@container max-w-[1320px] space-y-3 px-6 py-6 xl:px-8" data-models-try>
    <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
      <b class="text-body font-semibold">질의 하나</b>
      <span class="text-ui text-muted-foreground">질의 → 문서 위 {{ TOP }}</span>
    </div>

    <div v-if="state && usable.length === 0" class="card p-6 text-center text-ui text-muted-foreground">
      사용 가능한 모델 파일이 없습니다.
      <RouterLink class="ml-2 font-semibold text-primary hover:underline" :to="{ name: 'retrieval-models-preview', params: { datasetId } }">
        학습 없이 검색 시험
      </RouterLink>
      <RouterLink
        class="ml-2 font-semibold text-primary hover:underline"
        :to="{ name: 'retrieval-training', params: { datasetId } }"
        >학습 계획 열기</RouterLink
      >
    </div>

    <div v-else class="grid items-start gap-3 @min-[62rem]:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <div class="grid content-start gap-3">
        <section class="card overflow-hidden" aria-label="버전">
          <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="text-body font-semibold">버전</h2>
            <span class="text-meta text-muted-foreground">파일 있음 {{ usable.length }}</span>
          </div>
          <div class="grid gap-2.5 px-[18px] py-3">
            <NativeSelect
              :model-value="picked === null ? '' : String(picked)"
              class="w-full"
              aria-label="버전"
              data-try-version
              @update:model-value="pick(String($event))"
            >
              <option v-for="model in usable" :key="model.number" :value="String(model.number)">
                {{ shortBase(model.base_model) }} #{{ model.number }} · nDCG@10 {{ scoreText(model.score) }}
              </option>
            </NativeSelect>
            <ModelDecision v-if="pickedModel" :comparison="pickedModel.metrics.comparison" />
            <LoadBar
              v-if="pickedModel"
              :dataset-id="datasetId"
              :number="pickedModel.number"
              module="retrieval"
              :has-files="pickedModel.has_files"
              done
              hide-try
            />
            <RouterLink v-if="isReady" class="text-ui font-medium text-primary hover:underline"
              :to="{name:'retrieval-models-preview', params:{datasetId}, query:{trained:picked}}">
              이 버전으로 원문과 핵심 사실 검색 →
            </RouterLink>
          </div>
        </section>

        <section class="card overflow-hidden" aria-label="질의">
          <div class="flex min-h-11 flex-wrap items-center gap-x-2.5 gap-y-1 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="text-body font-semibold">질의</h2>
            <span v-if="shown" class="text-meta text-muted-foreground">최대 {{ shown.answer.max_len }}토큰</span>
          </div>
          <div class="grid gap-2 px-[18px] py-3">
            <textarea
              v-model="text"
              rows="2"
              placeholder="질의"
              class="w-full rounded-lg border border-input bg-card px-3 py-2 text-ui leading-[1.7] outline-none placeholder:text-subtle-foreground focus:border-ring focus:ring-3 focus:ring-ring/22"
              aria-label="질의"
              data-field="try-text"
              @keydown.enter.exact.prevent="search"
            />
            <div class="flex flex-wrap items-center gap-2">
              <Button size="sm" :disabled="busy || !isReady || !text.trim()" data-action="try-search" @click="search">
                <LoaderCircle v-if="busy" class="animate-spin" /><Search v-else />검색
              </Button>
              <Button
                variant="quiet"
                size="sm"
                :disabled="drawing || picked === null"
                data-action="try-draw"
                @click="draw"
                ><Shuffle />평가셋에서</Button
              >
              <span v-if="!isReady" class="ml-auto text-meta text-muted-foreground">로드한 뒤</span>
            </div>
            <span v-if="error" class="text-meta text-danger-ink" data-try-error>{{ error }}</span>
          </div>
        </section>

        <section v-if="runs.length" class="card overflow-hidden" aria-label="최근">
          <div class="flex min-h-11 items-center gap-2.5 border-b py-2 pr-3.5 pl-[18px]">
            <h2 class="text-body font-semibold">최근</h2>
            <span class="text-meta text-muted-foreground">이 창에서 넣은 질의 · 저장 안 함</span>
          </div>
          <button
            v-for="(run, index) in runs"
            :key="index"
            type="button"
            class="grid w-full grid-cols-[minmax(0,1fr)_auto_44px] items-center gap-x-2.5 border-b px-[18px] py-2 text-left text-ui last:border-b-0 hover:bg-muted/60"
            :class="run === shown ? 'bg-accent/60 shadow-[inset_3px_0_0_var(--primary)]' : ''"
            data-try-run
            @click="shown = run"
          >
            <span class="min-w-0 truncate">{{ run.answer.text }}</span>
            <span class="text-meta text-muted-foreground">#{{ run.number }} · {{ whereText(run.answer) }}</span>
            <span
              class="text-right text-meta tabular-nums"
              :class="firstPositive(run.answer) === null ? 'text-subtle-foreground' : 'font-semibold'"
            >
              {{ firstPositive(run.answer) === null ? '—' : `${firstPositive(run.answer)}위` }}
            </span>
          </button>
        </section>
      </div>

      <section class="card overflow-hidden" aria-label="결과" data-try-result>
        <div class="flex min-h-11 flex-wrap items-center gap-2.5 border-b py-2 pr-3.5 pl-[18px]">
          <h2 class="inline-flex items-center gap-2 text-body font-semibold">
            <FlaskConical class="size-4 text-muted-foreground" />결과
          </h2>
          <span v-if="shown" class="text-meta tabular-nums text-muted-foreground">
            {{ whereText(shown.answer) }} · 질의 {{ shown.answer.tokens }}토큰<template v-if="shown.answer.cut">
              · 잘림 {{ shown.answer.cut }}</template
            >
            · 문서 {{ fmt(shown.answer.documents) }} 중 위 {{ shown.answer.hits.length }} ·
            {{ shown.answer.ms.toFixed(1) }}ms
          </span>
          <span
            v-if="shown && shown.answer.documents !== shown.answer.documents_now"
            class="inline-flex h-5 items-center rounded-md px-[7px] text-meta font-semibold text-warning-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--warning)_50%,transparent)]"
            data-try-docs-changed
            >학습 뒤 문서 바뀜 · 지금 {{ fmt(shown.answer.documents_now) }}</span
          >
        </div>
        <div v-if="!shown" class="px-[18px] py-10 text-center text-ui text-muted-foreground">
          {{ isReady ? '질의 → 검색' : '버전을 로드한 뒤 질의 → 검색' }}
        </div>
        <template v-else>
          <div
            class="grid grid-cols-[40px_64px_64px_minmax(0,1fr)] items-center gap-x-3 border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-[18px] text-meta font-semibold text-muted-foreground"
            style="height: 32px"
          >
            <span class="text-right">#</span><span>점수</span><span>판정</span><span>문서</span>
          </div>
          <div
            v-for="hit in shown.answer.hits"
            :key="hit.document_id"
            class="grid grid-cols-[40px_64px_64px_minmax(0,1fr)] items-center gap-x-3 border-b px-[18px] py-2 text-ui last:border-b-0"
            :class="hit.grade !== null && hit.grade >= 1 ? 'bg-accent/50' : ''"
            :data-try-hit="hit.rank"
          >
            <b class="text-right font-semibold tabular-nums">{{ hit.rank }}</b>
            <span class="tabular-nums text-muted-foreground">{{ hit.score.toFixed(3) }}</span>
            <span
              ><GradeChip v-if="shown.answer.query_id !== null" :grade="hit.grade" /><span
                v-else
                class="text-subtle-foreground"
                >—</span
              ></span
            >
            <span class="line-clamp-2">{{ hit.text }}</span>
          </div>
        </template>
      </section>
    </div>
  </div>
</template>
