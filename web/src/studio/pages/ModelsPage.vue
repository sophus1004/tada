<!--
  스튜디오 · 모델(/studio/#/models): TADA에서 학습한 버전을 TADA와 같은 정보로 본다(모델 정보는 공유).
    결론  버전 n · 파일 있음 n
    표    버전(데이터셋 #번호) · 모듈 · 베이스 모델 · 점수 · 파일 · 로드됨([로드] · [언로드], TADA와 같은 상태) ·
          [TADA ↗](TADA 모델 화면의 그 데이터셋, 새 탭)
  워크플로우에는 파일이 있는 버전만 쓸 수 있다. 학습 · 지우기는 TADA에서 한다.
-->
<script setup lang="ts">
import { ArrowUpRight, Info } from '@lucide/vue'
import { computed } from 'vue'

import { TADA_URL } from '@/system/apps'
import { fileSize, fmt } from '@/system/format'
import LoadBar from '@/system/models/LoadBar.vue'
import { Skeleton } from '@/system/ui/skeleton'

import { useVersions } from '@/studio/versions'
import { MODULE_WORDS } from '@/studio/words'

// 표의 칸
const ROW_GRID = 'grid grid-cols-[minmax(0,1.5fr)_56px_minmax(0,1fr)_56px_84px_minmax(0,1.3fr)_56px] items-center gap-3'

const { versions, usable, error } = useVersions()
const moduleName = (id: string): string => MODULE_WORDS[id] ?? id
const count = computed(() => versions.value?.length ?? 0)
</script>

<template>
  <div class="space-y-3" data-studio-models>
    <div class="flex flex-wrap items-baseline gap-x-3 gap-y-2">
      <b class="text-title font-semibold">버전 {{ fmt(count) }}</b>
      <span class="text-ui text-muted-foreground">파일 있음 {{ fmt(usable.length) }} · 워크플로우에 쓸 수 있음</span>
    </div>

    <div v-if="error" class="card p-4 text-ui text-danger-ink">{{ error }}</div>
    <Skeleton v-else-if="!versions" class="h-40 w-full" />
    <section v-else class="card overflow-hidden" aria-label="버전">
      <div
        class="border-b bg-[color-mix(in_oklab,var(--muted)_60%,var(--card))] px-[18px] py-2 text-meta font-semibold text-muted-foreground"
        :class="ROW_GRID"
      >
        <span>버전</span><span>모듈</span><span>베이스 모델</span><span class="text-right">점수</span><span>파일</span><span>로드됨</span><span></span>
      </div>
      <div v-if="versions.length === 0" class="px-6 py-10 text-center text-ui text-muted-foreground">없음 · TADA에서 학습</div>
      <div
        v-for="version in versions"
        :key="version.id"
        class="border-b px-[18px] py-2.5 text-ui last:border-b-0"
        :class="ROW_GRID"
        :data-studio-version="version.id"
      >
        <b class="truncate font-semibold">{{ version.dataset_name }} #{{ version.number }}</b>
        <span class="text-muted-foreground">{{ moduleName(version.module) }}</span>
        <span class="truncate font-mono text-meta">{{ version.base_model.split('/').pop() }}</span>
        <span class="text-right tabular-nums">{{ version.score?.toFixed(3) ?? '—' }}</span>
        <span v-if="version.has_files" class="tabular-nums text-muted-foreground">{{ fileSize(version.size_bytes) }}</span>
        <span v-else>
          <span class="inline-flex h-5 items-center rounded-md px-[7px] text-meta font-semibold text-warning-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--warning)_45%,transparent)]">없음</span>
        </span>
        <LoadBar
          compact
          :dataset-id="version.dataset_id"
          :number="version.number"
          :module="version.module"
          :has-files="version.has_files"
          :done="version.status === 'done'"
        />
        <a
          :href="`${TADA_URL}#/models?model=trained:${version.dataset_id}`"
          target="_blank"
          rel="noopener"
          class="inline-flex items-center justify-end gap-1 text-meta font-semibold text-accent-foreground hover:underline"
        >TADA<ArrowUpRight class="size-3.5" /></a>
      </div>
    </section>

    <div class="card flex flex-wrap items-center gap-2 px-[18px] py-2.5 text-ui text-muted-foreground">
      <Info class="size-3.5" />TADA 모델 화면과 같은 정보 · 학습 · 지우기는 TADA에서
    </div>
  </div>
</template>
