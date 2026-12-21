<!-- 인용문은 생성한 문장과 구분하고 실제 파일 행과 전체 원문으로 이어 준다. -->
<script setup lang="ts">
import { BookOpen } from '@lucide/vue'
import { Button } from '@/system/ui/button'
import SourcePositions from '@/modules/retrieval/data/SourcePositions.vue'
import type { Proof } from './api'

defineProps<{ proofs: Proof[] }>()
defineEmits<{ read: [proof: Proof] }>()
</script>
<template>
  <div v-for="(proof, i) in proofs" :key="i" class="space-y-1.5 border-l-2 pl-3" :class="proof.current ? 'border-primary/40' : 'border-warning-ink'">
    <blockquote class="whitespace-pre-wrap break-words leading-relaxed">{{ proof.quote }}</blockquote>
    <div class="flex flex-wrap items-center gap-2 text-meta text-muted-foreground">
      <Button v-if="proof.current" size="xs" variant="outline" @click="$emit('read', proof)"><BookOpen />원문 열기</Button>
      <b v-else class="text-warning-ink">이전 근거 · 현재 확인 불가</b>
      <span class="break-words">{{ proof.title || '제목 없음' }} #{{ proof.document_id }} · 버전 {{ proof.version }}</span>
    </div>
    <details class="text-meta text-muted-foreground">
      <summary class="cursor-pointer">{{ proof.sources.length ? '가져온 위치 ' + proof.sources.length + '곳' : '출처 정보' }} · {{ proof.start + 1 }}~{{ proof.end }}번째 글자</summary>
      <p v-if="proof.migrated || !proof.sources.length" class="mt-1">기존 자료에서 보존된 본문입니다. 이전 파일과 행 정보는 확인할 수 없습니다.</p>
      <SourcePositions :positions="proof.sources" :title="proof.title" />
    </details>
  </div>
</template>
