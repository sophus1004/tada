<!-- 원문과 인용 상세가 같은 파일 및 행 정보를 표시한다. -->
<script setup lang="ts">
import type { SourcePositionRead } from '@/modules/retrieval/types'

defineProps<{ positions: SourcePositionRead[]; title: string }>()
</script>
<template>
  <div v-for="(source,j) in positions" :key="j" class="mt-1 break-all">
    가져오기 #{{ source.import_id }} · {{ source.name }} · {{ source.line }}행 · {{ source.field }}
    <span v-if="source.title && source.title !== title"> · {{ source.title }}</span>
    <span v-if="source.group"> · {{ source.group }}</span>
    <span v-if="source.key"> · 원문 키 {{ source.key }}</span>
    <span v-if="source.split"> · {{ source.split }}</span>
    <span v-if="!source.matches"> · 가져온 뒤 본문 변경</span>
    <p v-for="(value,key) in source.attributes" :key="key">{{ key }} · {{ value }}</p>
  </div>
</template>
