<!--
  스튜디오의 뿌리: 툴팁 · 알림을 두고 스튜디오 틀(StudioLayout)을 그린다.
  켤 때 /readyz 묻기를 시작한다(LLM 연결 상태). TADA의 작업 알림 · ⌘K는 두지 않는다(따로 된 서비스).
  LLM 연결은 TADA의 설정 › 시스템 모델을 새 탭으로 연다.
-->
<script setup lang="ts">
import { setLucideProps } from '@lucide/vue'
import { onMounted } from 'vue'

import Toaster from '@/system/layout/Toaster.vue'
import { startReadinessPolling } from '@/system/readiness'
import { TooltipProvider } from '@/system/ui/tooltip'

import StudioLayout from '@/studio/StudioLayout.vue'

// 툴팁이 뜨기까지 기다리는 시간(밀리초). TADA와 같다.
const TOOLTIP_DELAY_MS = 200

// 아이콘 선 굵기. TADA와 같다.
setLucideProps({ strokeWidth: 1.75 })

onMounted(startReadinessPolling)
</script>

<template>
  <TooltipProvider :delay-duration="TOOLTIP_DELAY_MS">
    <StudioLayout />
    <Toaster />
  </TooltipProvider>
</template>
