<!-- Tada 탭 아이콘과 같은 심벌을 화면에서도 사용한다. -->
<script setup lang="ts">
import mark from '../../brand/tada.svg'
defineProps<{ working?: boolean }>()
</script>

<template>
  <img :src="mark" alt="" aria-hidden="true" class="shrink-0" :class="{ working }" />
</template>

<style scoped>
@media (prefers-reduced-motion: no-preference) {
  .working { animation: signal 1.8s ease-in-out infinite; }
  @keyframes signal {
    40% { transform: translateY(-1.5px) rotate(-6deg); }
    60% { transform: translateY(-1.5px) rotate(5deg); }
  }
}
</style>
