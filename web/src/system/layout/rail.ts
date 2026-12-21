// 사이드바를 아이콘 줄(rail)로 접는지. 창이 73.75rem(기본 글꼴에서 1180px) 이하면 접는다.
// 사이드바 폭(15.5rem · 접으면 3.75rem)과 이 경계는 rem이라 브라우저 확대 · 글꼴 크기를 따른다.
// 에이전트 창은 이 순서에 맞춘다(system/helper/HelperPanel.vue): 사이드바가 펼쳐진 동안은 본문 옆에 둘 수 있고,
// 겹치기는 사이드바가 제 규칙대로 접힌 뒤에만 온다. 모양은 globals.css의 rail: 변형이 바꾸고(두 곳의 경계가 같아야 한다),
// 이 값은 접혔을 때만 툴팁을 켜는 데 쓴다.
// 넓게 쓰는 화면(모델 그래프)은 useWideScreen()으로 열려 있는 동안만 창 폭과 상관없이 접는다(html[data-rail]).
import { useMediaQuery } from '@vueuse/core'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

const isNarrow = useMediaQuery('(max-width: 73.75rem)')
const isForced = ref(false)

export const isRail = computed(() => isNarrow.value || isForced.value)

/** 이 화면이 열려 있는 동안 사이드바를 아이콘 줄로 접는다(닫으면 되돌린다). */
export function useWideScreen(): void {
  onMounted(() => {
    isForced.value = true
    document.documentElement.dataset.rail = ''
  })
  onBeforeUnmount(() => {
    isForced.value = false
    delete document.documentElement.dataset.rail
  })
}
