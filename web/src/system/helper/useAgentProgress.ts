// 작업 공간과 작업 이력에서 최신 에이전트 상태를 읽고 해당 실행의 상세 창으로 이동한다.
import { computed, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { listAgentProgress } from '@/system/api'
import type { AgentProgress, HelperRunStatus } from '@/system/types'
import { setHelperOpen } from './helperSignals'

const labels: Record<HelperRunStatus, string> = {
  running: '실행 중',
  asking: '승인 대기',
  stopped: '중지됨',
  failed: '실패',
  done: '완료',
}

export function agentLabel(run: AgentProgress) {
  return (run.kind === 'training' ? '학습 에이전트 ' : '데이터 에이전트 ') + labels[run.status]
}

// 목록에서는 진행 중인 모든 작업을 한 번에 읽고, 작업 이력에서는 해당 자료만 조회한다.
export function useAgentProgress(datasetId?: () => number) {
  const router = useRouter()
  const runs = ref<AgentProgress[]>([])
  const unavailable = ref(false)
  const byDataset = computed(() => {
    const groups = new Map<number, AgentProgress[]>()
    for (const run of runs.value) {
      const group = groups.get(run.dataset_id) ?? []
      group.push(run)
      groups.set(run.dataset_id, group)
    }
    return groups
  })
  watch(
    datasetId ?? (() => undefined),
    (id, _, cleanup) => {
      runs.value = []
      unavailable.value = false
      const controller = new AbortController()
      const { signal } = controller
      let timer: ReturnType<typeof setTimeout>
      cleanup(() => {
        controller.abort()
        clearTimeout(timer)
      })
      async function refresh() {
        try {
          const items = await listAgentProgress(id, signal)
          if (signal.aborted) return
          runs.value = items
          unavailable.value = false
        } catch {
          if (signal.aborted) return
          runs.value = []
          unavailable.value = true
        }
        timer = setTimeout(refresh, 10000)
      }
      void refresh()
    },
    { immediate: true },
  )

  // 이동은 에이전트 창만 연다. 대기 중인 요청은 사용자가 직접 승인한다.
  async function openAgent(path: string, kind: AgentProgress['kind'] = 'data') {
    const failure = await router.push(path + (kind === 'training' ? '/training' : '/diagnosis'))
    if (!failure) setHelperOpen(true)
  }
  return { runs, byDataset, unavailable, openAgent }
}
