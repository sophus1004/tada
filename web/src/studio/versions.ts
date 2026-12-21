// 스튜디오가 쓰는 버전 목록: TADA에서 학습한 버전을 TADA와 같은 API(모델 그래프)에서 읽는다(모델 정보는 TADA와 공유).
// 다 학습한 버전만 고르고, 파일이 있는 버전(워크플로우에 쓸 수 있는 버전)을 먼저, 그 안에서 점수가 높은 버전부터 둔다.
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import { getGraph } from '@/system/api'
import { errorMessage, isAbortError } from '@/system/http'
import type { GraphVersionRead } from '@/system/types'

// 다 학습한 버전의 상태
const DONE = 'done'

export function useVersions() {
  const versions = ref<GraphVersionRead[] | null>(null)
  const error = ref<string | null>(null)
  let controller: AbortController | null = null

  async function load(): Promise<void> {
    controller?.abort()
    controller = new AbortController()
    try {
      const graph = await getGraph(controller.signal)
      versions.value = graph.versions
        .filter((version) => version.status === DONE)
        .sort(
          (a, b) =>
            Number(b.has_files) - Number(a.has_files) ||
            (b.score ?? -1) - (a.score ?? -1) ||
            a.dataset_name.localeCompare(b.dataset_name, 'ko') ||
            b.number - a.number,
        )
      error.value = null
    } catch (failure) {
      if (!isAbortError(failure)) error.value = errorMessage(failure)
    }
  }

  onMounted(() => void load())
  onBeforeUnmount(() => controller?.abort())

  // 워크플로우에 쓸 수 있는 버전(파일이 있는 버전)
  const usable = computed(() => versions.value?.filter((version) => version.has_files) ?? [])

  return { versions, usable, error, reload: load }
}
