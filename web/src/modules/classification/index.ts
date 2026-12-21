// 분류 모듈: 문장 한 건에 라벨 하나를 단 학습 데이터. system에 이 모양(TadaModule)으로 내놓는다.
import { Tags, Plus } from '@lucide/vue'

import { fmt } from '@/system/format'
import type { TadaModule } from '@/system/module'

import { notifyAnalysisFinished } from '@/modules/classification/analysisEvents'
import { startMap } from '@/modules/classification/api'
import { datasets, loadDatasets, loadFailed } from '@/modules/classification/datasets'
import HomeSection from '@/modules/classification/HomeSection.vue'
import { PHASE_NAMES } from '@/modules/classification/map/useSemanticMap'
import RecentCard from '@/modules/classification/RecentCard.vue'
import { routes } from '@/modules/classification/routes'

const classification: TadaModule = {
  id: 'classification',
  name: '분류',
  workspace: {
    icon: Tags,
    color: 'bg-violet-500/12 text-violet-600 dark:text-violet-300',
    description: '문장과 라벨을 정리하고 분류 모델 학습',
    failed: () => loadFailed.value,
    reload: loadDatasets,
    list: () =>
      datasets.value?.map((d) => ({
        ...d,
        size: `문장 ${fmt(d.record_count)}건`,
        hint: d.record_count ? `라벨 ${fmt(d.label_count)}개 · 학습 포함 ${fmt(d.included_count)}건` : '문장 없음',
        ...(!d.record_count && { tab: 'add', action: '데이터 추가' }),
      })) ?? null,
  },
  routes,
  HomeSection,
  RecentCard,
  commands: [{ label: '새 데이터셋 가져오기', icon: Plus, to: '/classification/new' }],
  jobKinds: {
    // 가져오기는 끝나면(실패해도) 원본을 지우므로 다시 할 수 없다. 새로 가져온다.
    import: { name: '가져오기' },
    // 에이전트 실행 · 허락 뒤 새 문장 만들기. 다시 하기는 에이전트 창의 [다시 시작]으로 한다.
    helper: { name: '에이전트' },
    helper_generate: { name: '에이전트 새 문장' },
    // 학습 에이전트의 학습 · 되풀이 학습. 단계 이름('학습 #2' · '틀린 것 나누기' …)은 백엔드가 적는다. 다시 하기는 학습 화면의 [새 학습]으로 한다.
    train: { name: '학습 에이전트' },
    // 모델 평가(버전 하나를 고른 장치에 로드해 대상마다 재고 언로드). 단계 이름('test · 찾기')은 백엔드가 적는다. 다시 하기는 평가 탭에서 칸을 골라 한다.
    model_eval: { name: '모델 평가' },
    // 내보내기는 창에서 다시 만든다.
    export: { name: '내보내기', phases: { writing: '쓰기' } },
    map: {
      name: '뜻 분석',
      phases: PHASE_NAMES,
      // 다시 하면 캐시에 남은 임베딩은 건너뛰고 이어서 계산한다.
      retry: async (job) => {
        if (job.dataset_id !== null) await startMap(job.dataset_id)
      },
    },
  },
  // 가져오기가 끝나면 새 데이터셋 · 건수가 사이드바와 홈에 보이게 목록을 다시 읽는다.
  // 뜻 분석이 끝나면 제안 탭 이름 옆 대기 수를 다시 읽게 알린다.
  onJobFinished: (job) => {
    if (job.kind === 'import') void loadDatasets()
    if (job.kind === 'map') notifyAnalysisFinished(job)
  },
  // 모델 화면의 [데이터셋]은 모델 모드의 버전 탭(이 데이터로 학습한 버전들의 리더보드)으로 간다.
  modelsPath: (datasetId) => `/classification/${datasetId}/models`,
  // 버전 로드 한 줄의 [써 보기]: 모델 모드의 써 보기 탭에서 그 버전으로
  tryPath: (datasetId, number) => `/classification/${datasetId}/models/try?model=${number}`,
  itemName: '문장',
}

export default classification
