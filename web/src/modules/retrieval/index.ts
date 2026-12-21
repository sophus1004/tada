// 검색 모듈: 질의 · 문서 · 판정(정답 · 하드 네거티브)으로 된 임베딩 · 리랭커 학습 데이터. system에 이 모양(TadaModule)으로 내놓는다.
import { FileSearch, Plus } from '@lucide/vue'

import { fmt } from '@/system/format'
import type { TadaModule } from '@/system/module'

import { mine, scanNegatives, scanRepeats, startAnalysis } from '@/modules/retrieval/api'
import { datasets, loadDatasets, loadFailed } from '@/modules/retrieval/datasets'
import HomeSection from '@/modules/retrieval/HomeSection.vue'
import { notifyJobFinished } from '@/modules/retrieval/jobEvents'
import { ANALYSIS_PHASE_NAMES } from '@/modules/retrieval/map/analysis'
import RecentCard from '@/modules/retrieval/RecentCard.vue'
import { routes } from '@/modules/retrieval/routes'

// 반복 구간 살피기의 단계 (repeats.py의 PHASE_*)
const SCAN_PHASE_NAMES = { sample: '표본', count: '반복 세기', refresh: '학습 글' }

const retrieval: TadaModule = {
  id: 'retrieval',
  name: '검색',
  workspace: {
    icon: FileSearch,
    color: 'bg-teal-500/12 text-teal-700 dark:text-teal-300',
    description: '문서와 질문을 연결하고 검색 모델 학습',
    failed: () => loadFailed.value,
    reload: loadDatasets,
    list: () =>
      datasets.value?.map((d) => ({
        ...d,
        dataView: !d.query_count && d.document_count ? 'documents' : undefined,
        size: `문서 ${fmt(d.document_count)}건 · 질의 ${fmt(d.query_count)}건`,
        hint: !d.document_count
          ? '문서 없음'
          : !d.query_count
            ? '질의 만들기 전'
            : `정답 연결 ${fmt(d.positive_count)}건`,
        ...(!d.document_count && { tab: 'add', action: '문서 추가' }),
      })) ?? null,
  },
  routes,
  HomeSection,
  RecentCard,
  commands: [{ label: '검색 데이터셋 가져오기', icon: Plus, to: '/retrieval/new' }],
  jobKinds: {
    knowledge: { name: 'AI 지식 정리', phases: { extract: '핵심 사실 찾기', relate: '관계 확인', compose: '업무별 안내 구성' } },
    // 가져오기는 끝나면(실패해도) 원본을 지우므로 다시 할 수 없다. 새로 가져온다.
    // 줄을 다 넣으면 반복 구간을 살피고 학습 글을 만든다(scan과 같은 단계).
    import: { name: '가져오기', phases: SCAN_PHASE_NAMES },
    scan: {
      name: '반복 구간 살피기',
      phases: SCAN_PHASE_NAMES,
      retry: async (job) => {
        if (job.dataset_id !== null) await scanRepeats(job.dataset_id)
      },
    },
    analysis: {
      name: '뜻 분석',
      phases: ANALYSIS_PHASE_NAMES,
      // 다시 하면 캐시에 남은 임베딩은 건너뛰고 이어서 계산한다.
      retry: async (job) => {
        if (job.dataset_id !== null) await startAnalysis(job.dataset_id)
      },
    },
    // 에이전트 실행(허락 뒤 이어 돌기 포함). 다시 하기는 에이전트 창의 [다시 시작]으로 한다.
    helper: { name: '에이전트' },
    mine: {
      name: '오답 찾기',
      phases: { embedding: '임베딩', ranking: '순위', judging: '판정 모델 확인', saving: '저장' },
      retry: async (job) => {
        if (job.dataset_id !== null) await mine(job.dataset_id)
      },
    },
    negative_scan: {
      name: '오답 훑기',
      phases: { embedding: '임베딩', judging: '판정 모델 확인' },
      retry: async (job) => {
        if (job.dataset_id !== null) await scanNegatives(job.dataset_id)
      },
    },
    export: { name: '내보내기', phases: { teacher: '교사 점수', writing: '쓰기' } },
    // 학습할 모델을 바꾸면 그 토크나이저로 문서 · 청크의 토큰을 다시 잰다.
    length: { name: '길이 재기' },
    // 검색 학습(한 번 학습). 단계 이름('메모리 확인' · '베이스 재기' · '학습 #2')은 백엔드가 적는다. 다시 하기는 학습 화면의 [새 학습]으로 한다.
    train: { name: '학습 에이전트' },
    // 모델 평가(버전 하나를 고른 장치에 로드해 대상마다 재고 언로드). 단계 이름('test · 찾기')은 백엔드가 적는다. 다시 하기는 평가 탭에서 칸을 골라 한다.
    model_eval: { name: '모델 평가' },
  },
  // 가져오기가 끝나면 새 데이터셋 · 수가 사이드바와 홈에 보이게 목록을 다시 읽는다.
  // 그 밖의 작업이 끝나면 데이터셋 화면(진단 · 제안 대기 수 · 데이터)이 다시 읽게 알린다.
  onJobFinished: (job) => {
    if (job.kind === 'import') void loadDatasets()
    notifyJobFinished(job)
  },
  // 모델 화면의 [데이터셋]은 모델 모드의 버전 탭(이 데이터로 학습한 버전들의 리더보드)으로 간다.
  modelsPath: (datasetId) => `/retrieval/${datasetId}/models`,
  // 버전 로드 한 줄의 [써 보기]: 모델 모드의 써 보기 탭에서 그 버전으로
  tryPath: (datasetId, number) => `/retrieval/${datasetId}/models/try?model=${number}`,
  itemName: '질의',
}

export default retrieval
