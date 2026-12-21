// 분류 모듈의 화면 주소. 모두 /classification으로 시작한다(#/classification/...).
//   #/classification/new               새 데이터셋 가져오기. ?source=file 또는 ?source=huggingface로 가져올 곳을 미리 고른다.
//   #/classification/<id>              데이터셋 화면. 첫 탭인 진단으로 보낸다.
//   #/classification/<id>/add          데이터 추가: 가져오기 네 단계로 이 데이터셋에 더한다(ImportPage).
//   #/classification/<id>/diagnosis    진단 탭
//   #/classification/<id>/data         데이터 탭. 거르기 · 쪽 · 연 문장은 주소 뒤 ?에 둔다(data/filters.ts).
//   #/classification/<id>/suggestions  제안 탭
//   #/classification/<id>/labels       라벨 탭
//   #/classification/<id>/splits       분할 탭
//   #/classification/<id>/trash        휴지통 탭. 쪽은 ?page=
//   #/classification/<id>/imports      가져온 기록 탭
//   학습 모드 (머리 줄의 [데이터 | 학습 | 모델]로 오간다, meta.mode = 'training'): 학습을 돌린다.
//   #/classification/<id>/training         진행 탭(학습 준비 · 되풀이 학습 · 버전 목록). 고른 버전은 ?model=
//   모델 모드 (meta.mode = 'models'): 학습한 결과(버전)를 보고 쓰고 지운다.
//   #/classification/<id>/models           버전 탭(이 데이터의 리더보드: 지표 넷 · 성능 순, 줄을 누르면 버전 페이지)
//   #/classification/<id>/models/<번호>    버전 페이지(지표 · 라벨별 · 혼동 · 평가 결과 ?set= · ?result= · ?bucket= · 학습 · 파일)
//   #/classification/<id>/models/try       써 보기 탭(버전을 로드해 문장 하나를 추론, ?model=)
//   옛 주소 training/models · training/try는 새 주소로, training/eval · training/wrong · models/wrong은 ?model=의 버전 페이지
//   (평가 결과를 평가셋 · 교차 검증의 틀림으로 골라 둔 채, 버전이 없으면 버전 탭)로 보낸다.
// 번호가 숫자가 아니면 '없는 화면'으로 간다.
import type { RouteLocation, RouteLocationRaw, RouteRecordRaw } from 'vue-router'

const DataTab = () => import('@/modules/classification/pages/DataTab.vue')
const DatasetLayout = () => import('@/modules/classification/pages/DatasetLayout.vue')
const DiagnosisTab = () => import('@/modules/classification/pages/DiagnosisTab.vue')
const ImportPage = () => import('@/modules/classification/pages/ImportPage.vue')
const ImportsTab = () => import('@/modules/classification/pages/ImportsTab.vue')
const LabelsTab = () => import('@/modules/classification/pages/LabelsTab.vue')
const SplitsTab = () => import('@/modules/classification/pages/SplitsTab.vue')
const SuggestionsTab = () => import('@/modules/classification/pages/SuggestionsTab.vue')
const ModelsTab = () => import('@/modules/classification/pages/ModelsTab.vue')
const ModelsEvalTab = () => import('@/modules/classification/pages/ModelsEvalTab.vue')
const ModelsTryTab = () => import('@/modules/classification/pages/ModelsTryTab.vue')
const TrainingRunTab = () => import('@/modules/classification/pages/TrainingRunTab.vue')
const ModelPage = () => import('@/modules/classification/pages/ModelPage.vue')
const TrashTab = () => import('@/modules/classification/pages/TrashTab.vue')

/** 옛 틀린 것 · 평가셋 주소를 ?model=의 버전 페이지(평가 결과를 골라 둔 채)로, 버전이 없으면 버전 탭으로. */
function resultsOf(to: RouteLocation, choice: Record<string, string>): RouteLocationRaw {
  const { model, bucket } = to.query
  if (typeof model !== 'string' || !/^\d+$/.test(model)) return { name: 'classification-models', params: to.params }
  const query = typeof bucket === 'string' ? { ...choice, bucket } : choice
  return { name: 'classification-model', params: { ...to.params, number: model }, query }
}

// 학습 · 모델 모드의 탭 표시 (DatasetLayout이 머리 · 탭 · 에이전트를 그 모드로 바꾼다)
const TRAINING = { mode: 'training' }
const MODELS = { mode: 'models' }

export const routes: RouteRecordRaw[] = [
  { path: '/classification/new', name: 'classification-new', component: ImportPage },
  { path: '/classification/:datasetId(\\d+)/add', name: 'classification-add', component: ImportPage },
  {
    path: '/classification/:datasetId(\\d+)',
    component: DatasetLayout,
    children: [
      {
        path: 'work',
        name: 'classification-work',
        component: () => import('@/system/pages/DatasetWorkPage.vue'),
        props: {
          steps: '중복 문장과 서로 다른 라벨을 확인하고, 잘못 분류된 문장과 부족한 라벨을 검토합니다.',
          tasks: [
            {
              title: '중복 문장 정리',
              detail: '같은 문장을 묶어서 남길 항목을 정합니다.',
              path: 'data?problem=duplicate',
            },
            {
              title: '라벨 충돌 확인',
              detail: '문장은 같지만 라벨이 다른 항목을 검토합니다.',
              path: 'data?problem=conflict',
            },
            { title: '라벨 관리', detail: '라벨별 분포와 이름을 살펴봅니다.', path: 'labels' },
            { title: '수정 제안', detail: '뜻이 비슷한 문장과 의심되는 라벨을 확인합니다.', path: 'suggestions' },
            { title: '문장 직접 수정', detail: '전체 목록에서 문장을 열어 글과 라벨을 수정합니다.', path: 'data' },
          ],
          offlineRules: false,
        },
      },
      {
        path: 'activity',
        name: 'classification-activity',
        component: () => import('@/system/pages/DatasetActivityPage.vue'),
      },
      { path: '', name: 'classification-dataset', redirect: { name: 'classification-diagnosis' } },
      { path: 'diagnosis', name: 'classification-diagnosis', component: DiagnosisTab },
      { path: 'data', name: 'classification-data', component: DataTab },
      { path: 'suggestions', name: 'classification-suggestions', component: SuggestionsTab },
      { path: 'labels', name: 'classification-labels', component: LabelsTab },
      { path: 'splits', name: 'classification-splits', component: SplitsTab },
      { path: 'trash', name: 'classification-trash', component: TrashTab },
      { path: 'imports', name: 'classification-imports', component: ImportsTab },
      { path: 'training', name: 'classification-training', component: TrainingRunTab, meta: TRAINING },
      { path: 'models', name: 'classification-models', component: ModelsTab, meta: MODELS },
      { path: 'models/try', name: 'classification-models-try', component: ModelsTryTab, meta: MODELS },
      { path: 'models/eval', name: 'classification-models-eval', component: ModelsEvalTab, meta: MODELS },
      { path: 'models/:number(\\d+)', name: 'classification-model', component: ModelPage, meta: MODELS },
      { path: 'models/wrong', redirect: (to) => resultsOf(to, { set: 'cv', result: 'wrong' }) },
      { path: 'training/eval', redirect: (to) => resultsOf(to, {}) },
      {
        path: 'training/models',
        redirect: (to) => ({ name: 'classification-models', params: to.params, query: to.query }),
      },
      { path: 'training/wrong', redirect: (to) => resultsOf(to, { set: 'cv', result: 'wrong' }) },
      {
        path: 'training/try',
        redirect: (to) => ({ name: 'classification-models-try', params: to.params, query: to.query }),
      },
    ],
  },
]
