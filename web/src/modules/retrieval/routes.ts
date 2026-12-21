// 검색 모듈의 화면 주소. 모두 /retrieval으로 시작한다(#/retrieval/...).
//   #/retrieval/new               새 데이터셋 가져오기. ?source=file 또는 ?source=huggingface로 가져올 곳을 미리 고른다.
//   #/retrieval/<id>              데이터셋 화면. 첫 탭인 진단으로 보낸다.
//   #/retrieval/<id>/add          데이터 추가: 가져오기 네 단계로 이 데이터셋에 더한다(ImportPage).
//   #/retrieval/<id>/diagnosis    진단 탭. ?stage=1|2|3 이면 그 단계 카드를 보인다.
//   #/retrieval/<id>/data         데이터 탭. 질의 · 문서 · 지도 보기와 거르기 · 쪽 · 연 줄은 주소 뒤 ?에 둔다(data/filters.ts).
//   #/retrieval/<id>/suggestions  제안 탭 (거짓 오답 · 빠진 정답 · 정답 의심)
//   #/retrieval/<id>/splits       분할 탭 (질의의 분할: 카드 · 출처 × 분할 · 기록 · 나누기)
//   #/retrieval/<id>/corpus       코퍼스 탭 (원문 → 조각 → 같은 글 · 정답 모양). 목록 · 고른 것 · 패널은 주소 뒤 ?에 둔다(corpus/state.ts).
//   #/retrieval/<id>/trash        휴지통 탭
//   #/retrieval/<id>/imports      가져온 기록 탭
//   학습 모드 (머리 줄의 [데이터 | 학습 | 모델]로 오간다, meta.mode = 'training'): 검색 임베딩을 학습한다.
//   #/retrieval/<id>/training         진행 탭(학습 준비 · 학습 상태 · 버전 목록). 고른 버전은 ?model=
//   모델 모드 (meta.mode = 'models'): 학습한 결과(버전)를 보고 쓰고 지운다.
//   #/retrieval/<id>/models           버전 탭(이 데이터의 리더보드: nDCG@10 · Recall@10 · MRR@10 · 베이스 줄)
//   #/retrieval/<id>/models/<번호>    버전 페이지(지표 · 정답 순위 · 묶음별 · 평가 결과 · 학습 · 파일)
//   #/retrieval/<id>/models/preview   검색 시험(본문 찾기 · 기본 임베딩 · 질문 직접 나누기)
//   #/retrieval/<id>/models/try       써 보기 탭(버전을 로드해 질의 하나로 문서를 찾음, ?model=)
// 번호가 숫자가 아니면 '없는 화면'으로 간다.
import type { RouteRecordRaw } from 'vue-router'

const CorpusTab = () => import('@/modules/retrieval/pages/CorpusTab.vue')
const SplitsTab = () => import('@/modules/retrieval/pages/SplitsTab.vue')
const DataTab = () => import('@/modules/retrieval/pages/DataTab.vue')
const DatasetLayout = () => import('@/modules/retrieval/pages/DatasetLayout.vue')
const DiagnosisTab = () => import('@/modules/retrieval/pages/DiagnosisTab.vue')
const ImportPage = () => import('@/modules/retrieval/pages/ImportPage.vue')
const ImportsTab = () => import('@/modules/retrieval/pages/ImportsTab.vue')
const ModelPage = () => import('@/modules/retrieval/pages/ModelPage.vue')
const ModelsTab = () => import('@/modules/retrieval/pages/ModelsTab.vue')
const ModelsEvalTab = () => import('@/modules/retrieval/pages/ModelsEvalTab.vue')
const ModelsTryTab = () => import('@/modules/retrieval/pages/ModelsTryTab.vue')
const SearchPreviewTab = () => import('@/modules/retrieval/pages/SearchPreviewTab.vue')
const SuggestionsTab = () => import('@/modules/retrieval/pages/SuggestionsTab.vue')
const TrainingRunTab = () => import('@/modules/retrieval/pages/TrainingRunTab.vue')
const TrashTab = () => import('@/modules/retrieval/pages/TrashTab.vue')

// 학습 · 모델 모드의 탭 표시 (DatasetLayout이 머리 · 탭 · 에이전트를 그 모드로 바꾼다)
const TRAINING = { mode: 'training' }
const MODELS = { mode: 'models' }

export const routes: RouteRecordRaw[] = [
  { path: '/retrieval/new', name: 'retrieval-new', component: ImportPage },
  { path: '/retrieval/:datasetId(\\d+)/add', name: 'retrieval-add', component: ImportPage },
  {
    path: '/retrieval/:datasetId(\\d+)',
    component: DatasetLayout,
    children: [
      {
        path: 'work',
        name: 'retrieval-work',
        component: () => import('@/system/pages/DatasetWorkPage.vue'),
        props: {
          steps:
            '문서 정리부터 질문 만들기, 정답 확인과 오답 검토까지 진행합니다. 문서 나누기와 질문 생성은 허락을 받고 실행합니다.',
          tasks: [
            { title: '문서 정리', detail: '문서 길이와 반복 문구, 깨진 글자를 확인합니다.', path: 'diagnosis?stage=1' },
            { title: '문서 나누기', detail: '긴 문서의 구간과 학습에 사용할 내용을 확인합니다.', path: 'corpus' },
            {
              title: '질문과 정답 연결',
              detail: '질문별로 정답을 확인하거나 새 질문을 추가합니다.',
              path: 'data?view=queries',
            },
            {
              title: '질문 파일 가져오기',
              detail: '이미 준비한 질문과 정답 문서가 있으면 기존 데이터에 추가합니다.',
              path: 'add',
            },
            {
              title: '비슷한 오답 찾기',
              detail: '정답과 구분하기 어려운 문서를 찾아 오답 후보로 검토합니다.',
              path: 'diagnosis?stage=3',
            },
            { title: '수정 제안', detail: '뜻 분석에서 발견한 정답과 오답 후보를 검토합니다.', path: 'suggestions' },
          ],
          offlineRules: true,
        },
      },
      {
        path: 'activity',
        name: 'retrieval-activity',
        component: () => import('@/system/pages/DatasetActivityPage.vue'),
      },
      { path: '', name: 'retrieval-dataset', redirect: { name: 'retrieval-diagnosis' } },
      { path: 'diagnosis', name: 'retrieval-diagnosis', component: DiagnosisTab },
      { path: 'data', name: 'retrieval-data', component: DataTab },
      { path: 'knowledge', name: 'retrieval-knowledge', component: () => import('@/modules/retrieval/pages/KnowledgeTab.vue') },
      { path: 'suggestions', name: 'retrieval-suggestions', component: SuggestionsTab },
      { path: 'corpus', name: 'retrieval-corpus', component: CorpusTab },
      { path: 'splits', name: 'retrieval-splits', component: SplitsTab },
      { path: 'trash', name: 'retrieval-trash', component: TrashTab },
      { path: 'imports', name: 'retrieval-imports', component: ImportsTab },
      { path: 'training', name: 'retrieval-training', component: TrainingRunTab, meta: TRAINING },
      { path: 'models', name: 'retrieval-models', component: ModelsTab, meta: MODELS },
      { path: 'models/preview', name: 'retrieval-models-preview', component: SearchPreviewTab, meta: MODELS },
      { path: 'models/try', name: 'retrieval-models-try', component: ModelsTryTab, meta: MODELS },
      { path: 'models/eval', name: 'retrieval-models-eval', component: ModelsEvalTab, meta: MODELS },
      { path: 'models/:number(\\d+)', name: 'retrieval-model', component: ModelPage, meta: MODELS },
    ],
  },
]
