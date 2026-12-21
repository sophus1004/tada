// 평가 에이전트를 시스템의 에이전트 창(HelperPanel)에 잇는 것: 평가 API(시작 · 되돌리기 · 허락 · 남은 것 · AI로 고치기)와
// 보류 카드의 [정하기] · 남은 것 줄의 → 주소, 작업 계획 카드(HelperSettings), 처음 화면에 보일 한 번 실행의 단계
// (백엔드 evaluation/helper.initial_steps와 같은 순서).
import type { HelperApi, PlanStep } from '@/system/helper/useHelper'

import {
  answerHelperPermission,
  fixHelper,
  getHelper,
  getHelperLeft,
  startHelper,
  undoHelper,
} from '@/modules/evaluation/api'
import HelperSettings from '@/modules/evaluation/HelperSettings.vue'

// 볼 실행이 따로 없는 검사 → 진단의 그 단계 카드
const DIAGNOSIS_KEYS: Record<string, string> = { failure_examples: '2' }

export const evaluationHelperApi: HelperApi = {
  getHelper,
  startHelper,
  undoHelper,
  answerPermission: (runId, approve) => answerHelperPermission(runId, approve),
  getLeft: getHelperLeft,
  startFix: (datasetId, keys, adds) => fixHelper(datasetId, keys, adds),
  settingsCard: HelperSettings,
  holdRoute: (datasetId, text) => ({ name: 'evaluation-data', params: { datasetId }, query: { q: text } }),
  // 진단의 검사 줄 → 와 같은 곳: 검토 큐. 실패 예 부족은 진단의 2 채점 카드
  leftRoute: (datasetId, item) => {
    const stage = DIAGNOSIS_KEYS[item.key]
    if (stage) return { name: 'evaluation-diagnosis', params: { datasetId }, query: { stage } }
    return { name: 'evaluation-review', params: { datasetId }, query: { check: item.key } }
  },
}

/** 처음 화면에 보일 한 번 실행의 단계. */
export const EVALUATION_PLAN_STEPS: PlanStep[] = [
  { title: '계획' },
  { title: '학습 데이터와 겹친 과제' },
  { title: '같은 과제' },
  { title: '도구 호출 형식' },
  { title: '갈린 판정 다시 보기' },
  { title: '정답 없는 어려운 판정' },
  { title: '실패 예 부족 · 허락', permission: true, key: 'failure_examples' },
  { title: '보고' },
]
