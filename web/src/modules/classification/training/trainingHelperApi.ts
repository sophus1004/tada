// 학습 에이전트를 시스템의 에이전트 창(HelperPanel)에 잇는 것. 학습 모드에서 [학습 에이전트]가 연다.
// 시작은 학습 에이전트가 권한 장치 · 30분으로 되풀이 학습을 시작한다(학습 모드의 진행 탭에서 장치 · 시간을 고를 수 있다).
// 학습 에이전트의 고치기도 데이터 에이전트와 같은 변경 기록이라 되돌리기 API가 같다. 남은 것 · AI로 고치기는 없다.
import type { HelperApi, PlanStep } from '@/system/helper/useHelper'
import { ApiError } from '@/system/http'

import { getTraining, getTrainingHelper, startTraining, undoHelper } from '@/modules/classification/api'
import { dataRoute } from '@/modules/classification/diagnosis/checks'

export const trainingHelperApi: HelperApi = {
  getHelper: getTrainingHelper,
  async startHelper(datasetId) {
    const state = await getTraining(datasetId)
    const device = state.plan.devices.find((row) => row.recommended) ?? state.plan.devices[0]
    if (!device) throw new ApiError('학습할 장치가 없습니다.', 422)
    return startTraining(datasetId, { device: device.key, mode: 'auto', minutes: 30 })
  },
  undoHelper,
  getLeft: async () => ({ items: [] }),
  startFix: async () => {
    throw new ApiError('학습 에이전트에는 AI로 고치기가 없습니다.', 422)
  },
  holdRoute: (datasetId, text) => ({ name: 'classification-data', params: { datasetId }, query: { q: text } }),
  leftRoute: (datasetId) => dataRoute(datasetId, {}),
  needsLlm: false,
  hasLeft: false,
  intro: {
    does: '학습 → 틀린 것 나누기 → 데이터 탓 고치기 → 다시 학습',
    applies: '버전마다 · 나빠지면 되돌림 · 영구 삭제 없음',
    connections: ['decision_model'],
  },
}

export const TRAINING_PLAN_STEPS: PlanStep[] = [
  { title: '계획' },
  { title: '학습' },
  { title: '틀린 것 나누기' },
  { title: '데이터 탓 고치기' },
  { title: '보고' },
]
