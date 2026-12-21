// 검색 학습 에이전트를 시스템의 에이전트 창(HelperPanel)에 잇는 것. 학습 모드에서 [학습 에이전트]가 연다.
// 시작은 학습 에이전트가 권한 장치 · 자동 설정으로 한 번 학습한다(학습 모드의 진행 탭에서 장치 · 설정을 고를 수 있다).
// 데이터를 고치지 않으므로 되돌리기 · 남은 것 · AI로 고치기는 없다.
import type { HelperApi, PlanStep } from '@/system/helper/useHelper'
import { ApiError } from '@/system/http'

import { getTraining, getTrainingHelper, startTraining } from '@/modules/retrieval/api'

export const trainingHelperApi: HelperApi = {
  getHelper: getTrainingHelper,
  async startHelper(datasetId) {
    const state = await getTraining(datasetId)
    if (state.plan.blocked) throw new ApiError(state.plan.blocked, 422)
    if (state.plan.split_leaks)
      throw new ApiError('학습과 평가에 겹치는 질문이 있습니다. 학습 준비에서 분할을 먼저 확인하세요.', 422)
    const device =
      state.plan.devices.find((row) => row.recommended && row.fit !== 'no') ??
      state.plan.devices.find((row) => row.fit !== 'no')
    if (!device) throw new ApiError('학습할 장치가 없습니다.', 422)
    return startTraining(datasetId, { device: device.key })
  },
  undoHelper: async () => {
    throw new ApiError('학습 에이전트는 데이터를 고치지 않아 되돌릴 것이 없습니다.', 422)
  },
  getLeft: async () => ({ items: [] }),
  startFix: async () => {
    throw new ApiError('학습 에이전트에는 AI로 고치기가 없습니다.', 422)
  },
  holdRoute: (datasetId, text) => ({ name: 'retrieval-data', params: { datasetId }, query: { q: text } }),
  leftRoute: (datasetId) => ({ name: 'retrieval-diagnosis', params: { datasetId } }),
  needsLlm: false,
  hasLeft: false,
  intro: {
    does: '메모리 확인 → 베이스 재기 → 대조 학습 → 평가 질의로 순위',
    applies: '버전 하나 · 데이터는 그대로',
    connections: [],
  },
}

export const TRAINING_PLAN_STEPS: PlanStep[] = [
  { title: '계획' },
  { title: '메모리 확인' },
  { title: '베이스 재기' },
  { title: '학습' },
  { title: '보고' },
]
