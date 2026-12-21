// 상세 화면 주소와 상위 탭의 연결을 확인한다.
import assert from 'node:assert/strict'
import test from 'node:test'
import { datasetSection } from '../src/system/datasetNavigation.ts'

for (const [section, tabs] of Object.entries({
  diagnosis: ['diagnosis', 'labels', 'validation'],
  data: ['data', 'corpus', 'splits', 'trash', 'imports'],
  work: ['work', 'review', 'suggestions'],
  training: ['training'],
  models: ['models', 'model', 'models-preview', 'models-try', 'models-eval'],
  activity: ['activity'],
})) {
  test('기존 상세 경로의 상위 메뉴 · ' + section, () => {
    for (const tab of tabs) assert.equal(datasetSection(tab), section, tab)
  })
}
