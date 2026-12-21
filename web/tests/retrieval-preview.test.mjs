// 검색 시험 입력, 분해 및 원문 발췌의 표시 규칙을 확인한다.
import assert from 'node:assert/strict'
import test from 'node:test'

import { coverage, groupedEvidence, inputIssue, matchText, QUESTION_LIMIT } from '../src/modules/retrieval/preview.ts'
import { excerpt } from '../src/modules/retrieval/data/passage.ts'

test('원 질문은 필수이며 직접 나누기는 서로 다른 문구 2~3개만 받는다', () => {
  const check = (parts) => inputIssue({ text: '열람실 이용 시간과 비용', parts })
  assert.ok(inputIssue({ text: ' ', parts: [] }))
  assert.ok(inputIssue({ text: '질'.repeat(QUESTION_LIMIT + 1), parts: [] }))
  for (const bad of [['날짜'], ['시간', ' '], ['ABC ', ' abc'], ['1', '2', '3', '4']]) assert.ok(check(bad))
  for (const good of [[], ['시간', '비용'], ['시간', '비용', '날짜']]) assert.equal(check(good), '')
})

test('검색어 강조는 본문 찾기의 원 질문과 나눈 질문을 구별한다', () => {
  const result = { text: '이용 시간', parts: ['주말', '평일'], mode: 'literal' }
  assert.equal(matchText(result, { parts: [] }), '이용 시간')
  assert.equal(matchText(result, { parts: [2] }), '평일')
  assert.equal(matchText({ ...result, mode: 'semantic' }, { parts: [1] }), '')
  const text = '…İ <본문> 50%_OFF 할인'
  assert.deepEqual(excerpt(text, '50%_off'), { before: '…İ <본문> ', match: '50%_OFF', after: ' 할인' })
  assert.deepEqual(excerpt(text, ''), { before: text, match: '', after: '' })
})

test('검토본 인용은 같은 버전과 위치에서만 합치고 나눈 질문 번호를 보존한다', () => {
  const quote = { root_id: 5, revision: 1, start: 0, end: 4, part: 1 }
  const groups = groupedEvidence({ evidence: [
    quote, { ...quote, part: 2 }, { ...quote, part: 0 }, { ...quote, revision: 2 },
    { ...quote, root_id: 8 }, { ...quote, start: 1 },
  ] })
  assert.equal(groups.length, 4)
  assert.deepEqual([...groups[0].parts], [1, 2])
})

test('한 요구의 대체 근거는 한 번만 세고 각 요구는 따로 측정한다', () => {
  const rows = [1, 2, 3, 4].map(document_id => ({ document_id }))
  assert.equal(coverage(rows, [], 3), null)
  assert.equal(coverage(rows, [[1], []], 3), null)
  assert.equal(coverage(rows, [[1, 2], [4, 5]], 3), 1)
  assert.equal(coverage(rows, [[1, 2], [4, 5]], 5), 2)
})
