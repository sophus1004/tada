// 원문 읽기에서 표시할 범위가 저장된 글의 실제 위치와 일치하는지 확인한다.
import assert from 'node:assert/strict'
import test from 'node:test'

import { literalOffsets, locatePassage, sourceOffsetInText } from '../src/modules/retrieval/data/passage.ts'

test('이모지 뒤에 반복된 인용문도 선택한 원문 위치에 맞춘다', () => {
  const text = '📚 안내. 안내.'
  assert.equal(sourceOffsetInText(text, 0), 0)
  assert.equal(sourceOffsetInText(text, 6), literalOffsets(text, '안내.')[1])
})

test('대소문자와 특수문자가 섞여도 글자 검색의 위치를 원래 본문에서 찾는다', () => {
  assert.deepEqual(literalOffsets('İ abc+ ABC+ abc', 'ABC+'), [2, 7])
  assert.deepEqual(literalOffsets('[.*]와 [.*]', '[.*]'), [0, 6])
  assert.deepEqual(literalOffsets('본문', ''), [])
})

test('나누기가 공백과 줄바꿈을 바꿔도 원문의 띄어쓰기와 문자를 그대로 표시한다', () => {
  const text = '  📖 첫줄\n\n  앞   문장.\r\n둘째  줄.   끝'
  const { start, end } = locatePassage(text, '앞 문장.\n둘째 줄.')
  assert.equal(text.slice(start, end), '앞   문장.\r\n둘째  줄.')
  assert.deepEqual(locatePassage('가나\n  다', '가나'), { start: 0, end: 2 })
})

test('고친 조각과 반복된 문장은 위치를 추측하지 않는다', () => {
  assert.equal(locatePassage('신청은 5일까지', '신청은 3일까지'), 'missing')
  assert.equal(locatePassage('신청 안내. 신청\n안내.', '신청 안내.'), 'multiple')
  assert.equal(locatePassage('가가가', '가가'), 'multiple')
  assert.equal(locatePassage('본문', '  '), 'missing')
})

test('정규식이나 태그처럼 보이는 내용도 글자 그대로 찾는다', () => {
  const text = '<글> 가격 [5,000]원 (.*) + 세금'
  const { start, end } = locatePassage(text, '[5,000]원 (.*) +')
  assert.equal(text.slice(start, end), '[5,000]원 (.*) +')
})
