// node --test web/tests/retrieval-guidance.test.mjs
import assert from 'node:assert/strict'
import test from 'node:test'

import {
  miningCounts,
  nextStep,
  recommendedGoal,
  relevantStage,
  savedGoal,
} from '../src/modules/retrieval/diagnosis/guidance.ts'

const ready = {
  goal: 'training',
  documents: 60,
  queries: 30,
  leaks: 0,
  checks: [],
  training: {
    plan: { train_queries: 27, eval_queries: 3, dev_queries: 0 },
    models: [],
  },
  llm: false,
  embedding: false,
}
const guide = (changes = {}) => nextStep({ ...ready, ...changes })
const issue = (key, stage = 2, grade = 'warn', view_count = 1) => ({ key, stage, grade, view_count })

test('저장한 선택을 존중하고 새 데이터에는 입력 형식과 실제 질문·오답에 맞는 목적을 추천한다', () => {
  const goals = { documents: 'index', pair: 'evaluation', mrc: 'evaluation', triplet: 'training', scored: 'training' }
  for (const [shape, expected] of Object.entries(goals)) {
    const data = { shape, query_count: shape === 'documents' ? 0 : 10, negative_count: 0 }
    assert.equal(recommendedGoal(data), expected)
  }
  for (const saved of ['index', 'evaluation', 'training']) assert.equal(savedGoal(saved), saved)
  for (const invalid of [null, '', 'invalid', '__proto__', 'toString']) assert.equal(savedGoal(invalid), null)
  assert.equal(recommendedGoal({ shape: 'documents', query_count: 3, negative_count: 2 }), 'training')
  assert.equal(recommendedGoal({ shape: 'triplet', query_count: 0, negative_count: 0 }), 'index')
})

test('문서가 없으면 어떤 목적에서도 문서를 먼저 안내한다', () => {
  for (const goal of ['training', 'index', 'evaluation']) assert.equal(guide({ goal, documents: 0 }).action, 'add')
})

test('문서만 있어도 본문을 찾고 임베딩이 있으면 원문 검색을 시험한다', () => {
  const index = { goal: 'index', queries: 0, training: null }
  assert.equal(guide(index).action, 'preview')
  assert.equal(guide(index).button, '본문 찾기')
  assert.equal(guide({ ...index, embedding: true }).button, '원문 검색 시험')
  assert.equal(guide({ ...index, checks: [issue('no_positive'), issue('no_negative', 3)] }).action, 'preview')
  assert.equal(guide({ ...index, checks: [issue('repeat', 1, 'warn', 0)] }).action, 'preview')
  assert.equal(guide({ ...index, checks: [issue('broken', 1, 'bad')] }).issue.key, 'broken')
})

test('상태 요약과 다음 행동은 같은 범위의 검사만 사용한다', () => {
  const stages = [1, 2, 3]
  assert.deepEqual(stages.filter((n) => relevantStage('index', n)), [1])
  assert.deepEqual(stages.filter((n) => relevantStage('evaluation', n)), [1, 2])
  assert.deepEqual(stages.filter((n) => relevantStage('training', n)), stages)
  const checks = [issue('false_negative', 3, 'bad')]
  assert.equal(guide({ goal: 'evaluation', checks }).action, 'beir')
  assert.equal(guide({ goal: 'training', checks }).action, 'review')
})

test('허락 대기와 실행 중인 작업을 먼저 보여 주고 자동으로 재시작하지 않는다', () => {
  const helper = { status: 'asking', steps: [{ title: '질문 만들기', status: 'ask' }] }
  assert.equal(guide({ helper }).action, 'helper')
  assert.match(guide({ helper }).title, /질문 만들기/)
  assert.equal(guide({ helper: { ...helper, status: 'running' } }).action, 'helper')
  assert.equal(guide({ helper: { ...helper, status: 'done' } }).action, 'train')
  const training = { run: { status: 'running', steps: [{ title: '기본 점수 측정', status: 'running' }] } }
  assert.match(guide({ goal: 'index', training }).title, /기본 점수 측정/)
})

test('질문이 없으면 연결 상태와 평가 목적에 맞춰 실제 질문 또는 TADA 에이전트로 보낸다', () => {
  assert.equal(guide({ queries: 0 }).action, 'add')
  assert.equal(guide({ queries: 0, llm: true }).action, 'helper')
  assert.equal(guide({ queries: 0, llm: true, goal: 'evaluation' }).action, 'add')
})

test('충돌, 정답 누락, 분할 중복 순서로 확인한다', () => {
  const missing = issue('no_positive', 2, 'bad')
  assert.equal(guide({ checks: [missing, issue('conflict')], leaks: 1 }).issue.key, 'conflict')
  assert.equal(guide({ checks: [missing], leaks: 1 }).issue.key, 'no_positive')
  assert.equal(guide({ leaks: 1 }).action, 'split')
})

test('학습 중에는 진행 상황으로 가고 질문 총개수 대신 검증을 뺀 계획에 따라 안내한다', () => {
  assert.equal(guide({ training: { run: { status: 'running' } }, leaks: 1 }).action, 'train')
  const small = { queries: 22, training: { plan: { train_queries: 19, dev_queries: 2, eval_queries: 1 } } }
  assert.equal(guide(small).action, 'split')
  assert.match(guide(small).title, /19개/)
  assert.equal(guide({ training: { plan: { train_queries: 30, eval_queries: 0 } } }).action, 'split')
  assert.equal(guide({ training: { plan: { train_queries: 19, eval_queries: 11 } } }).action, 'split')
  assert.equal(guide().action, 'train')
  const trained = { ...ready.training, models: [{ status: 'done' }] }
  assert.equal(guide({ training: trained }).action, 'models')
  assert.equal(guide({ training: { ...trained, data_changed: true } }).action, 'train')
})

test('학습 없이도 기본 모델로 평가하고 사용 가능한 모델이 없으면 평가 파일을 제안한다', () => {
  assert.equal(guide({ goal: 'evaluation' }).action, 'beir')
  const training = { ...ready.training, plan: { ...ready.training.plan, base_ready: true } }
  assert.equal(guide({ goal: 'evaluation', training }).action, 'evaluate')
  assert.equal(
    guide({ goal: 'evaluation', training: { ...training, plan: { ...training.plan, missing_packages: ['torch'] } } }).action,
    'beir',
  )
  assert.equal(
    guide({ goal: 'evaluation', training: { ...ready.training, models: [{ status: 'done', has_files: false }] } }).action,
    'beir',
  )
  assert.equal(
    guide({ goal: 'evaluation', training: { ...ready.training, models: [{ status: 'done', has_files: true }] } }).action,
    'evaluate',
  )
})

test('오답 자동 찾기는 선택 사항이며 후보 범위와 학습 수를 구분한다', () => {
  const checks = [issue('no_negative', 3)]
  assert.equal(guide({ checks }).action, 'train')
  assert.equal(guide({ checks, embedding: true }).action, 'mine')
  assert.deepEqual(miningCounts(20, 7, 4), { pool: 20, target: 7, used: 4 })
  assert.deepEqual(miningCounts(3, 7), { pool: 7, target: 7, used: undefined })
})
