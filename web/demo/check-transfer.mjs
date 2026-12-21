// 실제 가져오기·내보내기 화면의 setup부터 내려받을 ZIP까지 검증한다. web에서 node demo/check-transfer.mjs
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import vue from '@vitejs/plugin-vue'
import { strFromU8, unzipSync } from 'fflate'
import { createServer } from 'vite'
import { createApp, effectScope, nextTick, proxyRefs, ssrContextKey } from 'vue'
import { beirZip } from './files.js'

const server = await createServer({
  configFile: false,
  plugins: [vue()],
  server: { middlewareMode: true, ws: false, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
})
const scope = effectScope()
try {
  const { default: Transfer } = await server.ssrLoadModule('/demo/Transfer.vue')
  const { route, state, prepare } = await server.ssrLoadModule('/demo/store.js')
  const { parseData, normalize } = await server.ssrLoadModule('/demo/data.js')
  const { trainingReadiness } = await server.ssrLoadModule('/demo/readiness.js')
  const app = createApp({}).provide(ssrContextKey, {})
  function open(path) {
    route.value = path
    prepare()
    return scope.run(() => app.runWithContext(() => proxyRefs(Transfer.setup({}, { expose() {} }))))
  }
  function download(vm) {
    vm.make()
    return unzipSync(beirZip(JSON.parse(vm.made.body)))
  }
  const lines = (bytes) => strFromU8(bytes).trim().split('\n')
  const csv = open('new/search')
  function load(text) {
    csv.text = text
    csv.parse()
    assert.equal(csv.error, '')
  }
  load('질문,본문,분할\n서울의 강은?,한강,test')
  assert(csv.valid)
  assert.deepEqual([csv.parsed[0].query, csv.parsed[0].text, csv.parsed[0].split], ['서울의 강은?', '한강', 'test'])

  load(
    'query,document,score,split\n서울의 강은?,한강,2,train\n서울의 강은?,아마존강,0,train\n한국의 수도는?,서울,3,test',
  )
  assert(csv.valid)
  const scored = csv.parsed
  assert.equal(scored.length, 2)
  assert.equal(scored[0].negative, '아마존강')
  assert.equal(scored[0].relevance, 2)
  assert.equal(scored[1].relevance, 3)
  assert(!trainingReadiness(scored).training.some((row) => row.text === '아마존강'))
  csv.mapping[csv.labels.indexOf('관련도')] = ''
  assert(!csv.valid)
  assert.match(csv.judgments.error, /점수 열/)
  load('question,body,relevance\n수도,서울,4')
  assert(!csv.valid)
  load('질문,본문,관련도\n수도,서울,1\n수도,서울,0')
  assert(!csv.valid)
  load('질문,본문,점수,분할\n수도,서울,0.9,dev\n수도,부산,0.2,test')
  assert(csv.valid)
  assert.deepEqual(
    csv.parsed.map((r) => [r.split, r.text, r.negative]),
    [
      ['validation', '서울', ''],
      ['test', '', '부산'],
    ],
  )
  assert.equal(trainingReadiness(csv.parsed).test.length, 0)
  const noAnswers = csv.parsed
  load('질의,정답,오답1,오답2\n수도,서울,대전,부산')
  assert.deepEqual([csv.parsed[0].negative, ...csv.parsed[0].moreNegatives], ['대전', '부산'])
  load('질문,본문,분할\n질문,문서,unknown')
  assert.equal(csv.unknownSplitCount, 1)
  assert(!csv.valid)
  csv.confirmed = true
  assert(csv.valid)
  state.added.push({ id: 'orphan', name: '정답 없음', kind: 'search', rows: noAnswers })
  const orphan = open('orphan/export/evaluate')
  assert.equal(orphan.output.length, 0)
  orphan.range = 'test'
  assert.equal(orphan.onlyZero, 1)
  assert.equal(orphan.missingDocuments, 0)
  assert.match(strFromU8(download(orphan)['qrels/test.tsv']), /\t0\n$/)
  state.added.push({ id: 'fallback', name: '검증만', kind: 'search', rows: [noAnswers[0]] })
  const fallback = open('fallback/export/evaluate')
  assert.equal(fallback.output.length, 1)
  assert.match(strFromU8(download(fallback)['qrels/validation.tsv']), /\t1\n$/)
  state.added.push({
    id: 'conflict',
    name: '다른 점수',
    kind: 'search',
    rows: [scored[1], { ...scored[1], id: 3, relevance: 1 }],
  })
  const conflict = open('conflict/export/evaluate')
  assert(conflict.evaluation.conflict)
  conflict.make()
  assert(!conflict.made)
  state.added.push({ id: 'graded', name: '점수', kind: 'search', rows: scored })
  const vm = open('graded/export/evaluate')
  assert.equal(vm.output.length, 1)
  assert.equal(vm.output[0].document, '서울')
  assert.equal(vm.output[0].relevance, 3)
  const testOnly = download(vm)
  assert.equal(lines(testOnly['corpus.jsonl']).length, 3)
  assert(!testOnly['qrels/train.tsv'])
  assert.match(strFromU8(testOnly['qrels/test.tsv']), /\t3\n$/)
  vm.range = ''
  const combined = download(vm)
  assert.equal(lines(combined['queries.jsonl']).length, 2)
  assert.match(strFromU8(combined['qrels/train.tsv']), /q1\td1\t2\nq1\td1-n1\t0\n$/)
  assert.deepEqual(
    vm.output.map((r) => [r.document, r.relevance]),
    [
      ['한강', 2],
      ['아마존강', 0],
      ['서울', 3],
    ],
  )
  vm.goal = 1
  await nextTick()
  assert.equal(vm.output.length, 1)
  assert.equal(vm.output[0].positive, '한강')
  assert.equal(vm.output[0].negative, '아마존강')
  vm.goal = 2
  state.drafts.graded.roles = { train: 'test', test: 'train' }
  await nextTick()
  assert.deepEqual(
    vm.output.map((x) => x.document),
    ['한강', '아마존강'],
  )

  const reading = await readFile(
    new URL('../../src/tada/modules/retrieval/example_data/reading.csv', import.meta.url),
    'utf8',
  )
  state.added.push({
    id: 'reading',
    name: '질문과 지문',
    kind: 'search',
    rows: parseData(reading, 'csv').map(normalize),
  })
  const pairs = open('reading/export/evaluate')
  assert(pairs.leaks.length > 0)
  const archive = download(pairs)
  assert.equal(lines(archive['queries.jsonl']).length, 54)
  assert.equal(lines(archive['corpus.jsonl']).length, 150)
  assert.equal(lines(archive['qrels/test.tsv']).length, 55)
  pairs.range = ''
  const all = download(pairs)
  assert.equal(lines(all['qrels/test.tsv']).length, 55)
  assert.equal(lines(all['qrels/validation.tsv']).length, 60)
  assert.equal(lines(all['qrels/train.tsv']).length, 390)
  pairs.goal = 0
  await nextTick()
  assert.equal(pairs.output.length, 150)
  console.log('열 연결, 점수 0~3, 분할과 용도, BEIR 정답표 및 전체 검색 문서 검증 통과')
} finally {
  scope.stop()
  await server.close()
}
