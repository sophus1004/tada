// 실제 예시로 진단 · 복구 · 파일 내용을 검증한다. 실행은 web에서 node demo/check.mjs
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createServer } from 'vite'
import { strFromU8, unzipSync } from 'fflate'
import { beirZip } from './files.js'
const server = await createServer({
  configFile: false,
  server: { middlewareMode: true, ws: false, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
})
try {
  const { parseData, normalize, seed } = await server.ssrLoadModule('/demo/data.js')
  const { analyze, update, undo, state, route, canUndo, comparable, sections } =
    await server.ssrLoadModule('/demo/store.js')
  const load = (path) => readFile(new URL('../../src/tada/modules/' + path, import.meta.url), 'utf8')
  const { helperPlan, helperRun } = await server.ssrLoadModule('/demo/helper.js')
  const { splitPlan, connected, overlaps } = await server.ssrLoadModule('/demo/searchSplits.js')
  const { negativeStats, negativeFinder } = await server.ssrLoadModule('/demo/helperSearch.js')
  const { diagnosis, searchNext } = await server.ssrLoadModule('/demo/diagnosis.js')
  const { documentChecks, previewDocument } = await server.ssrLoadModule('/demo/documentChecks.js')
  const { conflictingAnswer, usable } = await server.ssrLoadModule('/demo/searchFlow.js')
  const { trainingReadiness } = await server.ssrLoadModule('/demo/readiness.js')
  const fixture = async (name) => parseData(await load('retrieval/example_data/' + name + '.csv'), 'csv').map(normalize)
  const docs = await fixture('encyclopedia')
  const reading = await fixture('reading')
  const triples = await fixture('triplets')
  assert(sections('search').data.includes('splits'))
  assert(!sections('chat').data.includes('splits'))
  assert.equal(docs.length, 153)
  assert.equal(new Set(docs.map((row) => row.text)).size, 150)
  const initial = diagnosis(docs, 'search', 'search')
  assert.equal(diagnosis([], 'search', 'search').next.path, 'imports')
  assert.equal(initial.next.path, 'auto/duplicates')
  assert.equal(initial.next.n, 3)
  const base = { text: '공통 본문', query: '공통 질문', negative: '오답 A' }
  assert.equal(analyze([base, { ...base, negative: '오답 B' }], 'search').duplicates.length, 0)
  assert.equal(analyze([base, { ...base }], 'search').duplicates.length, 1)
  assert.equal(initial.tasks[0].n, 153)
  assert.equal(initial.tasks[0].path, 'queries')
  state.settings.llm = false
  assert.equal(diagnosis(docs, 'search', 'search').tasks[0].path, 'data/no-query')
  state.settings.llm = true
  const prompts = parseData(await load('generation/example_data/prompts.jsonl'), 'jsonl').map(normalize)
  const promptsReport = diagnosis(prompts, 'chat', 'prompts')
  assert.equal(promptsReport.next.path, 'export/prompts')
  assert.equal(promptsReport.tasks[0].n, 26)
  const chat = parseData(await load('generation/example_data/sft.jsonl'), 'jsonl').map(normalize)
  assert.equal(diagnosis(chat, 'chat', 'chat').next.title, '개인정보')
  const checks = documentChecks(docs)
  assert.deepEqual(
    checks.map((c) => c.items.length),
    [99, 3],
  )
  assert.equal(documentChecks(await fixture('company'))[0].items.length, 60)
  const sample = checks[0].items[0]
  assert.equal(previewDocument(sample, new Set()).after, sample.row.text)
  assert.notEqual(previewDocument(sample).after, sample.row.text)
  const cleaned = docs.filter((r) => !initial.report.duplicates.includes(r))
  assert.equal(diagnosis(cleaned, 'search', 'search').next.path, 'documents/repeats')
  assert.equal(reading.length, 502)
  assert.equal(triples.length, 303)
  const wrong = triples.filter(conflictingAnswer)
  assert.equal(wrong.length, 8)
  assert.equal(diagnosis(triples, 'search', 'triplets').next.path, 'data/wrong')
  assert.equal(triples.filter((r) => usable(r, 'triples')).length, 272)
  assert.equal(triples.filter((r) => usable(r, 'evaluate')).length, 300)
  assert.equal(
    diagnosis(
      triples.filter((row) => !conflictingAnswer(row)),
      'search',
      'triplets',
    ).next.path,
    'data/no-answer',
  )
  assert(conflictingAnswer({ query: '질문', text: '정답', negative: '오답', moreNegatives: [' 정답 '] }))
  const questions = docs.slice(0, 3).map((r, i) => ({ ...r, query: '질문' + i, split: 'train' }))
  assert.equal(diagnosis(questions, 'search', 'search').tasks[0].path, 'negative')
  questions[0].negative = '오답'
  assert.equal(questions.filter((r) => usable(r, 'triples')).length, 1)
  assert.equal(trainingReadiness(questions).blockers.length, 2)
  assert.equal(trainingReadiness(questions, { mode: '리랭커' }).ready.length, 1)
  assert(trainingReadiness(reading).leaks.length > 0)
  const mixed = [...questions, { ...docs[5], query: '두 번째', synthetic: true, split: 'test' }]
  assert.equal(trainingReadiness(mixed).dropped, 1)
  assert.equal(trainingReadiness(mixed).test.length, 0)
  const rows = parseData(await load('classification/example_data/topics.csv'), 'csv').map(normalize)
  const report = analyze(rows, 'classify', 'classify')
  assert.equal(diagnosis(rows, 'classify', 'classify', report).next.path, 'manual/conflicts')
  assert.equal(diagnosis([{ text: '', answer: '', id: 1 }], 'chat', 'chat').next.title, '빈 지시')
  assert.equal(rows.length, 1235)
  assert.equal(report.duplicates.length, 30)
  assert.equal(report.conflicts.length, 10)
  assert.equal(report.ai.length, 25)
  assert.equal(report.similar.length, 30)
  assert.equal(report.leaks.length, 15)
  assert.equal(report.review.length, 20)
  assert.equal(
    report.leaks.filter((g) => g.some((x) => x.split === 'test') && g.some((x) => x.split === 'train')).length,
    6,
  )
  route.value = 'classify'
  update(
    '적용',
    report.duplicates.map((r) => ({ ...r, trash: true })),
  )
  const first = state.events[0]
  assert.equal(Object.keys(state.changes.classify).length, 30)
  update('수정', [{ ...report.duplicates[0], label: '변경' }])
  assert(!canUndo(first))
  undo(state.events[0])
  assert(canUndo(first))
  undo(first)
  assert.deepEqual(state.changes.classify, {})
  const evalText = await load('evaluation/example_data/agent.jsonl')
  const evaluation = await seed([
    'judge',
    '검증',
    'judge',
    'data:application/json;base64,' + Buffer.from(evalText).toString('base64'),
  ])
  assert.equal(evaluation.rows.length, 116)
  assert.equal(evaluation.rows.filter(comparable).length, 97)
  assert(!comparable({ verdict: '성공', score: 0.77, source: '점수 채택' }))
  assert(!comparable({ verdict: '성공', score: 0.77, source: '점수 참고' }))
  assert(comparable({ verdict: '성공', score: 0.77, source: '독립 판정' }))
  assert.equal(diagnosis(evaluation.rows, 'judge', 'judge').next.path, 'manual/pending')
  assert.equal(analyze(evaluation.rows, 'judge', 'judge').review.length, 19)
  // 각 단계가 이전 단계의 변경을 보고, 중간에 멈추면 원본이 그대로여야 한다.
  const options = (kind, code = kind) => ({ kind, code, settings: { ...state.settings }, plan: { cutoff: 0.5 } })
  const before = JSON.stringify(docs)
  const run = helperRun(docs, options('search'))
  run.next()
  run.next()
  run.return()
  assert.equal(JSON.stringify(docs), before)
  function processAll(source, opts, disabled = []) {
    const previous = JSON.stringify(source)
    const { items, summary } = helperPlan(source, opts, disabled)
    const byId = new Map(items.map((row) => [row.id, row]))
    assert.equal(byId.size, items.length)
    assert.equal(JSON.stringify(source), previous)
    const after = source.map((row) => byId.get(row.id) || row).filter((r) => !r.trash)
    assert.equal(helperPlan(after, opts, disabled).items.length, 0)
    return { items, summary, after }
  }
  const searchPlan = processAll(docs, options('search'))
  assert.deepEqual(
    searchPlan.summary.steps.filter((s) => s.n).map((s) => [s.key, s.n]),
    [
      ['duplicates', 3],
      ['encoding', 3],
      ['repeats', 97],
      ['questions', 150],
      ['negatives', 150],
      ['splits', 30],
    ],
  )
  assert.equal(searchPlan.items.length, 153)
  assert.equal(searchPlan.after.length, 150)
  assert(searchPlan.after.every((row) => row.synthetic && usable(row, 'triples')))
  assert.equal(searchPlan.summary.after.open.length, 0)
  const { max, distinct, warning } = negativeStats(searchPlan.after)
  assert(max < 10 && distinct >= 100 && !warning)
  assert.deepEqual(searchPlan.summary.after.search.counts, [120, 15, 15])
  assert.equal(searchPlan.summary.after.search.syntheticEval, 15)
  const company = processAll(await fixture('company'), options('search', 'rules'))
  assert.deepEqual(company.summary.after.search.counts, [48, 6, 6])
  for (const prepared of [searchPlan, company]) {
    const info = trainingReadiness(prepared.after)
    assert.equal(info.blockers.length, 0)
    assert.equal(info.allLeaks.length, 0)
    assert.equal(searchNext(prepared.after, diagnosis(prepared.after, 'search', 'search')).path, 'training')
  }
  const indexPlan = processAll(docs, { ...options('search'), plan: { purpose: 'index' } })
  assert(indexPlan.after.every((r) => !r.query && !r.negative && r.split === 'train'))
  assert.equal(
    searchNext(indexPlan.after, diagnosis(indexPlan.after, 'search', 'search'), { purpose: 'index' }).path,
    'export/index',
  )
  assert(
    !helperPlan(docs, { ...options('search'), plan: { purpose: 'evaluate' } }).summary.steps.some(
      (s) => s.key === 'negatives',
    ),
  )
  // 36 · 125의 같은 질문과 정답 문서의 연결을 모두 따라간다.
  const collision = [
    { id: 36, text: '첫 본문', query: '  질문 A', split: 'train' },
    { id: 125, text: '둘째 본문', query: '질문  a ', split: 'test' },
    { id: 128, text: '둘째 본문 ', query: '질문 B', split: 'validation' },
  ]
  assert.equal(connected(collision).length, 1)
  assert.equal(trainingReadiness(collision).leaks.length, 1)
  assert.equal(analyze(collision, 'search').leaks.length, 1)
  const repaired = splitPlan(collision)
  assert.equal(repaired.remaining, 0)
  assert.deepEqual(repaired.after, [0, 0, 3])
  const held = splitPlan(collision, {}, new Set([36]))
  assert.equal(held.changes.length, 0)
  assert.equal(held.remaining, 1)
  const single = Array.from({ length: 40 }, (_, i) => ({ id: i, query: '질문 ' + i, text: '답 ' + i, split: 'train' }))
  assert.deepEqual(splitPlan(single, { mode: 'new', train: 75, validation: 10 }).after, [30, 4, 6])
  const config = { mode: 'new', unit: 'count', train: 32, validation: 3, seed: 12 }
  assert.deepEqual(splitPlan(single, config).after, [32, 3, 5])
  assert.deepEqual(splitPlan(single, config), splitPlan(single, config))
  assert.notDeepEqual(splitPlan(single, config).changes, splitPlan(single, { ...config, seed: 15 }).changes)
  assert(splitPlan(single, { ...config, train: 37 }).error)
  assert.equal(splitPlan(single.slice(0, 20)).changes.length, 0)
  assert.deepEqual(splitPlan(single.slice(0, 21)).after, [20, 0, 1])
  assert.equal(splitPlan(single, { mode: 'minimum' }).changes.length, 0)
  const readPlan = processAll(reading, options('search', 'reading'))
  assert.equal(readPlan.summary.after.search.blockers.length, 0)
  assert.equal(overlaps(connected(readPlan.after)).length, 0)
  assert(
    reading.filter((r) => r.split === 'test').every((r) => readPlan.after.find((x) => x.id === r.id).split === 'test'),
  )
  const manual = {
    id: 84,
    query: '사람이 검토한 예시',
    text: '중요 본문',
    negative: '사람이 고른 오답',
    split: 'test',
    decision: '유지',
  }
  assert(!helperPlan([...single, manual], options('search')).items.some((x) => x.id === 84))
  const unrelated = [
    { id: 1, text: '서울 도시', query: '서울에 대해 설명해 주세요.' },
    { id: 2, text: '대해 설명해 주세요.' },
  ]
  assert(!negativeFinder(unrelated)(unrelated[0]))
  const noRestore = [
    { id: 1, split: 'train', query: '정답 확인', text: '원문' },
    { id: 2, split: 'test', query: '정답 확인', text: '' },
    { id: 3, split: 'train', query: '정답 확인', negative: '원문', text: '' },
  ]
  const restored = helperPlan(noRestore, options('search')).summary.steps.find((s) => s.key === 'answers')
  assert.equal(restored.n, 0)
  const scored = {
    ...docs[0],
    id: 5000,
    query: '점수 보존',
    text: '고유한 본문',
    split: 'test',
    negative: sample.row.text,
    scoredNegatives: [{ text: sample.row.text }],
  }
  const cleanedScore = helperPlan([...docs, scored], options('search')).items.find((r) => r.id === scored.id)
  assert(cleanedScore && cleanedScore.negative !== scored.negative)
  assert.equal(cleanedScore.scoredNegatives[0].text, cleanedScore.negative)
  const conflictingScore = { ...scored, text: scored.negative }
  assert.equal(helperPlan([conflictingScore], options('search')).summary.steps.find((s) => s.key === 'wrong').n, 0)
  const documentsOnly = processAll(docs, options('search'), ['questions'])
  assert(documentsOnly.after.every((row) => !row.query && !row.negative))
  const preserveDuplicates = helperPlan(docs, options('search'), ['duplicates'])
  assert.equal(preserveDuplicates.summary.trashed, 0)
  const offline = options('search')
  offline.settings.llm = false
  assert.deepEqual(helperPlan(docs, offline).items, documentsOnly.items)
  const uncertain = processAll(triples, options('search', 'triplets'))
  assert.deepEqual(uncertain.summary.after.search.counts, [240, 30, 30])
  assert.equal(uncertain.summary.after.search.blockers.length, 0)
  assert(!uncertain.after.some(conflictingAnswer))
  assert.equal(uncertain.after.filter((x) => !x.text.trim()).length, 3)
  assert.equal(uncertain.after.filter((x) => usable(x, 'triples')).length, 300)
  const protectedRows = docs.map((row, i) => (i % 2 ? { ...row, skipAI: true } : { ...row, decision: '보류' }))
  assert.equal(helperPlan(protectedRows, options('search')).items.length, 0)
  const classified = processAll(rows, options('classify'))
  assert.equal(analyze(classified.after, 'classify', 'classify').conflicts.length, 5)
  assert.equal(analyze(classified.after, 'classify', 'classify').ai.length, 0)
  assert.equal(classified.items.length, 115)
  assert.equal(processAll(chat, options('chat')).items.length, 13)
  assert.equal(processAll(prompts, options('chat', 'prompts')).after.filter((row) => row.synthetic).length, 26)
  const autoEvaluated = processAll(evaluation.rows, options('judge'))
  assert.equal(autoEvaluated.items.length, 19)
  assert(autoEvaluated.items.every((row) => row.source === '점수 채택'))
  assert.equal(autoEvaluated.after.filter(comparable).length, 97)
  route.value = 'search/ai'
  const previousRow = { ...docs[0], title: '수정한 제목' }
  update('먼저 저장한 변경', [previousRow])
  const savedChanges = JSON.stringify(state.changes.search)
  const event = update('에이전트', searchPlan.items, { helper: searchPlan.summary })
  assert.equal(Object.keys(event.before).length, 153)
  assert.equal(state.events[0].helper.changed, 153)
  assert(!canUndo(state.events[1]))
  undo(event)
  assert.equal(JSON.stringify(state.changes.search), savedChanges)
  undo(state.events[1])
  assert.deepEqual(state.changes.search, {})
  assert.deepEqual(parseData('a,b\r\n"첫째, 둘째","두\n줄"', 'csv'), [{ a: '첫째, 둘째', b: '두\n줄' }])
  assert.throws(() => parseData('a,a\n1,2', 'csv'))
  const zip = unzipSync(
    beirZip([
      { id: 1, query: '하나', document: '공통', source: 'synthetic', split: 'train' },
      { id: 2, query: '둘', document: '공통' },
    ]),
  )
  assert.equal(strFromU8(zip['qrels/test.tsv']), 'query-id\tcorpus-id\tscore\nq2\td1\t1\n')
  assert.equal(strFromU8(zip['qrels/train.tsv']), 'query-id\tcorpus-id\tscore\nq1\td1\t1\n')
  assert.equal(JSON.parse(strFromU8(zip['corpus.jsonl'])).text, '공통')
  assert.equal(JSON.parse(strFromU8(zip['queries.jsonl']).split('\n')[0]).metadata.source, 'synthetic')
  console.log(
    '에이전트 4종 전체 실행·중지·재실행·복구, 진단, 문서 변경 미리보기, 정답과 동일한 오답 ' +
      wrong.length +
      '건, 학습 조건, 복구, 평가, CSV, BEIR 검증 통과',
  )
} finally {
  await server.close()
}
