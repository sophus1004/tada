// 에이전트의 모든 단계는 초안에만 쓴다. 같은 행을 여러 번 고쳐도 저장과 복구는 한 번이다.
import { analyze, clean, fmt, splitNames } from './store'
import { diagnosis } from './diagnosis'
import { splitPlan } from './searchSplits'
import { trainingReadiness } from './readiness'
import { searchSteps, negativeStats } from './helperSearch'
import { classifySteps, chatSteps } from './helperReview'
import { hasQuery, hasNegative } from './searchFlow'

const spaces = {
  key: 'spaces',
  title: '공백 정리',
  path: 'auto/spaces',
  description: '본문의 앞뒤 공백을 지우고 연속된 공백과 탭을 한 칸으로 줄입니다.',
  run: (_, ctx) => ({ changes: ctx.report.spaces.map((row) => ({ ...row, text: clean(row.text) })) }),
}
const duplicates = {
  key: 'duplicates',
  title: '중복 정리',
  path: 'auto/duplicates',
  description:
    '내용과 정답이 같은 행을 정리하고 여분을 휴지통으로 옮깁니다. 검색 데이터에서는 사람의 결정과 원본 평가 질문을 우선합니다.',
  run: (_, ctx) => ({ changes: ctx.report.duplicates.map((row) => ({ ...row, trash: true })) }),
}
export function alignSplits(groups) {
  return groups.flatMap((group) => {
    const split = group.some((x) => x.split === 'test') ? 'test' : 'validation'
    return group.filter((x) => x.split !== split).map((x) => ({ ...x, split }))
  })
}
const splits = {
  key: 'splits',
  title: '분할 간 중복 정리',
  path: 'splits',
  description: '같은 본문이 여러 분할에 걸쳐 있으면 테스트로 모읍니다. 테스트가 없는 묶음은 검증으로 모읍니다.',
  run: (_, ctx) => ({ changes: alignSplits(ctx.report.leaks) }),
}

function invalidCall(row) {
  return row.messages?.some((m) =>
    m.tool_calls?.some((call) => {
      try {
        const args = JSON.parse(call.function?.arguments)
        return !args || typeof args !== 'object' || Array.isArray(args)
      } catch {
        return true
      }
    }),
  )
}
function judgeSteps() {
  return [
    {
      key: 'format',
      title: '도구 호출 형식 검사',
      description: '도구 인자를 읽을 수 없는 미판정 실행만 형식 오류로 판정합니다.',
      path: 'manual/pending',
      run: (_, ctx) => ({
        changes: ctx.report.review.filter(invalidCall).map((x) => ({ ...x, verdict: '실패', source: '규칙 판정' })),
      }),
    },
    {
      key: 'scores',
      title: '미판정 실행 채점',
      description: '가져온 점수와 성공 기준으로 판정합니다. 점수를 채택한 실행은 독립 검증에서 제외합니다.',
      path: 'manual/pending',
      run(_, ctx) {
        const pending = ctx.report.review.filter((x) => !x.skipAI)
        if (!pending.length) return { changes: [] }
        if (!ctx.settings.judge) return { changes: [], note: '채점기를 켜면 점수가 있는 실행을 판정할 수 있습니다.' }
        const cutoff = ctx.plan.cutoff ?? 0.5
        const changes = pending
          .filter((x) => Number.isFinite(x.score))
          .map((x) => ({ ...x, verdict: x.score >= cutoff ? '성공' : '실패', source: '점수 채택' }))
        const skipped = pending.length - changes.length
        return {
          changes,
          note: skipped ? '점수가 없는 ' + fmt(skipped) + '건은 직접 판정하세요.' : '',
          samples: [
            '성공 기준 ' +
              cutoff +
              ' 이상 · 성공 ' +
              changes.filter((x) => x.verdict === '성공').length +
              '건 · 실패 ' +
              changes.filter((x) => x.verdict === '실패').length +
              '건',
          ],
        }
      },
    },
  ]
}

function stepsFor(kind, { purpose = 'train' } = {}, minimize = false) {
  if (kind === 'search') {
    const steps = searchSteps().filter(({ key }) => {
      if (purpose === 'index') return ['encoding', 'repeats', 'searchDuplicates'].includes(key)
      if (purpose === 'evaluate') return key !== 'negatives'
      return true
    })
    if (purpose === 'train')
      steps.push({
        key: 'splits',
        path: 'splits',
        title: minimize ? '분할 간 이동 최소화' : '평가 질문 보호와 분할',
        description: minimize
          ? '겹치는 묶음에서 가장 많은 행이 속한 분할에 모읍니다. 평가 질문 수가 줄어들 수 있습니다.'
          : '기존 평가 질문과 연결된 질문을 함께 모읍니다. 평가용이 없으면 학습에 최소 20개를 두고 약 10%씩 테스트와 검증에 배정합니다.',
        run(rows, ctx) {
          const result = splitPlan(rows, { mode: minimize ? 'minimum' : 'preserve' }, ctx.protectedIds)
          return {
            changes: result.changes,
            note: result.remaining ? '보호된 행의 분할은 직접 확인하세요.' : result.error,
          }
        },
      })
    return [duplicates, spaces, ...steps]
  }
  if (kind === 'classify')
    return [
      duplicates,
      spaces,
      ...classifySteps(),
      { ...duplicates, key: 'afterLabels', title: '라벨 정리 후 중복 확인' },
      splits,
    ]
  return [spaces, ...(kind === 'chat' ? chatSteps() : judgeSteps())]
}

function snapshot(rows, { kind, code, plan = {} }) {
  const { issues, tasks } = diagnosis(rows, kind, code)
  const open = [...issues, ...tasks]
    .filter((c) => c.n)
    .map(({ title, value, path, action }) => ({ title, value, path, action }))
  const metrics = [['사용 중', rows.length]]
  const count = (test) => rows.filter(test).length
  let search
  if (kind === 'search') {
    const purpose = plan.purpose ?? 'train'
    const status = trainingReadiness(rows, plan)
    const stats = negativeStats(rows)
    if (purpose !== 'index') metrics.push(['질문 있는 행', count(hasQuery)])
    if (purpose === 'train') {
      metrics.push(
        ['오답 연결', count(hasNegative)],
        ['서로 다른 오답 문서', stats.distinct],
        ['분할 간 중복 묶음', status.allLeaks.length],
      )
      if (stats.warning) open.push({ title: '한 문서에 몰린 오답', value: stats.ratio + '%', path: 'negative' })
      if (!status.test.length && status.questions && !open.some((c) => c.path === 'splits'))
        open.push({ title: '평가 질문 분리 필요', value: '분할 보기', path: 'splits' })
    }
    const { training, validation, test, syntheticEval, dropped, blockers } = status
    search = { purpose, counts: [training.length, validation.length, test.length], syntheticEval, dropped, blockers }
  }
  if (kind === 'judge')
    metrics.push(['판정 완료', count((x) => x.verdict)], ['점수 채택', count((x) => x.source === '점수 채택')])
  if (kind === 'chat') metrics.push(['응답 있음', count((x) => x.answer?.trim())])
  metrics.push(['검토 필요 유형', issues.filter((c) => c.n).length])
  const remaining = open.filter(({ path }) => {
    if (search?.purpose === 'index') return /^(auto|documents)\//.test(path)
    if (search?.purpose === 'evaluate') return path !== 'negative' && path !== 'splits'
    return true
  })
  return { metrics, open: remaining, search }
}
const truncate = (value) =>
  String(value ?? '')
    .slice(0, 60)
    .replace(/\s+/g, ' ')
function example(old, row) {
  const prefix = '#' + row.id + ' · '
  if (row.trash) return prefix + truncate(old.title || old.text) + ' → 휴지통'
  if (row.label !== old.label) return prefix + old.label + ' → ' + row.label
  if (row.split !== old.split) return prefix + splitNames[old.split] + ' → ' + splitNames[row.split]
  if (row.verdict !== old.verdict) return prefix + row.source + ' · ' + row.verdict
  if (row.answer !== old.answer) return prefix + truncate(row.answer)
  if (row.query !== old.query) return prefix + truncate(row.query)
  if (row.negative !== old.negative) return prefix + truncate(row.negative || '오답 해제')
  return prefix + truncate(row.title || row.text)
}

export function* helperRun(rows, options, disabled = []) {
  const { kind, code } = options
  const original = new Map(rows.map((r) => [r.id, r]))
  const protectedIds = new Set(
    rows
      .filter(
        (row) => row.skipAI || row.decision || row.origin?.startsWith('사람') || (kind === 'judge' && row.verdict),
      )
      .map((r) => r.id),
  )
  const before = snapshot(rows, options)
  const steps = []
  const changed = new Map()
  const originalDuplicates = new Set()
  for (const step of stepsFor(kind, options.plan, options.minimize)) {
    const { key, title, path, description } = step
    const selected = !disabled.includes(key)
    const needsReport = kind !== 'search' || ['duplicates', 'spaces', 'searchDuplicates'].includes(key)
    const result = step.run(rows, {
      ...options,
      protectedIds,
      report: needsReport ? analyze(rows, kind, code) : undefined,
    })
    // 정리 뒤 새로 생긴 중복만 다시 센다. 처음에 끈 항목을 두 번째 단계가 가져가지 않도록 한다.
    const recheck = key === 'afterLabels' || key === 'searchDuplicates'
    const changes = result.changes.filter(
      (row) => !protectedIds.has(row.id) && !(recheck && originalDuplicates.has(row.id)),
    )
    if (key === 'duplicates') for (const row of changes) originalDuplicates.add(row.id)
    const samples =
      result.samples?.length && changes.length
        ? result.samples
        : changes.slice(0, 3).map((row) => example(changed.get(row.id) || original.get(row.id), row))
    const note = result.note || ''
    steps.push({ key, title, path, description, selected, n: changes.length, samples, note })
    yield steps.at(-1)
    if (!selected || !changes.length) continue
    for (const row of changes) {
      const initial = original.get(row.id)
      if (!initial) throw Error('현재 데이터에 없는 행입니다.')
      const origin = row.origin !== initial.origin && row.origin ? row.origin : 'TADA 에이전트 · 예시'
      changed.set(row.id, {
        ...row,
        origin,
        synthetic: row.synthetic ?? (kind === 'search' && initial.origin === 'AI 제안 · 예시'),
      })
    }
    rows = rows.map((r) => changed.get(r.id) || r).filter((r) => !r.trash)
  }
  const items = [...changed.values()]
  const after = snapshot(rows, options)
  return {
    items,
    summary: {
      before,
      after,
      steps,
      changed: items.length,
      trashed: items.filter((r) => r.trash).length,
      retained: protectedIds.size,
    },
  }
}

// 미리보기와 실행에 같은 처리 순서와 판단 기준을 쓴다.
export function helperPlan(rows, options, disabled) {
  const run = helperRun(rows, options, disabled)
  let result = run.next()
  while (!result.done) result = run.next()
  return result.value
}
