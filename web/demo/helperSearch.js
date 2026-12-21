// 검색 에이전트 데모. 원본 파일이나 외부 모델에는 접근하지 않는다.
import { hash, normalized } from './searchSplits'
import { clean } from './store'
import { hasDocument, hasQuery, hasNegative } from './searchFlow'
import { documentChecks } from './documentChecks'

const allowed = (row) => !row.decision && !row.skipAI && !row.origin?.startsWith('사람')
const keyOf = (text) =>
  clean(text || '')
    .normalize('NFC')
    .replace(/\s+/g, ' ')
const questionKey = (row) => keyOf(row.query).toLowerCase()
const short = (text) => text.slice(0, 60) + (text.length > 60 ? '…' : '')

// 일부 원본에는 오답 1이 비어 있어도 추가 오답이 있다. 첫 칸이 비면 앞으로 당긴다.
function answers(row) {
  return [row.negative, ...(row.moreNegatives ?? [row.raw?.오답2, row.raw?.오답3])].filter(
    (text) => typeof text === 'string' && text.trim(),
  )
}
function withAnswers(row, values) {
  return { ...row, negative: values[0] || '', moreNegatives: values.slice(1) }
}

function cleanDocuments(key, rows) {
  const { items } = documentChecks(rows).find((check) => check.key === key)
  const selected = items.filter((item) => allowed(item.row))
  const changed = new Map(selected.map(({ row, after }) => [row.id, after]))
  const replacements = new Map(selected.map(({ row, after }) => [keyOf(row.text), after]))
  const changes = []
  for (const row of rows) {
    if (!allowed(row)) continue
    const edits = changed.get(row.id)
    const previous = answers(row)
    const next = previous.map((text) => replacements.get(keyOf(text)) ?? text)
    const updated = edits ? { ...row, text: edits } : row
    if (next.some((text, i) => text !== previous[i])) {
      const value = withAnswers(updated, next)
      if (row.scoredNegatives) {
        value.scoredNegatives = row.scoredNegatives.map((item) => ({
          ...item,
          text: replacements.get(keyOf(item.text)) ?? item.text,
        }))
      }
      changes.push(value)
    } else if (edits) changes.push(updated)
  }
  const samples = [...new Set(selected.flatMap((item) => item.edits.map((edit) => edit.key)))].slice(0, 3)
  return { changes, samples }
}

// 원본에서 주어진 같은 질문의 정답은 모두 보존한다. 정답이 여러 개면 임의로 고르지 않는다.
function positives(rows) {
  const map = new Map()
  for (const row of rows) {
    if (!hasQuery(row) || !hasDocument(row)) continue
    const query = questionKey(row)
    if (!map.has(query)) map.set(query, new Map())
    map.get(query).set(keyOf(row.text), row.text)
  }
  return map
}
function restoreAnswers(rows) {
  const known = positives(rows)
  const within = new Set(rows.filter(hasDocument).map((r) => JSON.stringify([r.split, questionKey(r)])))
  const changes = []
  let unresolved = 0
  for (const row of rows) {
    if (!allowed(row) || hasDocument(row)) continue
    const matches = known.get(questionKey(row))
    const answer = matches?.size === 1 && matches.values().next().value
    if (
      answer &&
      !row.scoredNegatives &&
      within.has(JSON.stringify([row.split, questionKey(row)])) &&
      !answers(row).some((s) => normalized(s) === normalized(answer))
    )
      changes.push({ ...row, text: answer })
    else unresolved++
  }
  const note = unresolved ? '정답을 하나로 확정할 수 없는 ' + unresolved + '건은 원문 확인이 필요합니다.' : ''
  return { changes, note }
}
function resolveConflicts(rows) {
  const known = positives(rows)
  const changes = []
  for (const row of rows) {
    if (!allowed(row) || !hasDocument(row)) continue
    // 질문을 만들기 전에도 이미 들어 있는 오답과 본문이 같으면 먼저 뺀다.
    const forbidden = known.get(questionKey(row)) ?? new Set([keyOf(row.text)])
    const seen = new Set()
    const previous = answers(row)
    const next = previous.filter((text) => {
      const key = keyOf(text)
      // 가져온 0점과 정답이 충돌하면 사용자가 판정을 확정할 때까지 원본 점수를 보존한다.
      if (seen.has(key)) return false
      if (forbidden.has(key) && !row.scoredNegatives?.some((item) => keyOf(item.text) === key)) return false
      seen.add(key)
      return true
    })
    if (next.length !== previous.length || (next.length && !row.negative?.trim())) changes.push(withAnswers(row, next))
  }
  return { changes }
}

export function searchProposal(row) {
  const faq = row.text.match(/^\s*Q[.:)]\s*(.+\?)\s*$/im)?.[1]
  const topic = row.title?.trim() || keyOf(row.text).slice(0, 24)
  return { query: faq || topic + '에 대해 설명해 주세요.', synthetic: true }
}
function questions(rows, { settings }) {
  const pending = rows.filter((row) => allowed(row) && hasDocument(row) && !hasQuery(row))
  if (pending.length && !settings.llm) return { changes: [], note: '질문 생성 에이전트가 꺼져 있습니다.' }
  const changes = pending.map((row) => ({ ...row, ...searchProposal(row), origin: 'AI 제안 · 예시' }))
  return { changes, samples: changes.slice(0, 3).map((row) => '#' + row.id + ' · ' + short(row.query)) }
}

// 생성용 문구를 빼고 질문과 제목의 희소 단어, 본문과 분야를 이용한다.
const ignored = new Set([
  '대해',
  '설명해',
  '주세요',
  '어떤',
  '무엇',
  '있다',
  '한다',
  '대한',
  '가장',
  '에서',
  '이다',
  '때문',
])
function terms(text) {
  const words =
    normalized(text)
      .replace(/에 대해 설명해 주세요[.?]?$/u, '')
      .match(/[\p{L}\p{N}]{2,}/gu) || []
  return new Set(
    words
      .map((w) => w.replace(/^([가-힣]{2,}?)(에서|으로|에게|의|은|는|이|가|을|를|에|와|과)$/u, '$1'))
      .filter((w) => !ignored.has(w)),
  )
}
export function negativeStats(rows) {
  const usage = new Map()
  let linked = 0,
    max = 0,
    example = ''
  for (const row of rows) {
    if (!hasQuery(row)) continue
    for (const text of new Set(answers(row).map(normalized))) {
      const n = (usage.get(text) || 0) + 1
      usage.set(text, n)
      linked++
      if (n > max) {
        max = n
        example = text
      }
    }
  }
  const ratio = linked ? Math.round((max * 100) / linked) : 0
  return { linked, distinct: usage.size, max, ratio, example, warning: linked >= 10 && ratio >= 20 }
}
export function negativeFinder(rows) {
  const known = positives(rows)
  const docs = new Map(),
    index = new Map(),
    categories = new Map(),
    usage = new Map(),
    cache = new Map()
  function add(map, term, key) {
    if (!map.has(term)) map.set(term, [])
    map.get(term).push(key)
  }
  for (const row of rows) {
    for (const t of answers(row)) usage.set(normalized(t), (usage.get(normalized(t)) || 0) + 1)
    if (!hasDocument(row)) continue
    const key = keyOf(row.text)
    if (docs.has(key)) continue
    docs.set(key, { row, value: normalized(key), title: normalized(row.title) })
    if (row.label) add(categories, row.label, key)
    for (const term of terms((row.title || '') + ' ' + key.slice(0, 900))) add(index, term, key)
  }
  return (row) => {
    if (!hasDocument(row) || !hasQuery(row)) return
    if (cache.has(row)) return cache.get(row)
    const forbidden = new Set(
      [...(known.get(questionKey(row))?.keys() || []), row.text, ...answers(row)].map(normalized),
    )
    const answer = normalized(row.answer)
    const title = normalized(row.title)
    const scores = new Map()
    function rank(text, weight) {
      for (const term of terms(text)) {
        const matches = index.get(term)
        if (!matches || matches.length > Math.max(3, docs.size / 3)) continue
        const score = weight * Math.log(1 + docs.size / matches.length)
        for (const key of matches) scores.set(key, (scores.get(key) || 0) + score)
      }
    }
    rank(row.query, 3)
    rank(row.title, 2)
    rank(row.text.slice(0, 600), 0.25)
    for (const key of categories.get(row.label) || []) scores.set(key, (scores.get(key) || 0) + 1)
    let chosen,
      best = -1
    for (const [key, similarity] of scores) {
      const { row: candidate, value, title: candidateTitle } = docs.get(key)
      if (forbidden.has(value) || (answer && value.includes(answer))) continue
      if (title && title === candidateTitle) continue
      const score = (similarity + (hash(row.id + ':' + candidate.id) / 2 ** 32) * 0.01) / (1 + (usage.get(value) || 0))
      if (score > best) {
        best = score
        chosen = candidate.text
      }
    }
    if (chosen) usage.set(normalized(chosen), (usage.get(normalized(chosen)) || 0) + 1)
    cache.set(row, chosen)
    return chosen
  }
}

function mine(rows, { settings }) {
  const stats = negativeStats(rows)
  const outdated = (r) =>
    stats.warning &&
    stats.example === normalized(r.negative) &&
    r.origin?.startsWith('AI ') &&
    !r.raw?.오답1 &&
    !r.scoredNegatives &&
    answers(r).length === 1 &&
    !r.mined
  const pending = rows.filter((r) => allowed(r) && hasQuery(r) && hasDocument(r) && (!hasNegative(r) || outdated(r)))
  if (!pending.length) return { changes: [] }
  if (!settings.embed) return { changes: [], note: '임베딩 연결이 꺼져 있어 오답을 찾지 않았습니다.' }
  const find = negativeFinder(rows)
  const changes = []
  for (const row of pending) {
    const candidate = find(row)
    if (candidate) changes.push({ ...withAnswers(row, [candidate]), mined: true })
  }
  const remaining = pending.length - changes.length
  return {
    changes,
    samples: changes.slice(0, 3).map((row) => '#' + row.id + ' · ' + short(row.negative)),
    note: remaining ? '다른 문서를 찾지 못한 질문 ' + remaining + '건은 직접 확인하세요.' : '',
  }
}

export function searchSteps() {
  return [
    {
      key: 'encoding',
      title: '깨진 글자 정리',
      description: '잘못 읽힌 글자를 복원하고 복원할 수 없는 대체 기호와 제어 문자를 지웁니다.',
      path: 'documents/encoding',
      run: (rows) => cleanDocuments('encoding', rows),
    },
    {
      key: 'repeats',
      title: '반복 문구 제거',
      description:
        '첫머리와 끝에 반복된 출처·저작권 문구나 안내문을 본문과 연결된 오답에서 뺍니다. 해당 문구를 유지하려면 이 단계를 끄세요.',
      path: 'documents/repeats',
      run: (rows) => cleanDocuments('repeats', rows),
    },
    {
      key: 'answers',
      title: '빠진 정답 확인',
      description: '같은 분할에 같은 질문이 있고 정답이 하나로 확실할 때만 빈 본문을 채웁니다.',
      path: 'data/no-answer',
      run: restoreAnswers,
    },
    {
      key: 'wrong',
      title: '오답 충돌 정리',
      description: '질문의 정답과 같은 오답과 중복 오답만 뺍니다.',
      path: 'data/wrong',
      run: resolveConflicts,
    },
    {
      key: 'searchDuplicates',
      title: '정리 후 중복 확인',
      description: '정리 후 본문과 질문, 답, 오답이 모두 같아진 여분을 휴지통으로 옮깁니다.',
      path: 'auto/duplicates',
      run: (_, ctx) => ({ changes: ctx.report.duplicates.filter(allowed).map((row) => ({ ...row, trash: true })) }),
    },
    {
      key: 'questions',
      title: '질문 만들기',
      description:
        '질문이 없는 문서에서 FAQ 질문을 가져오거나 제목·본문으로 예시 질문을 만듭니다. 합성으로 표시합니다.',
      path: 'queries',
      run: questions,
    },
    {
      key: 'negatives',
      title: '오답 연결',
      description:
        '분야와 단어가 비슷한 문서를 찾고, 한 문서에 몰린 예전 자동 오답도 다시 찾습니다. 모의 검색이므로 적합성은 검토하세요.',
      path: 'negative',
      run: mine,
    },
  ]
}
