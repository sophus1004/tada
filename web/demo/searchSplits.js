// 분할 확인, 에이전트와 학습이 같은 질문·정답의 연결 관계를 공유한다.
export const normalized = (s) => (s || '').normalize('NFC').trim().replace(/\s+/g, ' ').toLowerCase()
export const synthetic = (r) => r.synthetic ?? r.origin === 'AI 제안 · 예시'
export const keys = ['train', 'validation', 'test']
export const counts = (rows) => keys.map((key) => rows.filter((r) => r.split === key).length)
export function connected(rows) {
  const first = new Map()
  const parent = rows.map((_, i) => i)
  function root(i) {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]]
      i = parent[i]
    }
    return i
  }
  rows.forEach((row, i) => {
    for (const field of ['query', 'text']) {
      const value = normalized(row[field])
      if (!value) continue
      const key = field + ':' + value
      if (first.has(key)) parent[root(i)] = root(first.get(key))
      else first.set(key, i)
    }
  })
  const result = new Map()
  rows.forEach((r, i) => {
    const k = root(i)
    if (!result.has(k)) result.set(k, [])
    result.get(k).push(r)
  })
  return [...result.values()]
}
export const overlaps = (groups) => groups.filter((g) => new Set(g.map((r) => r.split)).size > 1)
export function hash(text) {
  let n = 2166136261
  for (const c of text) n = Math.imul(n ^ c.charCodeAt(0), 16777619)
  return n >>> 0
}

export const defaultSplit = { mode: 'preserve', unit: 'percent', train: 80, validation: 10, seed: 42 }
export function splitPlan(rows, options = {}, locked = new Set()) {
  const { mode, unit, train, validation, seed } = { ...defaultSplit, ...options }
  const before = counts(rows)
  const groups = connected(rows)
  const leaks = overlaps(groups)
  const unchanged = (error) => ({ before, after: before, changes: [], leaks, remaining: leaks.length, error })
  const ready = (row) => !!(row.text?.trim() && row.query?.trim())
  const eligible = rows.filter(ready)
  const total = eligible.length
  const real = eligible.some((x) => !synthetic(x))
  const evalCandidate = (r) => ready(r) && (!real || !synthetic(r))
  const withTest = eligible.some((r) => r.split === 'test' && evalCandidate(r))
  const usesValidation =
    !withTest &&
    !rows.some((r) => r.split === 'test') &&
    eligible.some((r) => r.split === 'validation' && evalCandidate(r))
  const target = new Map()
  const fixed = []
  const free = []
  const distribute = mode === 'new' || (mode === 'preserve' && !withTest && !usesValidation && total >= 21)
  const max = unit === 'percent' ? 100 : total
  if (
    mode === 'new' &&
    (![train, validation, seed].every(Number.isSafeInteger) ||
      train <= 0 ||
      validation < 0 ||
      train + validation >= max ||
      seed < 0)
  )
    return unchanged('학습과 테스트에 각각 1 이상이 남도록 입력하세요. 검증과 시드는 0 이상인 정수입니다.')
  function put(group, split) {
    for (const row of group) target.set(row, split)
  }
  for (const group of groups) {
    const pinned = [...new Set(group.filter((x) => locked.has(x.id)).map((r) => r.split))]
    if (pinned.length > 1) continue
    const test = group.some((r) => r.split === 'test' && evalCandidate(r))
    const validationOnly = usesValidation && group.some((r) => r.split === 'validation' && evalCandidate(r))
    if (
      mode === 'preserve' &&
      pinned.length &&
      ((test && pinned[0] !== 'test') || (validationOnly && pinned[0] !== 'validation'))
    )
      continue
    if (pinned.length) put(group, pinned[0])
    else if (mode === 'preserve' && (test || validationOnly)) put(group, test ? 'test' : 'validation')
    else if (distribute && group.some(ready)) {
      const first = group[0]
      free.push({
        group,
        n: group.filter(ready).length,
        canTest: group.some(evalCandidate),
        order: hash(seed + ':' + normalized(first.query) + ':' + first.id),
      })
    } else {
      // 이동을 최소화하고 동률이면 기존 테스트, 검증 순으로 보호한다.
      const weights = counts(group)
      put(group, keys[weights.lastIndexOf(Math.max(...weights))])
    }
    if (target.has(group[0])) fixed.push(...group.filter(ready))
  }
  if (distribute) {
    const desired = (v) => (unit === 'percent' ? Math.round((total * v) / 100) : v)
    const trainTarget = mode === 'new' ? desired(train) : Math.max(20, Math.round(total * 0.8))
    const evalTarget =
      mode === 'new' ? Math.max(1, total - trainTarget - desired(validation)) : Math.max(1, Math.round(total * 0.1))
    const minimum = mode === 'new' ? 1 : 20
    let available = free.reduce((n, g) => n + g.n, 0) + fixed.filter((x) => target.get(x) === 'train').length
    free.sort((a, b) => a.order - b.order)
    function assign(split, goal) {
      let left = goal - fixed.filter((x) => target.get(x) === split).length
      for (const { group, n, canTest } of free) {
        if (left <= 0) break
        if (target.has(group[0]) || available - n < minimum || (split === 'test' && !canTest)) continue
        if (n > left && n - left >= left) continue
        put(group, split)
        available -= n
        left -= n
      }
      if (split === 'test' && left === goal) {
        const smallest = free.filter((g) => g.canTest && available - g.n >= minimum).sort((a, b) => a.n - b.n)[0]
        if (smallest) {
          put(smallest.group, split)
          available -= smallest.n
        }
      }
    }
    assign('test', evalTarget)
    assign('validation', mode === 'new' ? desired(validation) : Math.max(0, available - trainTarget))
    for (const { group } of free) if (!target.has(group[0])) put(group, 'train')
  }
  const changes = []
  const next = rows.map((r) => {
    const split = target.get(r)
    if (!split || split === r.split) return r
    const changed = { ...r, split }
    changes.push(changed)
    return changed
  })
  const remaining = overlaps(connected(next)).length
  const error =
    mode === 'new' && !next.some((r) => r.split === 'test' && evalCandidate(r))
      ? '독립적인 평가 묶음을 만들 수 없습니다. 서로 다른 정답 문서와 질문을 추가하세요.'
      : ''
  if (error) return unchanged(error)
  return { before, after: counts(next), leaks, remaining, changes, error, next }
}
