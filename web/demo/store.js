// 예시 원본 + 변경한 행만 저장한다. 내보낸 파일은 생성 시점의 스냅숏이다.
import { computed, reactive, ref, watch } from 'vue'
import { connected, overlaps } from './searchSplits'
import { beirZip } from './files'
import { descriptions, seed, corrections, near } from './data'
const demos = []
export const error = ref('')
export const base = () => ({
  events: [],
  added: [],
  appended: {},
  filters: {},
  changes: {},
  drafts: {},
  exportChoices: {},
  versions: {},
  flows: [],
  recent: 'classify',
  exposed: {},
  settings: { workers: 2, device: '자동', llm: true, embed: true, judge: true, dense: false },
  pinned: ['classify', 'search', 'chat', 'judge'],
})
export const state = reactive(base()),
  offline = ref(false),
  loading = ref(true)
const clone = (v) => JSON.parse(JSON.stringify(v))
let db
export async function restore() {
  error.value = ''
  try {
    demos.push(...(await Promise.all(descriptions.map(seed))))
  } catch (e) {
    error.value = e.message
    return
  }
  try {
    db = await new Promise((resolve, reject) => {
      const req = indexedDB.open('dent-demo-workspace-v2', 1)
      req.onupgradeneeded = () => req.result.createObjectStore('local')
      req.onerror = () => reject(req.error)
      req.onsuccess = () => resolve(req.result)
    })
    const stored = await new Promise((resolve, reject) => {
      const req = db.transaction('local').objectStore('local').get('workspace')
      req.onsuccess = () => resolve(req.result)
      req.onerror = () => reject(req.error)
    })
    if (stored) Object.assign(state, stored)
    watch(
      state,
      () => {
        try {
          const tx = db.transaction('local', 'readwrite')
          tx.onabort = () => (offline.value = true)
          tx.objectStore('local').put(clone(state), 'workspace')
        } catch {
          offline.value = true
        }
      },
      { flush: 'post' },
    )
  } catch {
    offline.value = true
  }
  loading.value = false
}
export const fmt = (n) => n.toLocaleString('ko-KR')
export const stamp = (id) =>
  new Date(id).toLocaleString('ko-KR', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
export const collections = computed(() => [...state.added, ...demos])
export const route = ref('')
export const id = computed(() => route.value.split('/')[0])
export const dataset = computed(() => collections.value.find((d) => d.id === id.value))
export const view = computed(() => route.value.split('/')[1] || 'overview')
export const kind = computed(() => dataset.value?.kind)
export const go = (path) => {
  if (path === route.value) window.scrollTo(0, 0)
  else location.hash = path
}
export const jump = (tab) => go(id.value + '/' + tab)
export const rowsOf = (d) => [...d.rows, ...(state.appended[d.id] || [])].map((r) => state.changes[d.id]?.[r.id] || r)
export const all = computed(() => (dataset.value ? rowsOf(dataset.value) : []))
export const active = computed(() => all.value.filter((r) => !r.trash))
export const trash = computed(() => all.value.filter((r) => r.trash))
export const notice = ref(null)
let timer
export function notify(text, event) {
  clearTimeout(timer)
  notice.value = { text, event }
  timer = setTimeout(() => (notice.value = null), 4300)
}
export function record(text, extra = {}) {
  const ev = {
    id: Math.max(Date.now(), (state.events[0]?.id ?? 0) + 1),
    set: dataset.value?.name || '작업 공간',
    key: id.value,
    text,
    ...extra,
  }
  state.events.unshift(ev)
  notify(text, ev)
  return ev
}
export function update(text, items, extra = {}) {
  if (!items.length) return
  const changes = (state.changes[id.value] ??= {})
  const before = {}
  for (const item of items) {
    before[item.id] = changes[item.id] || null
    changes[item.id] = clone(item)
  }
  return record(text, { ...extra, before })
}
export function patch(row, values, text) {
  update(text, [{ ...row, ...values }])
}
export function canUndo(e) {
  if (!e || e.undone || (!e.before && !e.restore)) return false
  if (e.restore === 'added' && state.events.some((n) => n.key === e.key && n.id > e.id && !n.undone && n.restore))
    return false
  if (
    ['added', 'appended'].includes(e.restore) &&
    state.events.some((n) => n.id > e.id && n.key === e.key && !n.undone && n.before)
  )
    return false
  return !state.events.some(
    (newer) =>
      newer.id > e.id &&
      !newer.undone &&
      ((e.before && newer.key === e.key && newer.before && Object.keys(e.before).some((i) => i in newer.before)) ||
        (e.restore && e.restore === newer.restore)),
  )
}
export function undo(e) {
  if (!canUndo(e)) return
  if (e.before) {
    const changes = state.changes[e.key]
    for (const [i, old] of Object.entries(e.before)) {
      if (old) changes[i] = old
      else delete changes[i]
    }
  } else {
    state[e.restore] = clone(e.previous)
    if (e.restore === 'added' && id.value === e.key) go('sets')
  }
  const ev = state.events.find((a) => a.id === e.id)
  ev.undone = true
  notify('변경 전 상태로 복원했습니다.')
}
export function replace(field, value, text, details = {}) {
  const previous = clone(state[field])
  state[field] = value
  record(text, { restore: field, previous, ...details })
}
export const lastChange = computed(() => state.events.find((e) => e.key === id.value && canUndo(e)))
export function download(e) {
  const a = document.createElement('a')
  const body = e.beir ? beirZip(JSON.parse(e.body)) : e.body
  a.href = URL.createObjectURL(new Blob([body], { type: 'application/octet-stream' }))
  a.download = e.file
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 30000)
}
export const splitNames = { train: '학습', validation: '검증', test: '테스트' }
export const totals = (rows, key) =>
  Object.entries(
    rows.reduce((acc, r) => {
      const k = r[key] || '미지정'
      acc[k] = (acc[k] || 0) + 1
      return acc
    }, Object.create(null)),
  ).sort((a, b) => b[1] - a[1])
export const clean = (t) => t.replace(/[ \t]+/g, ' ').trim()
export const isDirty = (r) => clean(r.text) !== r.text
export const groups = (rows) => {
  const map = new Map()
  for (const r of rows) {
    const key = clean(r.text)
    if (!key) continue
    if (!map.has(key)) map.set(key, [])
    map.get(key).push(r)
  }
  return [...map.values()].filter((group) => group.length > 1)
}
export function analyze(rows, kind, code) {
  const grouped = groups(rows)
  const conflicts = kind === 'classify' ? grouped.filter((g) => new Set(g.map((r) => r.label)).size > 1) : []
  // 같은 본문에 다른 질문, 답이나 오답을 붙인 행은 자동 정리에서 보존한다.
  const annotations = (row) =>
    JSON.stringify([
      row.relevance ?? 1,
      row.query,
      row.answer,
      row.negative,
      ...(row.moreNegatives ?? [row.raw?.오답2, row.raw?.오답3]).filter(Boolean),
    ])
  const duplicates = grouped
    .filter((g) =>
      kind === 'classify' ? !conflicts.includes(g) : kind === 'search' && new Set(g.map(annotations)).size === 1,
    )
    .flatMap((g) => {
      if (kind !== 'search') return g.slice(1)
      // 사람이 검토한 행, 원본 질문, 기존 평가 질문 순으로 보존한다.
      const priority = (r) =>
        (r.skipAI || r.decision || r.origin?.startsWith('사람') ? 8 : 0) +
        (r.synthetic || r.origin === 'AI 제안 · 예시' ? 0 : 4) +
        (r.split === 'test' ? 2 : r.split === 'validation' ? 1 : 0)
      return [...g].sort((a, b) => priority(b) - priority(a)).slice(1)
    })
  const leaks = overlaps(kind === 'search' ? connected(rows) : grouped)
  const spaces = rows.filter((r) => isDirty(r) && !!r.text.trim() && !duplicates.includes(r))
  const ai = rows.filter(
    (r) =>
      !r.skipAI &&
      ((code === 'classify' && corrections.has(r.text) && r.label !== corrections.get(r.text)) ||
        (kind === 'search' && !r.query?.trim() && r.text) ||
        (kind === 'chat' && !r.decision && chatIssue(r) === '응답 없음') ||
        (kind === 'judge' && r.disputed && !r.verdict && typeof r.score === 'number' && !r.decision)),
  )
  const texts = new Map(rows.map((r) => [r.text, r]))
  const similar =
    code === 'classify'
      ? near.map((g) => [texts.get(g.a), texts.get(g.b)]).filter((g) => g.every(Boolean) && !g.some((r) => r.distinct))
      : []
  const review = rows.filter(
    (r) =>
      !r.decision &&
      (kind === 'judge'
        ? !r.verdict
        : kind === 'chat'
          ? !!chatIssue(r)
          : kind === 'search'
            ? !!r.query?.trim() && !r.negative?.trim()
            : r.text.length < 5),
  )
  return {
    conflicts,
    duplicates,
    leaks,
    spaces,
    ai,
    similar,
    review,
    held: rows.filter((r) => r.decision === '보류').length,
    auto: duplicates.length + spaces.length,
    manual: conflicts.length + review.length,
  }
}
export function chatIssue(r) {
  if (!r.text.trim()) return '빈 지시'
  if (
    r.messages?.some((m) =>
      m.tool_calls?.some((c) => {
        try {
          JSON.parse(c.function.arguments)
          return false
        } catch {
          return true
        }
      }),
    )
  )
    return '도구 호출 형식'
  if (!r.answer.trim()) return '응답 없음'
  if (r.rejected && r.raw.score_chosen <= r.raw.score_rejected && !r.flipped) return '선호 점수 역전'
  if (r.messages?.some((m, i, a) => i && m.role === 'user' && a[i - 1].role === 'user')) return '대화 구조'
  if (/\S+@\S+\.\w+|01[016789]-\d{3,4}-\d{4}/.test(r.answer + r.text)) return '개인정보'
  if (r.answer.length < 8) return '짧은 응답'
  if (r.answer.length < 4000 && /(.{10,150})\1/.test(r.answer)) return '반복 루프'
  if (r.answer.length > 700) return '긴 응답'
  return ''
}
export const comparable = (row) =>
  !!row.verdict && ['기존 판정', '독립 판정'].includes(row.source) && typeof row.score === 'number'
export const report = computed(() => analyze(active.value, kind.value, id.value))
export const plan = computed(() => state.drafts[id.value])
export function prepare() {
  if (!dataset.value) return
  state.recent = id.value
  state.drafts[id.value] ??= {
    time: 30,
    validation: true,
    model: kind.value === 'search' ? 'BGE-M3' : 'KLUE-RoBERTa',
    lr: '자동',
    batch: 16,
    epochs: 3,
    device: '자동',
    rounds: 1,
    limit: 512,
    mode: '임베딩',
    cutoff: 0.5,
    threshold: 0.15,
  }
  if (kind.value === 'search') state.drafts[id.value].purpose ??= 'train'
}
export const tabs = {
  overview: '진단',
  data: '데이터',
  diagnosis: '검사 결과',
  review: '수정 및 검토',
  training: '학습',
  models: '모델 및 평가',
  export: '내보내기',
  history: '변경 이력',
  trash: '휴지통',
  labels: '라벨 분포',
  map: '의미 지도',
  splits: '데이터 분할',
  auto: '자동 수정',
  ai: 'TADA 에이전트',
  suggestions: 'AI 제안',
  manual: '직접 검토',
  similar: '근접 중복',
  documents: '문서 정리',
  queries: '질문 만들기',
  negative: '오답 연결',
  corpus: '문서 나누기',
  checks: '대화 검사',
  pairs: '선호 쌍',
  validation: '채점기 검증',
  failures: '실패 분석',
  imports: '가져오기',
  try: '써 보기',
  compare: '성능 비교',
  serving: '서빙',
}
export function sections(k) {
  const train = ['classify', 'search'].includes(k)
  return {
    overview: [
      'diagnosis',
      ...(k === 'classify' ? ['labels', 'similar'] : []),
      ...(k === 'judge' ? ['validation', 'failures'] : ['map']),
      ...(k === 'chat' ? ['checks'] : []),
    ],
    data: [...(train ? ['splits'] : []), ...(k === 'search' ? ['corpus'] : []), 'imports', 'trash'],
    review: [
      'auto',
      'ai',
      ...(k === 'search' ? [] : ['suggestions']),
      'manual',
      ...(k === 'search' ? ['documents', 'queries', 'negative'] : []),
      ...(k === 'chat' ? ['pairs'] : []),
    ],
    ...(train ? { training: [], models: ['compare', 'try', 'serving'] } : {}),
    history: [],
    export: [],
  }
}
export const menu = computed(() => sections(kind.value))
export const parent = computed(
  () => Object.keys(menu.value).find((k) => k === view.value || menu.value[k].includes(view.value)) || 'overview',
)
