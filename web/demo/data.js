// TADA에 포함된 공개 예시만 읽는다. 실제 작업공간이나 API에는 연결하지 않는다.
import { worksheet } from './files'
import { Tags, FileSearch, MessagesSquare, ClipboardCheck } from '@lucide/vue'
import topics from '../../src/tada/modules/classification/example_data/topics.csv?url'
import intents from '../../src/tada/modules/classification/example_data/intents.xlsx?url'
import docs from '../../src/tada/modules/retrieval/example_data/encyclopedia.csv?url'
import rules from '../../src/tada/modules/retrieval/example_data/company.csv?url'
import reading from '../../src/tada/modules/retrieval/example_data/reading.csv?url'
import triplets from '../../src/tada/modules/retrieval/example_data/triplets.csv?url'
import sft from '../../src/tada/modules/generation/example_data/sft.jsonl?url'
import prefs from '../../src/tada/modules/generation/example_data/pref.jsonl?url'
import tools from '../../src/tada/modules/generation/example_data/tools.jsonl?url'
import prompts from '../../src/tada/modules/generation/example_data/prompts.jsonl?url'
import chat from '../../src/tada/modules/generation/example_data/chat.jsonl?url'
import agent from '../../src/tada/modules/evaluation/example_data/agent.jsonl?url'
import search from '../../src/tada/modules/evaluation/example_data/search.jsonl?url'
import answers from '../../src/tada/modules/classification/example_data/topics.answers.json'

export const kinds = {
  classify: {
    name: '분류',
    unit: '문장',
    icon: Tags,
    fields: ['문장', '라벨'],
    hint: '문장과 라벨을 정리하고 분류 모델 학습',
  },
  search: {
    name: '검색',
    unit: '문서',
    icon: FileSearch,
    fields: ['본문', '제목'],
    hint: '문서와 질의로 검색 모델 학습 · 색인 생성',
  },
  chat: {
    name: '생성',
    unit: '대화',
    icon: MessagesSquare,
    fields: ['지시', '응답'],
    hint: 'SFT 대화, 선호 쌍, 도구 호출 검토',
  },
  judge: {
    name: '평가',
    unit: '실행',
    icon: ClipboardCheck,
    fields: ['과제', '실행 결과'],
    hint: '에이전트 실행 판정과 채점기 검증',
  },
}
export const descriptions = [
  ['classify', '백과 문장 주제', 'classify', topics],
  ['search', '백과 문서', 'search', docs],
  ['chat', '지시 따르기 SFT', 'chat', sft],
  ['judge', '상담 에이전트 실행 기록', 'judge', agent],
  ['intents', '고객 문의 의도', 'classify', intents],
  ['rules', '회사 규정과 FAQ', 'search', rules],
  ['reading', '질문과 지문', 'search', reading],
  ['triplets', '질의와 오답', 'search', triplets],
  ['dialog', '다중 턴 대화', 'chat', chat],
  ['prompts', '지시 모음', 'chat', prompts],
  ['tools', '도구 호출', 'chat', tools],
  ['prefs', '선호 쌍', 'chat', prefs],
  ['agentsearch', '검색 에이전트 실행 기록', 'judge', search],
]
export const corrections = new Map(answers.semantic.mislabeled.map((a) => [a.text, a.right]))
export const near = answers.semantic.near_duplicates
export function parseData(raw, format) {
  const text = raw.replace(/^\uFEFF/, '').replace(/[\r\n]+$/, '')
  if (!text) return []
  if (format === 'jsonl')
    return text
      .split(/\r?\n/)
      .filter((l) => l.trim())
      .map((l) => JSON.parse(l))
  if (format === 'json') return JSON.parse(text)
  const sep = format === 'tsv' ? '\t' : ','
  let field = '',
    row = [],
    quoted = false
  const rows = []
  for (let i = 0; i <= text.length; i++) {
    const c = text[i] ?? '\n'
    if (c === '"') {
      if (quoted && text[i + 1] === '"') {
        field += '"'
        i++
      } else quoted = !quoted
    } else if (!quoted && (c === sep || c === '\n')) {
      row.push(field.replace(/\r$/, ''))
      field = ''
      if (c === '\n') {
        if (row.some(Boolean)) rows.push(row)
        row = []
      }
    } else field += c
  }
  if (quoted) throw Error('닫히지 않은 따옴표가 있습니다.')
  const names = rows.shift() || []
  if (new Set(names).size !== names.length || names.includes(''))
    throw Error('빈 열 이름이나 중복된 열 이름을 확인하세요.')
  return rows.map((line) => {
    if (line.length !== names.length) throw Error('열 수가 다른 행이 있습니다. 구분자를 확인하세요.')
    return Object.fromEntries(names.map((n, i) => [n, line[i]]))
  })
}
export function normalize(r, i) {
  const messages = r.messages || r.chosen || r.conversations
  const user = messages?.find((m) => m.role === 'user' || m.from === 'human')
  const last = messages?.at(-1)
  const text =
    r.문장 ??
    r.문의 ??
    r.text ??
    r.본문 ??
    r.지문 ??
    r.정답 ??
    (r.instruction ? [r.instruction, r.input].filter(Boolean).join('\n') : (user?.content ?? user?.value ?? ''))
  const answer = last?.role === 'user' || last?.from === 'human' ? '' : last?.content || last?.value || ''
  return {
    id: i + 1,
    text,
    label: r.주제 || r.의도 || r.label || r.분야 || r.종류 || r.task || r.topic || '',
    split: r.분할 || 'train',
    title: r.제목 || r.소주제 || r.task_id || '',
    answer: r.답 || answer,
    query: r.질의 || r.질문 || '',
    negative: r.오답1 || '',
    rejected: r.rejected?.at(-1)?.content || '',
    score: r.judge_score,
    verdict: r.outcome || '',
    source: r.outcome ? '기존 판정' : '',
    messages,
    raw: r,
  }
}
export async function seed([id, name, kind, url]) {
  const res = await fetch(url)
  if (!res.ok) throw Error(name + ' 예시 파일을 읽지 못했습니다.')
  const rows =
    id === 'intents'
      ? worksheet(new Uint8Array(await res.arrayBuffer()))
      : parseData(await res.text(), ['chat', 'judge'].includes(kind) ? 'jsonl' : 'csv')
  const data = []
  const byRun = new Map()
  for (const row of rows) {
    if (row.run_id && byRun.has(row.run_id)) {
      const first = byRun.get(row.run_id)
      first.second = row.outcome
      if (first.verdict !== row.outcome) {
        first.verdict = ''
        first.source = ''
        first.disputed = true
      }
      continue
    }
    const item = normalize(row, data.length)
    if (row.run_id) byRun.set(row.run_id, item)
    data.push(item)
  }
  return { id, name, kind, rows: data }
}
