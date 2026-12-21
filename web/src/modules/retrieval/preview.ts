// 검색 시험에서 서버로 보낼 질문을 확인하고, 각 결과에 맞는 검색어를 고른다.
import type { SearchPreviewCreate, SearchPreviewHitRead, SearchPreviewRead } from './types'

export const QUESTION_LIMIT = 5000

export function inputIssue({ text, parts }: Pick<SearchPreviewCreate, 'text' | 'parts'>): string {
  if (!text.trim()) return '먼저 원래 질문이나 찾을 문구를 입력하세요.'
  if ([text, ...parts].some((item) => Array.from(item.trim()).length > QUESTION_LIMIT)) return '각 질문은 5,000자까지 입력할 수 있습니다.'
  if (parts.length === 1 || parts.length > 3 || parts.some((part) => !part.trim())) return '나눈 질문을 2~3개 모두 입력하세요.'
  if (new Set(parts.map((part) => part.trim().toLowerCase())).size < parts.length) return '나눈 질문을 서로 다르게 입력하세요.'
  return ''
}

export function matchText(result: SearchPreviewRead, hit: SearchPreviewHitRead): string {
  if (result.mode !== 'literal') return ''
  return hit.parts.length ? result.parts[hit.parts[0] - 1] : result.text
}


// 한 문서에서 같은 인용이 여러 질문에 연결돼도 화면에서는 한 번만 보여 준다.
export function groupedEvidence(hit: SearchPreviewHitRead) {
  const groups = new Map<string,{ proof: SearchPreviewHitRead['evidence'][number]; parts: Set<number> }>()
  for (const proof of hit.evidence) {
    const key = [proof.root_id, proof.revision, proof.start, proof.end].join('/')
    const group = groups.get(key) ?? { proof, parts: new Set<number>() }
    if (proof.part) group.parts.add(proof.part)
    groups.set(key, group)
  }
  return Array.from(groups.values())
}

// 각 요구는 따로 충족해야 한다. 같은 요구를 뒷받침하는 여러 문서 중 한 개만 찾아도 된다.
export function coverage(rows: SearchPreviewHitRead[], groups: number[][], limit: number) {
  if (!groups.length || groups.some(group => !group.length)) return null
  const found = new Set(rows.slice(0,limit).map(row => row.document_id))
  return groups.filter(group => group.some(id => found.has(id))).length
}
