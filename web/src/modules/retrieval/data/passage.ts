// 나눌 때 바뀐 공백만 무시하고, 실제 원문의 글자 위치를 돌려준다. 위치가 모호하면 임의로 고르지 않는다.
type Range = { start: number, end: number }

// 서버가 센 유니코드 문자 위치를 브라우저의 UTF-16 위치로 바꾼다.
export function sourceOffsetInText(text: string, offset: number): number {
  let index = 0
  for (const char of text) {
    if (offset-- <= 0) break
    index += char.length
  }
  return index
}

export function locatePassage(text: string, passage: string): Range | 'multiple' | 'missing' {
  const needle = passage.trim().replace(/\s+/g, ' ')
  if (!needle) return 'missing'
  const normalized = text.replace(/\s+/g, ' ')
  let start = normalized.indexOf(needle)
  if (start === -1) return 'missing'
  if (normalized.indexOf(needle, start + 1) !== -1) return 'multiple'
  let end = start + needle.length
  // 위치를 원래 글자 수로 되돌린다. 앞쪽 공백은 양쪽, 안쪽 공백은 끝에만 더한다.
  for (const match of text.matchAll(/\s{2,}/g)) {
    if (match.index >= end) break
    if (match.index < start) start += match[0].length - 1
    end += match[0].length - 1
  }
  return { start, end }
}

// 글자 검색과 같이 대소문자는 무시하되, 대소문자 변환으로 원래 글자 위치가 바뀌지 않게 한다.
export function literalOffsets(text: string, term: string): number[] {
  if (!term) return []
  const pattern = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return Array.from(text.matchAll(new RegExp(pattern, 'giu')), (match) => match.index)
}

export function excerpt(text: string, term: string) {
  const index = literalOffsets(text, term)[0]
  if (index === undefined) return { before: text, match: '', after: '' }
  const end = index + term.length
  return { before: text.slice(0, index), match: text.slice(index, end), after: text.slice(end) }
}
