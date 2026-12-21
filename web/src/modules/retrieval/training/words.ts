// 검색 학습 · 모델 모드의 낱말 · 작은 계산 (학습 준비 · 버전 목록 · 버전 페이지 · 써 보기가 같이 쓴다).
import { rateText } from '@/system/format'

import type { ResultGroupBy, TrainingSettingKey, TrainingSettings } from '@/modules/retrieval/types'

// 장치 맞음의 이름 · 등급 색
export const FIT_WORDS: Record<string, { name: string; tone: string }> = {
  fits: {
    name: '들어감',
    tone: 'text-success-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--success)_38%,transparent)]',
  },
  tight: {
    name: '빠듯',
    tone: 'text-warning-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--warning)_45%,transparent)]',
  },
  no: {
    name: '안 들어감',
    tone: 'text-danger-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--danger)_38%,transparent)]',
  },
  slow: {
    name: '느림',
    tone: 'text-warning-ink shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--warning)_45%,transparent)]',
  },
}

// 설정 칸마다 이름 (학습 준비 카드 · 버전 페이지의 설정)
export const SETTING_FIELDS: { key: TrainingSettingKey; name: string }[] = [
  { key: 'lr', name: '학습률' },
  { key: 'epochs', name: '에폭' },
  { key: 'batch', name: '배치' },
  { key: 'negatives', name: '오답 수' },
]

// 정답 순위 칸: 열쇠(백엔드 rank_buckets) · 이름 · 위 10 밖인지
export const RANK_BUCKETS: { key: string; name: string; miss: boolean }[] = [
  { key: '1', name: '1위', miss: false },
  { key: '2-3', name: '2~3위', miss: false },
  { key: '4-10', name: '4~10위', miss: false },
  { key: '11-100', name: '11~100위', miss: true },
  { key: '100+', name: '100위 밖', miss: true },
]

// 묶음별 칸 이름: 질의 길이(낱말 수) · 문서 무리
export const GROUP_BY_OPTIONS: { value: ResultGroupBy; label: string }[] = [
  { value: 'length', label: '질의 길이' },
  { value: 'cluster', label: '문서 무리' },
]
const LENGTH_NAMES: Record<string, string> = {
  short: '짧음 · 5낱말 미만',
  mid: '보통 · 5~10낱말',
  long: '긺 · 10낱말 넘게',
}

/** 묶음 이름: 질의 길이 칸 · '무리 n' · 뜻 분석이 없으면 '—'. */
export function groupName(by: ResultGroupBy, key: string): string {
  if (by === 'length') return LENGTH_NAMES[key] ?? key
  return key === '—' ? '— · 뜻 분석 없음' : `무리 ${key}`
}

/** 설정 값 하나의 글: '1e-5' · '2' */
export function settingText(key: TrainingSettingKey, value: number): string {
  return key === 'lr' ? rateText(value) : String(value)
}

/** 설정 한 줄: '전체 층 · 학습률 1e-5 · 에폭 2 · 배치 8 · 오답 7 · 질의 32 · 문서 360토큰' */
export function settingsLine(settings: TrainingSettings, lora = false): string {
  return [
    lora ? '다중 정답 LoRA' : '전체 층',
    `학습률 ${rateText(settings.lr)}`,
    `에폭 ${settings.epochs}`,
    `배치 ${settings.batch}`,
    `오답 ${settings.negatives}`,
    `질의 ${settings.query_max_len} · 문서 ${settings.doc_max_len}토큰`,
  ].join(' · ')
}

/** 점수 글 (소수 셋째 자리). 없으면 '—' */
export function scoreText(score: number | null | undefined): string {
  return score === null || score === undefined ? '—' : score.toFixed(3)
}

/** 점수 차 글: '+0.045' · '−0.010' · '='. 둘 중 하나가 없으면 null */
export function deltaText(value: number | null | undefined, base: number | null | undefined): string | null {
  if (value === null || value === undefined || base === null || base === undefined) return null
  const delta = Number(scoreText(value)) - Number(scoreText(base))
  if (Math.abs(delta) < 0.0005) return '='
  return `${delta > 0 ? '+' : '−'}${Math.abs(delta).toFixed(3)}`
}

/** 초를 '4:12'로 */
export function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—'
  const total = Math.round(seconds)
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

/** 바이트를 'GB'로 (소수 하나) */
export function gigabytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return '—'
  return `${(bytes / 1024 ** 3).toFixed(1)}GB`
}
