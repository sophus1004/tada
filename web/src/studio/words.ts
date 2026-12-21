// 스튜디오의 낱말: 버전의 상태 · 요청 종류 · 단계 종류 · 만드는 단계(늘 이 차례) · 모듈 이름.
import type { FlowRequestKind, FlowStatus } from '@/studio/types'

// 버전의 상태 이름과 색(상태 색: 초록 · 호박 · 빨강, 짜는 중은 강조)
export const STATUS_WORDS: Record<FlowStatus, { label: string; tone: 'accent' | 'warning' | 'success' | 'danger' }> = {
  building: { label: '짜는 중', tone: 'accent' },
  asking: { label: '답 기다림', tone: 'warning' },
  ready: { label: '초안 · 배포 전', tone: 'success' },
  failed: { label: '실패', tone: 'danger' },
}

// 상태 태그의 색
export const TONE_CLASS = {
  accent: 'bg-accent text-accent-foreground',
  warning: 'bg-warning/12 text-warning-ink',
  success: 'bg-success/10 text-success-ink',
  danger: 'bg-danger/10 text-danger-ink',
} as const

// 요청 종류 이름
export const KIND_WORDS: Record<FlowRequestKind, string> = {
  create: '요청',
  change: '고치기',
  answer: '답',
}

// 그림 칸의 종류 이름(단계 kind → 이름)
export const STEP_KIND_WORDS: Record<string, string> = {
  entry: '입구',
  clean: '다듬기',
  classify: '분류',
  gate: '갈림',
  map: '바꾸기',
  review: '사람 확인',
  response: '출구',
  webhook: '출구',
  file: '출구',
}

// 그림 칸 열쇠 → 이름(바뀐 단계를 보일 때)
export const STEP_KEY_WORDS: Record<string, string> = {
  in: '입구',
  clean: '다듬기',
  cls: '분류',
  gate: '갈림',
  map: '바꾸기',
  out: '출구',
  review: '사람 확인',
  out2: '확인 출구',
}

// 만드는 단계(LLM · 규칙이 이 차례로 돈다). 물어볼 것은 물을 것이 있을 때만 생긴다.
export const BUILD_STEPS = [
  { key: 'plan', title: '계획' },
  { key: 'model', title: '버전 고르기' },
  { key: 'shape', title: '단계 짜기' },
  { key: 'threshold', title: '문턱' },
  { key: 'test', title: '시험' },
  { key: 'report', title: '보고' },
]

// 버전을 학습한 TADA 모듈의 이름. 스튜디오는 TADA 모듈 코드를 모르므로(따로 된 페이지) 화면 이름만 둔다. 없으면 id 그대로.
export const MODULE_WORDS: Record<string, string> = {
  classification: '분류',
  retrieval: '검색',
  generation: '생성',
  evaluation: '평가',
}
