// 시스템 모델(임베딩 · 판정 모델 · LLM)의 바탕: 어디서든 설정 › 시스템 모델로 가는 길(홈의 모델 칸, 진단 탭의 잠긴 줄,
// 에이전트 창, 스튜디오), 역할마다 이름 · 아이콘 · 입력칸의 빈 글자, 줄의 틀 · 색, 확인 결과를 한 줄 글자로 바꾸기, 주소 모양,
// LLM 공급자 · 추천 모델.
import { Bot, Gavel, Waypoints, type LucideIcon } from '@lucide/vue'

import { openSettings } from '@/system/settings'
import type { ConnectionCheckRead, ConnectionRead, ConnectionRole, LlmProvider } from '@/system/types'

/** 설정 › 시스템 모델을 연다(스튜디오에서는 새 탭). */
export function openConnectionSettings(): void {
  openSettings('models')
}

// 역할마다 이름 · 아이콘 · 입력칸의 빈 글자 · 모델 이름이 꼭 있어야 하는지
export interface RoleInfo {
  role: ConnectionRole
  name: string
  icon: LucideIcon
  addressPlaceholder: string
  modelPlaceholder: string
  modelRequired: boolean
  // 공급자 · API 키 칸이 있는지(LLM)
  llm: boolean
}

// 화면에 보일 역할 차례
export const ROLES: RoleInfo[] = [
  {
    role: 'embedding',
    name: '임베딩',
    icon: Waypoints,
    addressPlaceholder: 'http://127.0.0.1:8020/v1',
    modelPlaceholder: '필수',
    modelRequired: true,
    llm: false,
  },
  {
    role: 'decision_model',
    name: '판정 모델',
    icon: Gavel,
    addressPlaceholder: 'http://127.0.0.1:8010',
    modelPlaceholder: '자동',
    modelRequired: false,
    llm: false,
  },
  {
    role: 'llm',
    name: 'LLM',
    icon: Bot,
    addressPlaceholder: 'http://127.0.0.1:8000/v1',
    modelPlaceholder: '비우고 [연결 확인] → 목록',
    modelRequired: false,
    llm: true,
  },
]

// 역할 카드 줄의 틀: ★ · 이름 · 크기(가격 · 모델) · 상태 · 장치(키) · 버튼(내장 모델은 [로드] 옆 지우기까지 둘).
// 놓인 칸이 46rem보다 좁으면 크기 칸을 뺀다(칸이 여섯이라 이름과 공급자 태그가 잘리지 않을 폭이다).
export const ROW_GRID =
  'connection-row grid min-h-11 items-center gap-3 py-1.5 pr-3 pl-2 text-ui grid-cols-[1.75rem_minmax(0,1.5fr)_5.5rem_minmax(0,1fr)_9.5rem_7rem] @max-[46rem]:grid-cols-[1.75rem_minmax(0,1.7fr)_minmax(0,1fr)_8rem_7rem]'

// 줄의 상태 색: 낱말 글자색과 점
export type RowTone = 'good' | 'bad' | 'run' | 'off'
export const WORD_CLASS: Record<RowTone, string> = {
  good: 'text-success-ink',
  bad: 'text-danger-ink',
  run: 'text-accent-foreground',
  off: 'text-muted-foreground',
}
export const DOT_CLASS: Record<RowTone, string> = {
  good: 'bg-success',
  bad: 'bg-danger',
  run: 'bg-primary',
  off: 'ring-[1.5px] ring-subtle-foreground ring-inset',
}

// 확인 결과 한 줄: '연결됨' · '실패' · (내장 모델이 준비되기 전) '확인하는 중' · '불러오는 중' 낱말과 사실(또는 까닭)
export interface CheckLine {
  word: '연결됨' | '실패' | '확인하는 중' | '불러오는 중'
  // 예: '1024차원 · 42ms', 'mps · english,multilingual · 25ms', '연결 거부', '25% · 0.5 / 2.0GB'
  rest: string
}

// 내장 모델 서버의 준비 단계(facts.phase) → 낱말
const PREPARING_WORDS: Record<string, CheckLine['word']> = {
  verifying: '확인하는 중',
  loading: '불러오는 중',
}

/** 확인 결과를 '연결됨 · 1024차원 · 42ms' / '실패 · 연결 거부' / '확인하는 중 · 25% · …' 모양의 두 조각으로.
 * 모델 이름을 주면 그 이름으로 시작하는 사실(LLM: 'gpt-5.4-mini · 350ms')에서 이름을 뗀다(줄에 이미 보인다). */
export function checkLine(check: ConnectionCheckRead, model?: string | null): CheckLine {
  const phase = check.facts.phase
  const preparing = typeof phase === 'string' ? PREPARING_WORDS[phase] : undefined
  if (preparing) return { word: preparing, rest: check.detail }
  const head = model ? `${model} · ` : null
  const rest = head && check.detail.startsWith(head) ? check.detail.slice(head.length) : check.detail
  return { word: check.ok ? '연결됨' : '실패', rest }
}

// http:// 또는 https://로 시작하고 뒤에 서버 이름이 있는지. 서버가 한 번 더 검사한다.
const ADDRESS_PATTERN = /^https?:\/\/[^\s/]+/i

/** 주소 모양이 맞는지. 비어 있으면 false */
export function isAddress(value: string): boolean {
  return ADDRESS_PATTERN.test(value.trim())
}

// LLM 공급자: 이름과 처음 주소. vLLM은 자기 서버라 주소가 정해져 있지 않다.
export const LLM_PROVIDERS: { value: LlmProvider; name: string; address: string }[] = [
  { value: 'openai', name: 'OpenAI', address: 'https://api.openai.com/v1' },
  { value: 'anthropic', name: 'Anthropic', address: 'https://api.anthropic.com/v1' },
  { value: 'google', name: 'Google', address: 'https://generativelanguage.googleapis.com/v1beta/openai' },
  { value: 'xai', name: 'xAI', address: 'https://api.x.ai/v1' },
  { value: 'vllm', name: 'vLLM', address: '' },
]

/** 공급자의 처음 주소. 모르면 빈 글자 */
export function providerAddress(provider: LlmProvider | null): string {
  return LLM_PROVIDERS.find((item) => item.value === provider)?.address ?? ''
}

/** 공급자 이름. 모르면 빈 글자 */
export function providerName(provider: LlmProvider | null): string {
  if (provider === 'chatgpt') return 'ChatGPT 구독'
  return LLM_PROVIDERS.find((item) => item.value === provider)?.name ?? ''
}

// 기본 LLM: OpenAI 최신 버전(GPT-6.1)에서 가장 작고 싼 모델. 키만 넣으면 연결된다. 다른 모델은 [더하기]로 등록한다.
export interface LlmPreset {
  name: string
  provider: LlmProvider
  model: string
  // 100만 토큰의 입력 · 출력 값
  price: string
  // 키 칸의 빈 글자
  keyShape: string
}

export const LLM_PRESETS: LlmPreset[] = [
  { name: 'GPT-6.1 Terra', provider: 'openai', model: 'gpt-6.1-terra', price: '$1 · $5', keyShape: 'sk-proj-…' },
]

/** 등록한 모델이 추천 모델이면 그 추천. 아니면 undefined */
export function presetOf(row: ConnectionRead): LlmPreset | undefined {
  return LLM_PRESETS.find((preset) => preset.provider === row.provider && preset.model === row.model)
}
