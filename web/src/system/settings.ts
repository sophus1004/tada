// 설정 화면(#/settings/<칸>)의 칸과, 어디서든 그 칸으로 가는 길.
// 칸: 시스템 모델(임베딩 · 판정 모델 · LLM 등록 · 기본) · 작업 실행기 · 상태(/readyz) · 화면(테마).
// 스튜디오는 따로 된 페이지라 TADA의 설정을 새 탭으로 연다.
import { Activity, Boxes, Cpu, Palette, type LucideIcon } from '@lucide/vue'

import { TADA_URL, isStudioPage, openInNewTab } from '@/system/apps'

export type SettingsSection = 'models' | 'workers' | 'status' | 'display'

// 칸 차례 · 이름 · 아이콘. 처음 칸은 시스템 모델이다.
export const SETTINGS_SECTIONS: { id: SettingsSection; label: string; icon: LucideIcon }[] = [
  { id: 'models', label: '시스템 모델', icon: Boxes },
  { id: 'workers', label: '작업 실행기', icon: Cpu },
  { id: 'status', label: '상태', icon: Activity },
  { id: 'display', label: '화면', icon: Palette },
]

/** 주소의 칸 이름을 칸으로. 모르는 이름이면 처음 칸 */
export function settingsSection(value: unknown): SettingsSection {
  const found = SETTINGS_SECTIONS.find((section) => section.id === value)
  return found?.id ?? SETTINGS_SECTIONS[0].id
}

/** 설정 칸의 주소. 예: '/settings/models' */
export function settingsPath(section: SettingsSection): string {
  return `/settings/${section}`
}

/** 설정 칸을 연다. TADA에서는 그 주소로 가고, 스튜디오에서는 새 탭으로 TADA의 설정을 연다. */
export function openSettings(section: SettingsSection): void {
  if (isStudioPage()) {
    openInNewTab(`${TADA_URL}#${settingsPath(section)}`)
    return
  }
  window.location.hash = `#${settingsPath(section)}`
}
