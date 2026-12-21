// 모듈이 system에 내놓는 모양. system은 모듈을 import하지 않고 이 모양만 안다.
// 모듈 목록은 src/modules.ts에 있고, src/main.ts가 그것을 앱에 넣어 준다(provideModules).
import type { LucideIcon } from '@lucide/vue'
import { inject, type App, type Component, type InjectionKey } from 'vue'
import type { RouteRecordRaw } from 'vue-router'

import type { JobRead, VersionAgreementRead, VersionCompareRead, VersionItemsRead } from '@/system/types'

// 모듈의 바로가기 하나. ⌘K 팔레트와 홈 상단 바에 보인다. 주소 이동만 한다.
export interface ModuleCommand {
  // 예: '새 데이터셋 가져오기'
  label: string
  icon: LucideIcon
  // 예: '/classification/new'
  to: string
}

// 모듈이 넣는 작업 종류 하나. 작업 기록 화면과 알림이 이름 · 단계 이름 · 다시 하기를 여기서 찾는다.
export interface ModuleJobKind {
  // 예: '의미 지도'
  name: string
  // 단계 이름. 예: { embedding: '임베딩', projecting: '좌표 계산', saving: '저장' }
  phases?: Record<string, string>
  // 실패하거나 멈춘 작업을 다시 넣는다. 다시 할 수 없는 종류(원본이 지워진 가져오기 등)면 두지 않는다.
  retry?: (job: JobRead) => Promise<void>
}

// 작업 공간은 각 모듈이 이미 읽은 요약만 쓴다. 진단 전에는 문제 수를 추정하지 않는다.
export interface WorkspaceSummary {
  id: number
  name: string
  updated_at: string
  importing: boolean
  size: string
  hint: string
  action?: string
  tab?: string
  dataView?: string
}

export interface TadaModule {
  workspace: {
    icon: LucideIcon
    color: string
    description: string
    list: () => WorkspaceSummary[] | null
    failed: () => boolean
    reload: () => Promise<void>
  }
  // 모듈 이름. 주소의 첫 칸이고 백엔드 API·테이블 앞머리와 같다. 예: 'classification' → #/classification/new
  id: string
  // 화면에 보일 이름. 예: '분류'
  name: string
  // 이 모듈의 화면 주소들. 모두 '/{id}'로 시작한다.
  routes: RouteRecordRaw[]
  // 홈 위쪽: 현황 숫자와 데이터셋(없으면 빈 칸 안내)
  HomeSection: Component
  // 홈 아래 왼쪽: 최근 가져오기. 오른쪽에는 system의 시스템 칸이 붙는다.
  RecentCard: Component
  // 첫 명령은 이 유형의 파일 가져오기다.
  commands: [ModuleCommand, ...ModuleCommand[]]
  // 이 모듈이 넣는 작업 종류. 키는 백엔드 작업의 kind (예: 'map')
  jobKinds: Record<string, ModuleJobKind>
  // 이 모듈이 넣은 작업이 끝났을 때(완료 · 실패 · 멈춤) 부른다. 예: 가져오기가 끝나면 사이드바 목록을 다시 읽는다.
  onJobFinished?: (job: JobRead) => void
  // 데이터셋의 학습한 모델을 보는 화면 주소(모델 화면의 [데이터셋]). 학습이 없는 모듈은 두지 않는다(데이터셋 첫 화면으로 간다).
  modelsPath?: (datasetId: number) => string
  // 로드한 버전을 써 보는 화면 주소(문장 하나 · 평가 데이터, 버전 로드 한 줄의 [써 보기]). 없으면 버튼을 두지 않는다.
  tryPath?: (datasetId: number, number: number) => string
  // 학습 항목의 이름(모델 화면 · 그래프의 '데이터' 줄, 예: '문장' · '질의'). 없으면 '학습'
  itemName?: string
}

// 같은 데이터로 학습한 버전 견주기. 데이터셋 화면이 리더보드 부품(system/models/Board* · ComparePanel · Item*)에 넘긴다.
// 버전마다 남긴 평가셋 예측으로 모듈이 잰다.
export interface ModuleVersionTools {
  // 두 버전을 평가셋 항목마다 견준다(네 칸 · 부호 검정 · 칸마다 항목)
  compare: (datasetId: number, a: number, b: number, signal?: AbortSignal) => Promise<VersionCompareRead>
  // 버전들을 기준 버전과 견준다(우연과 가를 수 없는 버전 가운데 가장 빠른 버전을 권함으로)
  agreement: (datasetId: number, against: number, numbers: number[], signal?: AbortSignal) => Promise<VersionAgreementRead[]>
  // 문장으로 보기: 항목 이름(예: '문장') · 버전 N개가 항목마다 고른 답 · 정답 바꾸기 · 항목을 데이터에서 여는 주소
  itemName: string
  items: (
    datasetId: number,
    numbers: number[],
    query: { eval: boolean; kind: string; limit: number; offset: number },
    signal?: AbortSignal,
  ) => Promise<VersionItemsRead>
  relabel: (recordId: number, labelId: number) => Promise<void>
  itemPath: (datasetId: number, recordId: number) => string
  // 모든 버전이 같은 다른 답을 고른 항목의 이름(없으면 '라벨 의심') · 그 답으로 고치는 단추 글(답 → 글, 없으면 '<답>으로 바꾸기')
  suspectName?: string
  relabelText?: (answer: string) => string
  // 학습 쪽(교차 검증) 예측이 있는지(없으면 [평가셋 | 학습 쪽]을 두지 않는다, 없으면 있음)
  hasTrainSet?: boolean
}

const MODULES_KEY: InjectionKey<TadaModule[]> = Symbol('tada-modules')

/** 앱에 모듈 목록을 넣는다. src/main.ts가 한 번 부른다. */
export function provideModules(app: App, modules: TadaModule[]): void {
  app.provide(MODULES_KEY, modules)
}

/** 앱에 들어 있는 모듈 목록. */
export function useModules(): TadaModule[] {
  return inject(MODULES_KEY, [])
}
