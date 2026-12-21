// 몇 가지 값 가운데 하나를 고르는 붙은 버튼 줄 (에이전트 실행 설정의 청크 크기 · 오버랩 …).
export { default as Segmented } from "./Segmented.vue"

// 고를 값 하나: 값 · 보이는 이름 · 못 고르는 칸인지 · 기능 미구현 표시(data-todo 값, 못 고르는 칸에 단다)
export interface SegmentedOption<T extends string | number> {
  value: T
  label: string
  disabled?: boolean
  todo?: string
}
