// 같은 데이터셋에서 탭을 오갈 때만 보던 목록과 검색 입력을 기억한다. 주소에 시험 문구를 넣지 않는다.
import { inject, provide, watch, type InjectionKey, type Ref } from 'vue'
import type { DataQuery } from './data/filters'
import type { SearchPreviewCreate } from './types'

type TableView = 'queries' | 'documents'
interface Workspace {
  tables: Partial<Record<TableView, DataQuery>>
  lastTable?: TableView
  returnTo?: string
  draft?: SearchPreviewCreate & { queryId: number | null; queryVersion?: number; divided: boolean }
}

const key: InjectionKey<Workspace> = Symbol('retrievalWorkspace')

export function provideWorkspace(datasetId: Ref<number>) {
  const memory: Workspace = { tables: {} }
  provide(key, memory)
  watch(datasetId, () => {
    memory.tables = {}
    delete memory.lastTable
    delete memory.returnTo
    delete memory.draft
  })
  return memory
}

export function useWorkspace() {
  return inject(key)!
}
