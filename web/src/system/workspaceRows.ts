// 서버 목록을 작업 공간의 공통 행으로 바꾼다. 모듈과 데이터셋 번호를 함께 식별자로 쓴다.
import type { TadaModule, WorkspaceSummary } from '@/system/module'

export function workspaceRows(groups: { module: TadaModule; rows: WorkspaceSummary[] | null }[]) {
  return groups
    .flatMap(({ module, rows }) =>
      (rows ?? []).map((row) => {
        const path = `/${module.id}/${row.id}`
        return {
          ...row,
          module,
          path,
          dataPath: path + '/data' + (row.dataView ? `?view=${row.dataView}` : ''),
          hint: row.importing ? '가져오는 중' : row.hint,
          action: row.importing ? '진행 상황' : (row.action ?? '진단 보기'),
          to: path + '/' + (row.importing ? 'imports' : (row.tab ?? 'diagnosis')),
        }
      }),
    )
    .sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))
}

export function lastDataset<T extends { path: string }>(rows: T[], recent: string) {
  return rows.find((d) => recent.startsWith(d.path + '/'))
}
